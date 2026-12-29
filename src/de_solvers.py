"""In-situ DE-DeltaY: Differential Evolution in activation space.

The solver searches for a nonlinear target activation shift ``Delta Y_i`` for a
selected hidden layer by evaluating a population of antithetic candidate
perturbations with *direct forward passes* through the remaining noisy photonic
layers of the chip.  No reverse-mode or forward-mode derivatives and no
conjugate-gradient linearisation are used anywhere in this module:

    * candidate perturbations are generated directly in activation space;
    * every candidate is scored by a real forward pass through the physical
      simulator (quantisation + static drift + detector noise);
    * survivors (positive loss decrease) are combined proportionally to their
      measured loss gain;
    * the selected layer weights are updated by an analytical M-step, either
      with the Ridge pseudoinverse or with an orthogonal Procrustes / MZI
      projection.

The module exposes:
    generate_antithetic_population   -- K antithetic, RMS-normalised candidates
    orthogonal_procrustes_target     -- nearest orthogonal matrix via SVD
    update_conv_weights_orthogonal   -- Procrustes/MZI weight M-step
    make_de_insitu_step              -- jitted in-situ DE-DeltaY training step
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .model import (
    DEFAULT_CLIP,
    DEFAULT_SLOPE,
    im2col,
    inv_leaky_relu,
    update_conv_weights,
    update_linear_weights,
    z_target_from_onehot,
)
from .photonic_hw import forward_photonic_custom
from .solvers import solve_min_delta_y_linear


# ----------------------------------------------------------------------------
# 1. Antithetic population in activation space
# ----------------------------------------------------------------------------
def generate_antithetic_population(key, y_shape, K: int = 8, eps: float = 1.0,
                                   mode: str = "channel"):
    """Generate ``K`` antithetic candidate perturbations for every example.

    Parameters
    ----------
    key : PRNG key
    y_shape : tuple ``(B, H, W, C)`` of the activation tensor to perturb.
    K : even population size (K/2 antithetic pairs ``+v, -v``).
    eps : perturbation scale.  Directions are normalised to unit RMS *before*
          scaling, so each candidate has per-element standard deviation ``eps``.
    mode : ``"channel"`` -- per-example perturbation of convolution channels,
           broadcast over spatial positions (a lower-dimensional, spatially
           coherent search space); ``"element"`` -- per-example elementwise
           perturbation of the whole activation tensor.

    Returns
    -------
    pop : array with shape ``(K, B, H, W, C)``, where the second half is the
          exact negative of the first half (antithetic pairs).
    """
    if K % 2 != 0:
        raise ValueError("K must be even for antithetic pairs")
    if K < 2:
        raise ValueError("K must be >= 2")
    if mode not in ("channel", "element"):
        raise ValueError(f"Unknown mode {mode!r}; use 'channel' or 'element'")

    B, H, W, C = y_shape
    half = K // 2
    keys = jax.random.split(key, half)

    if mode == "channel":
        base = jax.vmap(lambda k: jax.random.normal(k, (B, 1, 1, C)))(keys)  # (half,B,1,1,C)
        rms = jnp.sqrt(jnp.mean(base ** 2, axis=(2, 3, 4), keepdims=True) + 1e-12)
        base = base / rms
        base = jnp.broadcast_to(base, (half, B, H, W, C))
    else:
        base = jax.vmap(lambda k: jax.random.normal(k, (B, H, W, C)))(keys)
        rms = jnp.sqrt(jnp.mean(base ** 2, axis=(2, 3, 4), keepdims=True) + 1e-12)
        base = base / rms

    pop = jnp.concatenate([base, -base], axis=0)  # (K,B,H,W,C)
    return pop * eps


# ----------------------------------------------------------------------------
# 2. Evolutionary selection in activation space
# ----------------------------------------------------------------------------
def de_select_delta_y(y_layer, pop, l_base, l_cand, eta: float = 1.0,
                      use_de_tail: bool = False, F: float = 0.5):
    """Build the DE-DeltaY target from measured per-candidate loss changes.

    ``l_cand`` has shape ``(K, B)``: the real per-example MSE loss obtained by
    propagating each perturbation ``y_layer + pop[k]`` through the upper noisy
    layers.  Only candidates with positive gain ``Delta L_k = L_base - L_k``
    survive and are mixed proportionally to their gain.
    """
    K = pop.shape[0]
    B = y_layer.shape[0]
    D = y_layer.size // B
    dl = l_base[None, :] - l_cand  # (K,B)
    pos = jnp.maximum(dl, 0.0)
    denom = jnp.sum(pos, axis=0)  # (B,)
    safe = denom > 1e-12
    w = pos / jnp.maximum(denom[None, :], 1e-12)

    pop_flat = pop.reshape(K, B, D)
    delta_flat = eta * jnp.einsum("kb,kbd->bd", w, pop_flat)
    delta = delta_flat.reshape(y_layer.shape)

    if use_de_tail:
        idx = jnp.arange(K)[:, None]
        big = jnp.array(1e9, dtype=dl.dtype)
        best = jnp.argmax(dl, axis=0)  # (B,)
        masked = jnp.where(idx == best[None, :], -big, dl)
        second = jnp.argmax(masked, axis=0)
        best_vec = jnp.take_along_axis(pop_flat, best[None, :, None], axis=0)[0]  # (B,D)
        second_vec = jnp.take_along_axis(pop_flat, second[None, :, None], axis=0)[0]
        best_dl = jnp.take_along_axis(dl, best[None, :], axis=0)[0]
        tail = F * (best_vec - second_vec) * (best_dl > 0.0)[:, None]
        delta = delta + tail.reshape(y_layer.shape)

    # If no candidate improved the loss, leave the activation unchanged
    # (delta is already zero because all weights are zero).
    mask = safe.reshape((B,) + (1,) * (y_layer.ndim - 1))
    delta = jnp.where(mask, delta, 0.0)
    return jnp.clip(y_layer + delta, -6.0, 6.0)


# ----------------------------------------------------------------------------
# 3. Analytical M-step: Ridge pseudoinverse vs orthogonal Procrustes / MZI
# ----------------------------------------------------------------------------
def orthogonal_procrustes_target(x_col, z_target, lam: float,
                                 scale_mode: str = "mean_norm"):
    """Nearest semi-orthogonal matrix ``U V^T`` from ``SVD(X^T Z_target)``.

    The unconstrained Ridge solution is computed as well; its average column
    norm sets the scalar MZI gain ``g`` so that the orthogonal target has the
    same output scale (a diagonal attenuator array next to an MZI rotation
    mesh).  With ``scale_mode='none'`` the pure ``U V^T`` rotation is returned.

    For a rectangular matrix ``R = U V^T`` (D x C) with D >= C the columns
    satisfy ``R^T R = g^2 I_C`` exactly; for D < C the rows satisfy
    ``R R^T = g^2 I_D`` (semi-orthogonal / Stiefel manifold in both cases).
    With ``scale_mode='none'`` the returned matrix is exactly ``U V^T``.
    """
    D = x_col.shape[1]
    C = z_target.shape[1]
    A = x_col.T @ x_col + lam * jnp.eye(D, dtype=jnp.float32)
    M = x_col.T @ z_target
    w_ana = jnp.linalg.solve(A, M)
    U, S, Vt = jnp.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # (D,C), semi-orthogonal columns

    if scale_mode == "none":
        g = jnp.array(1.0, dtype=jnp.float32)
    elif scale_mode == "mean_norm":
        # average column norm of the unconstrained Ridge solution
        g = jnp.linalg.norm(w_ana) / jnp.sqrt(float(C))
    elif scale_mode == "fro":
        g = jnp.linalg.norm(w_ana) / jnp.linalg.norm(R)
    elif scale_mode == "median_sv":
        sv = jnp.linalg.svd(w_ana, compute_uv=False)
        g = jnp.median(sv)
    else:
        raise ValueError(f"Unknown scale_mode {scale_mode!r}")
    return g * R, w_ana, g


def update_conv_weights_orthogonal(x_in, y_target, w_old, lam, beta, clip: float = DEFAULT_CLIP,
                                   slope: float = DEFAULT_SLOPE, scale_mode: str = "mean_norm"):
    """Smooth Procrustes/MZI projection M-step for a convolutional layer."""
    X_col = im2col(x_in)
    Y_mat = y_target.reshape(-1, y_target.shape[-1])
    Z_target = inv_leaky_relu(Y_mat, slope)
    w_orth, _, _ = orthogonal_procrustes_target(X_col, Z_target, lam, scale_mode=scale_mode)
    w_new = (1.0 - beta) * w_old + beta * w_orth
    return jnp.clip(w_new, -clip, clip)


# ----------------------------------------------------------------------------
# 4. In-situ DE-DeltaY step
# ----------------------------------------------------------------------------
def make_de_insitu_step(bits: int, det_noise: float, lam_scale: float,
                        K: int = 8, eps: float = 0.6, eta: float = 1.0,
                        pop_mode: str = "channel", use_de_tail: bool = False, F: float = 0.5,
                        weight_update: str = "pseudoinverse", orth_scale: str = "mean_norm",
                        orth_top: bool = False, slope: float = DEFAULT_SLOPE,
                        base_lams=(10.0, 5.0, 2.0, 1.0), clip: float = DEFAULT_CLIP,
                        noise_cfg=None):
    """Build a jitted in-situ step for DE-DeltaY.

    ``choice`` encodes the random sub-chain (stochastic mixing of updated
    layers per batch):
        0 -- top block only (readout + W3, exact linear LM readout target);
        1 -- top block + W2 with a DE-search target for Y2;
        2 -- full chain: target for Y2 and Y1 both found by DE search.

    For the top hidden layer (Y3) the upper path is the linear readout, for
    which the closed-form LM target is exact; the DE population search is used
    where the upper path is nonlinear (Y2 -> W3 -> readout and
    Y1 -> W2 -> W3 -> readout).
    """
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)
    if weight_update not in ("pseudoinverse", "orthogonal"):
        raise ValueError(f"Unknown weight_update {weight_update!r}")
    if pop_mode not in ("channel", "element"):
        raise ValueError(f"Unknown pop_mode {pop_mode!r}")

    def _wupdate(x_in, y_target, w_old, lam, beta):
        if weight_update == "pseudoinverse":
            return update_conv_weights(x_in, y_target, w_old, lam, beta, clip=clip, slope=slope)
        return update_conv_weights_orthogonal(x_in, y_target, w_old, lam, beta,
                                              clip=clip, slope=slope, scale_mode=orth_scale)

    @jax.jit
    def step_de(x_batch, y_onehot, weights, drifts, key, choice, beta: float = 0.06,
                mu: float = 1.2):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3, kpop = jax.random.split(key, 4)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        # ---- single base forward pass through the real noisy chip ----------
        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope, noise_cfg)
        y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope, noise_cfg)
        y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope, noise_cfg)

        ones = jnp.ones((B, 1), dtype=jnp.float32)

        def logits_from_y3(y3x):
            return jnp.concatenate([y3x.reshape(B, -1), ones], axis=1) @ w_out

        def loss_from_y3(y3x):
            return jnp.mean((logits_from_y3(y3x) - z_target) ** 2, axis=-1)

        l_base = loss_from_y3(y3)  # (B,) base per-example MSE

        # ---- top block: exact closed-form readout target (no linearisation of
        #      the chip is needed because the readout is linear) ---------------
        y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out,
                                        lam=lam_out, beta=beta, clip=clip)
        if weight_update == "orthogonal" and orth_top:
            w3_n = update_conv_weights_orthogonal(y2, y3_opt, w3, lam_w3, beta,
                                                  clip=clip, slope=slope, scale_mode=orth_scale)
        else:
            w3_n = update_conv_weights(y2, y3_opt, w3, lam_w3, beta, clip=clip, slope=slope)

        # ---- DE search at layer 2 (Y2 -> W3 -> readout) ---------------------
        def search_y2():
            pop2 = generate_antithetic_population(kpop, y2.shape, K=K, eps=eps, mode=pop_mode)

            def upper_loss2(y2_pert):
                y3_pert = forward_photonic_custom(y2_pert, w3, (B, 4, 4, 128), d3, k3,
                                                  bits, det_noise, slope, noise_cfg)
                return loss_from_y3(y3_pert)

            l_cand2 = jax.vmap(upper_loss2)(y2 + pop2)  # (K,B)
            return de_select_delta_y(y2, pop2, l_base, l_cand2, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        # ---- DE search at layer 1 (Y1 -> W2 -> W3 -> readout) ---------------
        def search_y1():
            pop1 = generate_antithetic_population(kpop, y1.shape, K=K, eps=eps, mode=pop_mode)

            def upper_loss1(y1_pert):
                y2_pert = forward_photonic_custom(y1_pert, w2, (B, 8, 8, 64), d2, k2,
                                                  bits, det_noise, slope, noise_cfg)
                y3_pert = forward_photonic_custom(y2_pert, w3, (B, 4, 4, 128), d3, k3,
                                                  bits, det_noise, slope, noise_cfg)
                return loss_from_y3(y3_pert)

            l_cand1 = jax.vmap(upper_loss1)(y1 + pop1)  # (K,B)
            return de_select_delta_y(y1, pop1, l_base, l_cand1, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        def update_mid(_):
            y2_opt = search_y2()
            w2_n = _wupdate(y1, y2_opt, w2, lam_w2, beta * 0.8)
            return w1, w2_n

        def update_full(_):
            y2_opt = search_y2()
            y1_opt = search_y1()
            w2_n = _wupdate(y1, y2_opt, w2, lam_w2, beta * 0.8)
            w1_n = _wupdate(x_batch, y1_opt, w1, lam_w1, beta * 0.6)
            return w1_n, w2_n

        w1_n, w2_n = jax.lax.switch(
            choice,
            [lambda _: (w1, w2), update_mid, update_full],
            operand=None,
        )
        loss = jnp.mean(l_base)
        return (w1_n, w2_n, w3_n, w_out_n), loss

    return step_de


def sample_subchain_choice(rng, p_top: float = 0.30, p_mid: float = 0.35,
                           p_full: float = 0.35) -> int:
    """Stochastic layer/sub-chain mixing: 0=top, 1=mid, 2=full."""
    u = rng.random()
    if u < p_top:
        return 0
    if u < p_top + p_mid:
        return 1
    return 2
