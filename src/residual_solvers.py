"""Residual-connection variant of the photonic CNN and in-situ solvers.

Motivation: residual/skip connections are normally motivated by gradient flow
during backpropagation.  Here we test whether they also help in a strictly
forward-only in-situ setting (DE-DeltaY) and in the linearised LM-DeltaY
control.  The residual path is a fixed, parameter-free shortcut

    y_l = phi(X_l W_l) + S_l(y_{l-1}),
    S_l(prev) = repeat(avgpool_2x2(prev), 2, axis=-1),

so layer 2 (32 -> 64 channels) and layer 3 (64 -> 128 channels) receive a
2x spatial-downsampled, channel-repeated copy of the previous activation.
The shortcut has no trainable weights and is identical in the ideal and
photonic forward paths.  The analytical M-step subtracts the known shortcut
before solving the linear least-squares target for W_l.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from .model import (
    DEFAULT_CLIP,
    DEFAULT_SLOPE,
    forward_conv,
    im2col,
    leaky_relu,
    update_conv_weights,
    update_linear_weights,
    z_target_from_onehot,
)
from .photonic_hw import forward_photonic_custom, quantize_weights
from .de_solvers import (
    de_select_delta_y,
    generate_antithetic_population,
    orthogonal_procrustes_target,
    update_conv_weights_orthogonal,
)
from .solvers import solve_min_delta_y_linear


def residual_skip(prev, out_shape):
    """Fixed parameter-free residual shortcut: 2x2 average-pool + channel repeat."""
    B, H, W, C = prev.shape
    B2, Ho, Wo, Co = out_shape
    if H == Ho and W == Wo and C == Co:
        return prev
    if H == 2 * Ho and W == 2 * Wo:
        pooled = prev.reshape(B, Ho, 2, Wo, 2, C).mean(axis=(2, 4))  # (B,Ho,Wo,C)
    else:
        raise ValueError(f"residual_skip: unsupported spatial shapes {prev.shape} -> {out_shape}")
    if Co == C:
        out = pooled
    elif Co % C == 0:
        out = jnp.repeat(pooled, Co // C, axis=-1)
    elif C % Co == 0:
        rep = C // Co
        out = pooled.reshape(B, Ho, Wo, Co, rep).mean(axis=-1)
    else:
        raise ValueError(f"residual_skip: unsupported channel shapes {prev.shape} -> {out_shape}")
    return out.reshape(out_shape)


def forward_conv_photonic_residual(x_in, w, out_shape, static_drift, noise_key, bits: int = 6,
                                   det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    """Photonic conv layer with a fixed forward residual shortcut after activation."""
    w_hw = quantize_weights(w, bits=bits) * static_drift
    X_col = im2col(x_in)
    Z = X_col @ w_hw
    noise = jax.random.normal(noise_key, Z.shape) * det_noise if det_noise > 0.0 else 0.0
    y = leaky_relu(Z + noise, slope).reshape(out_shape)
    return y + residual_skip(x_in, out_shape)


def forward_conv_ideal_residual(x_in, w, out_shape, slope: float = DEFAULT_SLOPE):
    return forward_conv(x_in, w, out_shape, slope) + residual_skip(x_in, out_shape)


def photonic_forward_net_residual(x_batch, weights, drifts, key, bits: int = 6,
                                  det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    w1, w2, w3, w_out = weights
    d1, d2, d3 = drifts
    k1, k2, k3 = jax.random.split(key, 3)
    B = x_batch.shape[0]
    y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope)
    y2 = forward_conv_photonic_residual(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope)
    y3 = forward_conv_photonic_residual(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    return y3_bias @ w_out


def ideal_forward_net_residual(x_batch, weights, slope: float = DEFAULT_SLOPE):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv_ideal_residual(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv_ideal_residual(y2, w3, (B, 4, 4, 128), slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    return y3_bias @ w_out


@jax.jit(static_argnames=("bits", "det_noise", "slope"))
def predict_photonic_residual(x_batch, weights, drifts, key, bits: int = 6,
                              det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(photonic_forward_net_residual(x_batch, weights, drifts, key, bits, det_noise, slope), axis=-1)


@jax.jit(static_argnames=("slope",))
def predict_ideal_residual(x_batch, weights, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(ideal_forward_net_residual(x_batch, weights, slope), axis=-1)


def _wupdate_res(prev_act, out_target, w_old, lam, beta, weight_update="pseudoinverse",
                 orth_scale="none", clip: float = DEFAULT_CLIP, slope: float = DEFAULT_SLOPE):
    """Analytical M-step for a residual layer: subtract the known shortcut."""
    conv_target = out_target - residual_skip(prev_act, out_target.shape)
    if weight_update == "pseudoinverse":
        return update_conv_weights(prev_act, conv_target, w_old, lam, beta, clip=clip, slope=slope)
    return update_conv_weights_orthogonal(prev_act, conv_target, w_old, lam, beta,
                                          clip=clip, slope=slope, scale_mode=orth_scale)


def solve_min_delta_y_conv_residual(y_prev, y_curr_opt, w_conv, mu: float = 1.0,
                                    cg_maxiter: int = 4, slope: float = DEFAULT_SLOPE):
    """LM/CG target for a residual layer (Jacobian includes the fixed shortcut)."""
    out_shape = y_curr_opt.shape

    def layer_fn(x):
        return forward_conv_ideal_residual(x, w_conv, out_shape, slope)

    y_curr_pred, vjp_fn = jax.vjp(layer_fn, y_prev)
    err = y_curr_pred - y_curr_opt
    (rhs,) = vjp_fn(-err)

    def normal_op(v):
        _, jvp_v = jax.jvp(layer_fn, (y_prev,), (v,))
        (jt_j_v,) = vjp_fn(jvp_v)
        return jt_j_v + mu * v

    delta_y, _ = cg(normal_op, rhs, maxiter=cg_maxiter)
    return jnp.clip(y_prev + delta_y, -6.0, 6.0)


def make_lm_insitu_step_residual(bits: int, det_noise: float, lam_scale: float,
                                 slope: float = DEFAULT_SLOPE, cg_maxiter: int = 4,
                                 base_lams=(10.0, 5.0, 2.0, 1.0), clip: float = DEFAULT_CLIP):
    """LM-DeltaY control with residual skip connections in layers 2 and 3."""
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)

    @jax.jit
    def step_lm_res(x_batch, y_onehot, weights, drifts, key, choice, mu: float = 1.2,
                    beta: float = 0.06):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope)
        y2 = forward_conv_photonic_residual(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope)
        y3 = forward_conv_photonic_residual(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope)
        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        loss = jnp.mean(((y3_bias @ w_out) - z_target) ** 2)

        y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out,
                                        lam=lam_out, beta=beta, clip=clip)
        w3_n = _wupdate_res(y2, y3_opt, w3, lam_w3, beta, weight_update="pseudoinverse",
                            clip=clip, slope=slope)

        def update_lower(_):
            y2_opt = solve_min_delta_y_conv_residual(y2, y3_opt, w3, mu=mu,
                                                     cg_maxiter=cg_maxiter, slope=slope)
            w2_n = _wupdate_res(y1, y2_opt, w2, lam_w2, beta * 0.8, weight_update="pseudoinverse",
                                clip=clip, slope=slope)
            y1_opt = solve_min_delta_y_conv_residual(y1, y2_opt, w2, mu=mu,
                                                     cg_maxiter=cg_maxiter, slope=slope)
            w1_n = update_conv_weights(x_batch, y1_opt, w1, lam_w1, beta * 0.6, clip=clip, slope=slope)
            return w1_n, w2_n

        w1_n, w2_n = jax.lax.cond(choice == 1, update_lower, lambda _: (w1, w2), operand=None)
        return (w1_n, w2_n, w3_n, w_out_n), loss

    return step_lm_res


def make_de_insitu_step_residual(bits: int, det_noise: float, lam_scale: float,
                                 K: int = 8, eps: float = 1.0, eta: float = 1.0,
                                 pop_mode: str = "channel", use_de_tail: bool = False, F: float = 0.5,
                                 weight_update: str = "pseudoinverse", orth_scale: str = "none",
                                 slope: float = DEFAULT_SLOPE,
                                 base_lams=(10.0, 5.0, 2.0, 1.0), clip: float = DEFAULT_CLIP):
    """DE-DeltaY with residual shortcuts in layers 2 and 3.

    Candidate perturbations are propagated through the *residual* upper
    photonic layers, so the DE search sees the same forward shortcuts as the
    deployed network.  The analytical M-step subtracts the known shortcut.
    """
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)

    def _wres(prev_act, out_target, w_old, lam, beta):
        if weight_update == "pseudoinverse":
            return _wupdate_res(prev_act, out_target, w_old, lam, beta,
                                weight_update="pseudoinverse", clip=clip, slope=slope)
        return _wupdate_res(prev_act, out_target, w_old, lam, beta,
                            weight_update="orthogonal", orth_scale=orth_scale, clip=clip, slope=slope)

    @jax.jit
    def step_de_res(x_batch, y_onehot, weights, drifts, key, choice, beta: float = 0.04,
                    mu: float = 1.2):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3, kpop = jax.random.split(key, 4)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope)
        y2 = forward_conv_photonic_residual(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope)
        y3 = forward_conv_photonic_residual(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope)
        ones = jnp.ones((B, 1), dtype=jnp.float32)

        def logits_from_y3(y3x):
            return jnp.concatenate([y3x.reshape(B, -1), ones], axis=1) @ w_out

        def loss_from_y3(y3x):
            return jnp.mean((logits_from_y3(y3x) - z_target) ** 2, axis=-1)

        l_base = loss_from_y3(y3)
        y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out,
                                        lam=lam_out, beta=beta, clip=clip)
        w3_n = _wres(y2, y3_opt, w3, lam_w3, beta)

        def search_y2():
            pop2 = generate_antithetic_population(kpop, y2.shape, K=K, eps=eps, mode=pop_mode)

            def upper_loss2(y2_pert):
                y3_pert = forward_conv_photonic_residual(y2_pert, w3, (B, 4, 4, 128), d3, k3,
                                                         bits, det_noise, slope)
                return loss_from_y3(y3_pert)

            l_cand2 = jax.vmap(upper_loss2)(y2 + pop2)
            return de_select_delta_y(y2, pop2, l_base, l_cand2, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        def search_y1():
            pop1 = generate_antithetic_population(kpop, y1.shape, K=K, eps=eps, mode=pop_mode)

            def upper_loss1(y1_pert):
                y2_pert = forward_conv_photonic_residual(y1_pert, w2, (B, 8, 8, 64), d2, k2,
                                                         bits, det_noise, slope)
                y3_pert = forward_conv_photonic_residual(y2_pert, w3, (B, 4, 4, 128), d3, k3,
                                                         bits, det_noise, slope)
                return loss_from_y3(y3_pert)

            l_cand1 = jax.vmap(upper_loss1)(y1 + pop1)
            return de_select_delta_y(y1, pop1, l_base, l_cand1, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        def update_mid(_):
            y2_opt = search_y2()
            w2_n = _wres(y1, y2_opt, w2, lam_w2, beta * 0.8)
            return w1, w2_n

        def update_full(_):
            y2_opt = search_y2()
            y1_opt = search_y1()
            w2_n = _wres(y1, y2_opt, w2, lam_w2, beta * 0.8)
            w1_n = update_conv_weights(x_batch, y1_opt, w1, lam_w1, beta * 0.6, clip=clip, slope=slope)
            return w1_n, w2_n

        w1_n, w2_n = jax.lax.switch(
            choice,
            [lambda _: (w1, w2), update_mid, update_full],
            operand=None,
        )
        return (w1_n, w2_n, w3_n, w_out_n), jnp.mean(l_base)

    return step_de_res
