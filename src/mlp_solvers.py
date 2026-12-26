"""Standard 5-layer MLP (GIFT-style 784-500-100-100-10) with photonic
hardware model and forward-only DE-DeltaY / analytic M-step solvers.

The architecture follows the shallower ONN studied by Kosmella et al.
(GIFT, arXiv:2506.22122): layer widths 784 -> 500 -> 100 -> 100 -> 10,
i.e. input plus three hidden layers and a linear readout.  For compatibility
with the analytic inverse activation we use leaky ReLU (alpha=0.4) instead of
tanh; weights, static multiplicative drift and detector noise are modelled as
in the main 3-layer photonic CNN.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .model import (
    DEFAULT_CLIP,
    DEFAULT_SLOPE,
    inv_leaky_relu,
    leaky_relu,
    update_linear_weights,
    z_target_from_onehot,
)
from .photonic_hw import quantize_weights
from .de_solvers import (
    de_select_delta_y,
    generate_antithetic_population,
    orthogonal_procrustes_target,
    update_conv_weights_orthogonal,
)
from .model import im2col


DEFAULT_DIMS = (784, 500, 100, 100, 10)


def init_mlp_weights(key, dims=DEFAULT_DIMS, scale: float = 1.0):
    ks = jax.random.split(key, 4)
    d0, d1, d2, d3, d4 = dims
    w1 = jax.random.normal(ks[0], (d0 + 1, d1)) * jnp.sqrt(2.0 / d0) * scale
    w2 = jax.random.normal(ks[1], (d1 + 1, d2)) * jnp.sqrt(2.0 / d1) * scale
    w3 = jax.random.normal(ks[2], (d2 + 1, d3)) * jnp.sqrt(2.0 / d2) * scale
    w4 = jax.random.normal(ks[3], (d3 + 1, d4)) * jnp.sqrt(1.0 / d3) * 0.1 * scale
    return (w1, w2, w3, w4)


def make_mlp_drifts(key, weights, drift_std: float):
    if drift_std == 0.0:
        return tuple(jnp.ones_like(w) for w in weights[:3])
    ks = jax.random.split(key, 3)
    return tuple(1.0 + jax.random.normal(k, w.shape) * drift_std for k, w in zip(ks, weights[:3]))


def _with_bias(x):
    return jnp.concatenate([x, jnp.ones((x.shape[0], 1), dtype=jnp.float32)], axis=1)


def forward_mlp_layer_photonic(x_in, w, drift, key, bits: int = 6,
                               det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    xb = _with_bias(x_in)
    w_hw = quantize_weights(w, bits=bits) * drift
    z = xb @ w_hw
    if det_noise > 0.0:
        z = z + jax.random.normal(key, z.shape) * det_noise
    return leaky_relu(z, slope)


def forward_mlp_layer_ideal(x_in, w, slope: float = DEFAULT_SLOPE):
    return leaky_relu(_with_bias(x_in) @ w, slope)


def forward_mlp_net_photonic(x_batch, weights, drifts, key, bits: int = 6,
                             det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    w1, w2, w3, w4 = weights
    d1, d2, d3 = drifts
    k1, k2, k3 = jax.random.split(key, 3)
    h1 = forward_mlp_layer_photonic(x_batch, w1, d1, k1, bits, det_noise, slope)
    h2 = forward_mlp_layer_photonic(h1, w2, d2, k2, bits, det_noise, slope)
    h3 = forward_mlp_layer_photonic(h2, w3, d3, k3, bits, det_noise, slope)
    return _with_bias(h3) @ w4


def forward_mlp_net_ideal(x_batch, weights, slope: float = DEFAULT_SLOPE):
    w1, w2, w3, w4 = weights
    h1 = forward_mlp_layer_ideal(x_batch, w1, slope)
    h2 = forward_mlp_layer_ideal(h1, w2, slope)
    h3 = forward_mlp_layer_ideal(h2, w3, slope)
    return _with_bias(h3) @ w4


@jax.jit(static_argnames=("bits", "det_noise", "slope"))
def predict_mlp_photonic(x_batch, weights, drifts, key, bits: int = 6,
                         det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(forward_mlp_net_photonic(x_batch, weights, drifts, key,
                                              bits, det_noise, slope), axis=-1)


@jax.jit(static_argnames=("slope",))
def predict_mlp_ideal(x_batch, weights, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(forward_mlp_net_ideal(x_batch, weights, slope), axis=-1)


def solve_min_delta_y_linear_vec(h_curr, z_target, w_out, mu: float = 1.2):
    """Closed-form target for the last hidden vector layer with linear readout."""
    hb = _with_bias(h_curr)
    err = hb @ w_out - z_target
    W = w_out[:-1, :]
    K = W.shape[1]
    M = mu * jnp.eye(K, dtype=jnp.float32) + W.T @ W
    alpha = jnp.linalg.solve(M, err.T).T
    delta = -(alpha @ W.T)
    return jnp.clip(h_curr + delta, -6.0, 6.0)


def update_mlp_weights(x_in, y_target, w_old, lam, beta, weight_update="pseudoinverse",
                       orth_scale="none", clip: float = DEFAULT_CLIP,
                       slope: float = DEFAULT_SLOPE):
    X = _with_bias(x_in)
    Z = inv_leaky_relu(y_target, slope)
    if weight_update == "pseudoinverse":
        D = X.shape[1]
        A = X.T @ X + lam * jnp.eye(D, dtype=jnp.float32)
        M = X.T @ Z
        w_ana = jnp.linalg.solve(A, M)
    elif weight_update == "orthogonal":
        # Reuse the Procrustes helper by passing X and Z directly.
        A = X.T @ X + lam * jnp.eye(X.shape[1], dtype=jnp.float32)
        M = X.T @ Z
        U, S, Vt = jnp.linalg.svd(M, full_matrices=False)
        if orth_scale == "none":
            g = jnp.array(1.0, dtype=jnp.float32)
        elif orth_scale == "mean_norm":
            w_ana = jnp.linalg.solve(A, M)
            g = jnp.linalg.norm(w_ana) / jnp.sqrt(float(Z.shape[1]))
        else:
            w_ana = jnp.linalg.solve(A, M)
            g = jnp.linalg.norm(w_ana) / jnp.linalg.norm(U @ Vt)
        w_ana = g * (U @ Vt)
    else:
        raise ValueError(weight_update)
    w_new = (1.0 - beta) * w_old + beta * w_ana
    return jnp.clip(w_new, -clip, clip)


def _mlp_antithetic_population(key, shape, K: int, eps: float):
    """K antithetic RMS-normalised elementwise candidates for a 2-D activation."""
    if K % 2 != 0:
        raise ValueError("K must be even")
    B, D = shape
    half = K // 2
    keys = jax.random.split(key, half)
    base = jax.vmap(lambda k: jax.random.normal(k, (B, D)))(keys)
    rms = jnp.sqrt(jnp.mean(base ** 2, axis=(1, 2), keepdims=True) + 1e-12)
    base = base / rms
    return jnp.concatenate([base, -base], axis=0) * eps


def make_mlp_de_step(bits: int, det_noise: float, lam_scale: float,
                     K: int = 8, eps: float = 1.0, eta: float = 1.0,
                     use_de_tail: bool = False, F: float = 0.5,
                     weight_update: str = "pseudoinverse", orth_scale: str = "none",
                     slope: float = DEFAULT_SLOPE,
                     base_lams=(10.0, 5.0, 2.0, 1.0), clip: float = DEFAULT_CLIP):
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)

    def _wup(x_in, y_target, w_old, lam, beta):
        return update_mlp_weights(x_in, y_target, w_old, lam, beta,
                                  weight_update=weight_update, orth_scale=orth_scale,
                                  clip=clip, slope=slope)

    @jax.jit
    def step(x_batch, y_onehot, weights, drifts, key, choice, beta: float = 0.04,
             mu: float = 1.2):
        w1, w2, w3, w4 = weights
        d1, d2, d3 = drifts
        k1, k2, k3, kpop = jax.random.split(key, 4)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        h1 = forward_mlp_layer_photonic(x_batch, w1, d1, k1, bits, det_noise, slope)
        h2 = forward_mlp_layer_photonic(h1, w2, d2, k2, bits, det_noise, slope)
        h3 = forward_mlp_layer_photonic(h2, w3, d3, k3, bits, det_noise, slope)
        logits = _with_bias(h3) @ w4
        l_base = jnp.mean((logits - z_target) ** 2, axis=-1)

        def loss_from_h3(h3x):
            return jnp.mean((_with_bias(h3x) @ w4 - z_target) ** 2, axis=-1)

        h3_opt = solve_min_delta_y_linear_vec(h3, z_target, w4, mu=mu)
        w4_n = update_linear_weights(h3_opt, z_target, w4, lam=lam_out, beta=beta, clip=clip)
        # Top hidden layer uses exact linear readout target + Ridge in both variants.
        w3_n = update_mlp_weights(h2, h3_opt, w3, lam_w3, beta,
                                  weight_update="pseudoinverse", clip=clip, slope=slope)

        def search_h2():
            pop = _mlp_antithetic_population(kpop, h2.shape, K, eps)

            def upper(h2_pert):
                h3p = forward_mlp_layer_photonic(h2_pert, w3, d3, k3, bits, det_noise, slope)
                return loss_from_h3(h3p)

            l_cand = jax.vmap(upper)(h2 + pop)
            return de_select_delta_y(h2, pop, l_base, l_cand, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        def search_h1():
            pop = _mlp_antithetic_population(kpop, h1.shape, K, eps)

            def upper(h1_pert):
                h2p = forward_mlp_layer_photonic(h1_pert, w2, d2, k2, bits, det_noise, slope)
                h3p = forward_mlp_layer_photonic(h2p, w3, d3, k3, bits, det_noise, slope)
                return loss_from_h3(h3p)

            l_cand = jax.vmap(upper)(h1 + pop)
            return de_select_delta_y(h1, pop, l_base, l_cand, eta=eta,
                                     use_de_tail=use_de_tail, F=F)

        def update_mid(_):
            h2_opt = search_h2()
            w2_n = _wup(h1, h2_opt, w2, lam_w2, beta * 0.8)
            return w1, w2_n

        def update_full(_):
            h2_opt = search_h2()
            h1_opt = search_h1()
            w2_n = _wup(h1, h2_opt, w2, lam_w2, beta * 0.8)
            w1_n = _wup(x_batch, h1_opt, w1, lam_w1, beta * 0.6)
            return w1_n, w2_n

        w1_n, w2_n = jax.lax.switch(
            choice, [lambda _: (w1, w2), update_mid, update_full], operand=None)
        return (w1_n, w2_n, w3_n, w4_n), jnp.mean(l_base)

    return step
