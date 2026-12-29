"""Core proposed in-situ solver: Levenberg-Marquardt delta-Y + Ridge weights
with stochastic Random Sub-chains.

All functions preserve the exact numerics of the legacy scripts at seed=42
(``no_ideal_adam.py``, ``photonic_stress_benchmark.py``, ``xyx_mix.py``,
``mark_ph5_comb_reg.py``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.sparse.linalg import cg

from .model import (
    DEFAULT_CLIP,
    DEFAULT_SLOPE,
    forward_conv,
    im2col,
    inv_leaky_relu,
    update_conv_weights,
    update_linear_weights,
    z_target_from_onehot,
)
from .photonic_hw import forward_photonic_custom, predict_photonic


# ----------------------------------------------------------------------------
# 1. Levenberg-Marquardt delta-Y solvers
# ----------------------------------------------------------------------------
def solve_min_delta_y_linear(y_curr, z_target, w_out, mu: float = 1.0):
    """Closed-form minimal delta_Y for the linear readout layer (Woodbury)."""
    B, H, W_dim, C = y_curr.shape
    y_flat = y_curr.reshape(B, -1)
    W = w_out[:-1, :]
    b = w_out[-1:, :]
    err = (y_flat @ W + b) - z_target
    _, K = W.shape
    M = mu * jnp.eye(K, dtype=jnp.float32) + (W.T @ W)
    alpha = jnp.linalg.solve(M, err.T).T
    delta_y_flat = -(alpha @ W.T)
    return jnp.clip((y_flat + delta_y_flat).reshape(B, H, W_dim, C), -6.0, 6.0)


def solve_min_delta_y_conv(y_prev, y_curr_opt, w_conv, mu: float = 1.0,
                           cg_maxiter: int = 4, slope: float = DEFAULT_SLOPE):
    """Conjugate-gradient solution of the damped normal equations for delta_Y."""
    out_shape = y_curr_opt.shape

    def layer_fn(x):
        return forward_conv(x, w_conv, out_shape, slope)

    y_curr_pred, vjp_fn = jax.vjp(layer_fn, y_prev)
    err = y_curr_pred - y_curr_opt
    (rhs,) = vjp_fn(-err)

    def normal_op(v):
        _, jvp_v = jax.jvp(layer_fn, (y_prev,), (v,))
        (jt_j_v,) = vjp_fn(jvp_v)
        return jt_j_v + mu * v

    delta_y, _ = cg(normal_op, rhs, maxiter=cg_maxiter)
    return jnp.clip(y_prev + delta_y, -6.0, 6.0)


# ----------------------------------------------------------------------------
# 2. In-situ LM-deltaY step on the photonic chip (benchmark formulation)
# ----------------------------------------------------------------------------
def make_lm_insitu_step(bits: int, det_noise: float, lam_scale: float,
                        slope: float = DEFAULT_SLOPE, cg_maxiter: int = 4,
                        base_lams=(10.0, 5.0, 2.0, 1.0), clip: float = DEFAULT_CLIP,
                        noise_cfg=None):
    """Build jitted step for the In-situ LM-deltaY + Random Sub-chains method.

    ``base_lams`` are (w_out, w3, w2, w1) and are multiplied by ``lam_scale``.
    The physical forward pass is the *only* chip access per batch.
    """
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)

    @jax.jit
    def step_lm(x_batch, y_onehot, weights, drifts, key, choice, mu: float = 1.2,
                beta: float = 0.06):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope, noise_cfg)
        y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope, noise_cfg)
        y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope, noise_cfg)

        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        loss = jnp.mean(((y3_bias @ w_out) - z_target) ** 2)

        y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out,
                                        lam=lam_out, beta=beta, clip=clip)
        w3_n = update_conv_weights(y2, y3_opt, w3, lam=lam_w3, beta=beta, clip=clip, slope=slope)

        def update_lower(_):
            y2_opt = solve_min_delta_y_conv(y2, y3_opt, w3, mu=mu, cg_maxiter=cg_maxiter, slope=slope)
            w2_n = update_conv_weights(y1, y2_opt, w2, lam=lam_w2, beta=beta * 0.8, clip=clip, slope=slope)
            y1_opt = solve_min_delta_y_conv(y1, y2_opt, w2, mu=mu, cg_maxiter=cg_maxiter, slope=slope)
            w1_n = update_conv_weights(x_batch, y1_opt, w1, lam=lam_w1, beta=beta * 0.6, clip=clip, slope=slope)
            return w1_n, w2_n

        w1_n, w2_n = lax.cond(choice == 1, update_lower, lambda _: (w1, w2), operand=None)
        return (w1_n, w2_n, w3_n, w_out_n), loss

    return step_lm


def make_markov_insitu_step(lam_scale: float = 1.0, slope: float = DEFAULT_SLOPE,
                            cg_maxiter: int = 4,
                            base_lams=(30.0, 40.0, 35.0, 25.0), clip: float = DEFAULT_CLIP):
    """In-situ Markov step from ``no_ideal_adam.py`` (fixed high regularization)."""
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in base_lams)

    @jax.jit
    def insitu_markov_step(x_batch, y_onehot, weights, drifts, key, choice, mu: float = 1.2,
                           beta: float = 0.06):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, 6, 0.10, slope)
        y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, 6, 0.10, slope)
        y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, 6, 0.10, slope)

        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        loss = jnp.mean(((y3_bias @ w_out) - z_target) ** 2)

        y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out,
                                        lam=lam_out, beta=beta, clip=clip)
        w3_n = update_conv_weights(y2, y3_opt, w3, lam=lam_w3, beta=beta, clip=clip, slope=slope)

        def update_lower(_):
            y2_opt = solve_min_delta_y_conv(y2, y3_opt, w3, mu=mu, cg_maxiter=cg_maxiter, slope=slope)
            w2_n = update_conv_weights(y1, y2_opt, w2, lam=lam_w2, beta=beta * 0.8, clip=clip, slope=slope)
            y1_opt = solve_min_delta_y_conv(y1, y2_opt, w2, mu=mu, cg_maxiter=cg_maxiter, slope=slope)
            w1_n = update_conv_weights(x_batch, y1_opt, w1, lam=lam_w1, beta=beta * 0.6, clip=clip, slope=slope)
            return w1_n, w2_n

        w1_n, w2_n = lax.cond(choice == 1, update_lower, lambda _: (w1, w2), operand=None)
        return (w1_n, w2_n, w3_n, w_out_n), loss

    return insitu_markov_step


# Default instance (no_ideal_adam.py behaviour, 6-bit / noise 0.10, 12% drifts)
insitu_markov_step = make_markov_insitu_step()


def random_subchain_choice(rng, p_full: float = 0.35) -> int:
    """Random Sub-chains: 1 = update the whole chain, 0 = top block only."""
    return int(rng.random() < p_full)


# ----------------------------------------------------------------------------
# 3. Explicit sub-chain variants (xyx_mix.py, clip 5.0, slope 0.4)
# ----------------------------------------------------------------------------
def _forward_ideal_chain(x_batch, weights, slope=DEFAULT_SLOPE):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv(y2, w3, (B, 4, 4, 128), slope)
    return y1, y2, y3


def _loss_from_activations(y3, w_out, z_target):
    B = y3.shape[0]
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    return jnp.mean(((y3_bias @ w_out) - z_target) ** 2)


@jax.jit
def step_subchain_top(x_batch, y_onehot, weights, mu: float = 1.0, beta: float = 0.06):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    _, y2, y3 = _forward_ideal_chain(x_batch, weights)
    loss = _loss_from_activations(y3, w_out, z_target)
    y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=10.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2, y3_opt, w3, lam=5.0, beta=beta, clip=5.0)
    return (w1, w2, w3_new, w_out_new), loss


@jax.jit
def step_subchain_mid(x_batch, y_onehot, weights, mu: float = 1.2, beta: float = 0.05):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    y1, y2, y3 = _forward_ideal_chain(x_batch, weights)
    loss = _loss_from_activations(y3, w_out, z_target)
    y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
    y2_opt = solve_min_delta_y_conv(y2, y3_opt, w3, mu=mu)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=10.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2_opt, y3_opt, w3, lam=5.0, beta=beta, clip=5.0)
    w2_new = update_conv_weights(y1, y2_opt, w2, lam=2.0, beta=beta, clip=5.0)
    return (w1, w2_new, w3_new, w_out_new), loss


@jax.jit
def step_subchain_low(x_batch, y_onehot, weights, mu: float = 1.5, beta: float = 0.04):
    w1, w2, w3, w_out = weights
    z_target = z_target_from_onehot(y_onehot)
    y1, y2, y3 = _forward_ideal_chain(x_batch, weights)
    loss = _loss_from_activations(y3, w_out, z_target)
    y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
    y2_opt = solve_min_delta_y_conv(y2, y3_opt, w3, mu=mu)
    y1_opt = solve_min_delta_y_conv(y1, y2_opt, w2, mu=mu)
    w2_new = update_conv_weights(y1_opt, y2_opt, w2, lam=2.0, beta=beta, clip=5.0)
    w1_new = update_conv_weights(x_batch, y1_opt, w1, lam=1.0, beta=beta, clip=5.0)
    return (w1_new, w2_new, w3, w_out), loss


@jax.jit
def step_subchain_full(x_batch, y_onehot, weights, mu: float = 1.0, beta: float = 0.04):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    y1, y2, y3 = _forward_ideal_chain(x_batch, weights)
    loss = _loss_from_activations(y3, w_out, z_target)
    y3_opt = solve_min_delta_y_linear(y3, z_target, w_out, mu=mu)
    y2_opt = solve_min_delta_y_conv(y2, y3_opt, w3, mu=mu)
    y1_opt = solve_min_delta_y_conv(y1, y2_opt, w2, mu=mu)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=10.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2_opt, y3_opt, w3, lam=5.0, beta=beta, clip=5.0)
    w2_new = update_conv_weights(y1_opt, y2_opt, w2, lam=2.0, beta=beta, clip=5.0)
    w1_new = update_conv_weights(x_batch, y1_opt, w1, lam=1.0, beta=beta, clip=5.0)
    return (w1_new, w2_new, w3_new, w_out_new), loss


# ----------------------------------------------------------------------------
# 4. Progressive-unfreeze stages (mark_ph5_comb_reg.py, slope 0.5, clip 5.0)
# ----------------------------------------------------------------------------
@jax.jit
def step_stage1_head(x_batch, y_onehot, weights, beta: float = 0.15):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    _, _, y3 = _forward_ideal_chain(x_batch, weights, slope=0.5)
    loss = _loss_from_activations(y3, w_out, z_target)
    w_out_new = update_linear_weights(y3.reshape(B, -1), z_target, w_out, lam=10.0, beta=beta, clip=5.0)
    return (w1, w2, w3, w_out_new), loss


@jax.jit
def step_stage2_w3(x_batch, y_onehot, weights, lr_state: float = 0.25, beta: float = 0.10):
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    _, y2, y3 = _forward_ideal_chain(x_batch, weights, slope=0.5)
    y3_flat = y3.reshape(B, -1)
    y3_bias = jnp.concatenate([y3_flat, jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_out = (y3_bias @ w_out) - z_target
    loss = jnp.mean(err_out ** 2)
    y3_opt = jnp.clip(y3 - lr_state * (err_out @ w_out[:-1].T).reshape(y3.shape), -8.0, 8.0)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=8.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=0.5)
    return (w1, w2, w3_new, w_out_new), loss


@jax.jit
def step_stage3_w2(x_batch, y_onehot, weights, lr_state: float = 0.25, beta: float = 0.08):
    from .baselines import backward_state_step

    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    y1, y2, y3 = _forward_ideal_chain(x_batch, weights, slope=0.5)
    y3_flat = y3.reshape(B, -1)
    y3_bias = jnp.concatenate([y3_flat, jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_out = (y3_bias @ w_out) - z_target
    loss = jnp.mean(err_out ** 2)
    y3_opt = jnp.clip(y3 - lr_state * (err_out @ w_out[:-1].T).reshape(y3.shape), -8.0, 8.0)
    y2_opt = backward_state_step(y2, y3_opt, w3, lr_state=lr_state, slope=0.5)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=8.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2_opt, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=0.5)
    w2_new = update_conv_weights(y1, y2_opt, w2, lam=2.0, beta=beta, clip=5.0, slope=0.5)
    return (w1, w2_new, w3_new, w_out_new), loss


@jax.jit
def step_stage4_all(x_batch, y_onehot, weights, lr_state: float = 0.25, beta: float = 0.05):
    from .baselines import backward_state_step

    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    z_target = z_target_from_onehot(y_onehot)
    y1, y2, y3 = _forward_ideal_chain(x_batch, weights, slope=0.5)
    y3_flat = y3.reshape(B, -1)
    y3_bias = jnp.concatenate([y3_flat, jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_out = (y3_bias @ w_out) - z_target
    loss = jnp.mean(err_out ** 2)
    y3_opt = jnp.clip(y3 - lr_state * (err_out @ w_out[:-1].T).reshape(y3.shape), -8.0, 8.0)
    y2_opt = backward_state_step(y2, y3_opt, w3, lr_state=lr_state, slope=0.5)
    y1_opt = backward_state_step(y1, y2_opt, w2, lr_state=lr_state, slope=0.5)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=8.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2_opt, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=0.5)
    w2_new = update_conv_weights(y1_opt, y2_opt, w2, lam=2.0, beta=beta, clip=5.0, slope=0.5)
    w1_new = update_conv_weights(x_batch, y1_opt, w1, lam=1.0, beta=beta, clip=5.0, slope=0.5)
    return (w1_new, w2_new, w3_new, w_out_new), loss
