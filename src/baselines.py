"""Baselines for the photonic benchmark.

  * Off-chip Adam (digital, ideal forward backprop)
  * QAT / Noise-aware Adam (straight-through quantization + hardware noise + drift)
  * Forward-Forward (Spatial label modulation + analytical Readout)
  * In-situ Photonic DFA (Direct Feedback Alignment with static random projections)
  * In-situ Sliding Window (1st-order state correction + Ridge weights)
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .model import (
    DEFAULT_CLIP,
    DEFAULT_SLOPE,
    forward_conv,
    forward_net_ideal,
    im2col,
    update_conv_weights,
    update_linear_weights,
    z_target_from_onehot,
)
from .photonic_hw import (
    forward_photonic_custom,
    forward_conv_photonic_ste,
    quantize_weights,
)
from .solvers import solve_min_delta_y_conv, solve_min_delta_y_linear


# ============================================================================
# 1. Off-chip Adam (trained in ideal digital arithmetic)
# ============================================================================
def mse_loss_fn(weights, x_batch, y_onehot, slope: float = DEFAULT_SLOPE):
    logits = forward_net_ideal(x_batch, weights, slope)
    z_target = z_target_from_onehot(y_onehot)
    return jnp.mean((logits - z_target) ** 2)


def make_adam_step(slope: float = DEFAULT_SLOPE, lr: float = 1e-3):
    @jax.jit
    def adam_step(x_batch, y_onehot, weights, opt_state, step):
        loss, grads = jax.value_and_grad(mse_loss_fn, argnums=0)(weights, x_batch, y_onehot, slope)
        m, v = opt_state
        new_m, new_v, new_w = [], [], []
        for w, g, m_i, v_i in zip(weights, grads, m, v):
            m_n = 0.9 * m_i + 0.1 * g
            v_n = 0.999 * v_i + 0.001 * (g ** 2)
            m_h = m_n / (1.0 - 0.9 ** step)
            v_h = v_n / (1.0 - 0.999 ** step)
            new_m.append(m_n)
            new_v.append(v_n)
            new_w.append(w - lr * m_h / (jnp.sqrt(v_h) + 1e-8))
        return tuple(new_w), (tuple(new_m), tuple(new_v)), loss

    return adam_step


adam_step = make_adam_step(slope=DEFAULT_SLOPE, lr=1e-3)


# ============================================================================
# 2. QAT / Noise-aware Adam (STE through quantization, noise + drift aware)
# ============================================================================
def make_qat_adam_step(bits: int = 6, det_noise: float = 0.10, slope: float = DEFAULT_SLOPE,
                       lr: float = 1e-3, noise_cfg=None):
    def qat_loss_fn(weights, x_batch, y_onehot, drifts, key):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)
        y1 = forward_conv_photonic_ste(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope, noise_cfg)
        y2 = forward_conv_photonic_ste(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope, noise_cfg)
        y3 = forward_conv_photonic_ste(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope, noise_cfg)
        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        return jnp.mean(((y3_bias @ w_out) - z_target) ** 2)

    @jax.jit
    def qat_adam_step(x_batch, y_onehot, weights, drifts, key, opt_state, step):
        loss, grads = jax.value_and_grad(qat_loss_fn, argnums=0)(
            weights, x_batch, y_onehot, drifts, key
        )
        m, v = opt_state
        new_m, new_v, new_w = [], [], []
        for w, g, m_i, v_i in zip(weights, grads, m, v):
            m_n = 0.9 * m_i + 0.1 * g
            v_n = 0.999 * v_i + 0.001 * (g ** 2)
            m_h = m_n / (1.0 - 0.9 ** step)
            v_h = v_n / (1.0 - 0.999 ** step)
            new_m.append(m_n)
            new_v.append(v_n)
            new_w.append(w - lr * m_h / (jnp.sqrt(v_h) + 1e-8))
        return tuple(new_w), (tuple(new_m), tuple(new_v)), loss

    return qat_adam_step


# ============================================================================
# 3. Forward-Forward: Spatial label modulation + analytical Readout
#    (hinton_ff1.py, improved over the planar-label version in hinton_ff.py)
# ============================================================================
def make_label_patterns():
    grid_y, grid_x = np.meshgrid(np.linspace(-np.pi, np.pi, 32), np.linspace(-np.pi, np.pi, 32), indexing="ij")
    patterns = []
    for c in range(10):
        freq_x = (c % 5 + 1) * 1.5
        freq_y = (c // 5 + 1) * 1.5
        pat = np.sin(freq_x * grid_x + c) * np.cos(freq_y * grid_y - c)
        patterns.append(pat.astype(np.float32))
    return jnp.array(np.stack(patterns, axis=0))  # (10, 32, 32)


LABEL_PATTERNS = make_label_patterns()


def embed_spatial_label(x_img, y_onehot):
    pat = jnp.einsum("bc,chw->bhw", y_onehot, LABEL_PATTERNS)[..., None]
    return jnp.concatenate([x_img, pat * 0.5], axis=-1)


def relu(z):
    return jnp.maximum(0.0, z)


def centered_layer_norm(y, eps: float = 1e-5):
    y_centered = y - jnp.mean(y, axis=-1, keepdims=True)
    std = jnp.sqrt(jnp.mean(y_centered ** 2, axis=-1, keepdims=True) + eps)
    return y_centered / std


def forward_ff_layer(x_in, w, out_shape):
    X_col = im2col(x_in)
    Z = X_col @ w
    return relu(Z).reshape(out_shape)


def ff_layer_loss(w, x_pos, x_neg, out_shape, threshold: float = 1.5):
    y_pos = forward_ff_layer(x_pos, w, out_shape)
    y_neg = forward_ff_layer(x_neg, w, out_shape)
    g_pos = jnp.mean(y_pos ** 2, axis=(1, 2, 3))
    g_neg = jnp.mean(y_neg ** 2, axis=(1, 2, 3))
    loss_pos = jax.nn.softplus(-(g_pos - threshold))
    loss_neg = jax.nn.softplus(g_neg - threshold)
    reg = 1e-4 * jnp.mean(w ** 2)
    return jnp.mean(loss_pos + loss_neg) + reg


def update_single_ff_layer(w, m, v, x_pos, x_neg, out_shape, step, lr: float = 2e-3,
                           threshold: float = 1.5):
    loss, grad = jax.value_and_grad(ff_layer_loss)(w, x_pos, x_neg, out_shape, threshold)
    m_new = 0.9 * m + 0.1 * grad
    v_new = 0.999 * v + 0.001 * (grad ** 2)
    m_hat = m_new / (1.0 - 0.9 ** step)
    v_hat = v_new / (1.0 - 0.999 ** step)
    w_new = w - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
    return w_new, m_new, v_new, loss


def update_readout_weights(features, y_onehot, w_out, lam: float = 20.0, beta: float = 0.1):
    B, _ = features.shape
    z_target = z_target_from_onehot(y_onehot)
    feat_bias = jnp.concatenate([features, jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    _, D = feat_bias.shape
    A = feat_bias.T @ feat_bias + lam * jnp.eye(D, dtype=jnp.float32)
    w_ana = jnp.linalg.solve(A, feat_bias.T @ z_target)
    return (1.0 - beta) * w_out + beta * w_ana


@jax.jit
def ff_train_step(x_img, y_pos_oh, y_neg_oh, weights, w_out, opt_states, step, lr: float = 2e-3):
    w1, w2, w3 = weights
    (m1, v1), (m2, v2), (m3, v3) = opt_states
    B = x_img.shape[0]

    x_pos0 = embed_spatial_label(x_img, y_pos_oh)
    x_neg0 = embed_spatial_label(x_img, y_neg_oh)

    w1, m1, v1, loss1 = update_single_ff_layer(w1, m1, v1, x_pos0, x_neg0, (B, 16, 16, 32), step, lr)
    y1_pos = centered_layer_norm(forward_ff_layer(x_pos0, w1, (B, 16, 16, 32)))
    y1_neg = centered_layer_norm(forward_ff_layer(x_neg0, w1, (B, 16, 16, 32)))

    w2, m2, v2, loss2 = update_single_ff_layer(w2, m2, v2, y1_pos, y1_neg, (B, 8, 8, 64), step, lr)
    y2_pos = centered_layer_norm(forward_ff_layer(y1_pos, w2, (B, 8, 8, 64)))
    y2_neg = centered_layer_norm(forward_ff_layer(y1_neg, w2, (B, 8, 8, 64)))

    w3, m3, v3, loss3 = update_single_ff_layer(w3, m3, v3, y2_pos, y2_neg, (B, 4, 4, 128), step, lr)

    # Neutral (label-free) pass for the analytical readout
    x_neutral = jnp.concatenate([x_img, jnp.zeros((B, 32, 32, 1), dtype=jnp.float32)], axis=-1)
    y1_n = centered_layer_norm(forward_ff_layer(x_neutral, w1, (B, 16, 16, 32)))
    y2_n = centered_layer_norm(forward_ff_layer(y1_n, w2, (B, 8, 8, 64)))
    y3_n = centered_layer_norm(forward_ff_layer(y2_n, w3, (B, 4, 4, 128)))
    feats = jnp.concatenate([y2_n.reshape(B, -1), y3_n.reshape(B, -1)], axis=-1)
    w_out_new = update_readout_weights(feats, y_pos_oh, w_out, lam=25.0, beta=0.08)

    total_loss = (loss1 + loss2 + loss3) / 3.0
    return (w1, w2, w3), w_out_new, ((m1, v1), (m2, v2), (m3, v3)), total_loss


@jax.jit
def ff_predict_goodness(x_img, weights):
    w1, w2, w3 = weights
    B = x_img.shape[0]

    def goodness_for_class(class_idx):
        y_cand = jnp.broadcast_to(jax.nn.one_hot(class_idx, 10), (B, 10))
        x0 = embed_spatial_label(x_img, y_cand)
        y1 = forward_ff_layer(x0, w1, (B, 16, 16, 32))
        y2 = forward_ff_layer(centered_layer_norm(y1), w2, (B, 8, 8, 64))
        g2 = jnp.mean(y2 ** 2, axis=(1, 2, 3))
        y3 = forward_ff_layer(centered_layer_norm(y2), w3, (B, 4, 4, 128))
        g3 = jnp.mean(y3 ** 2, axis=(1, 2, 3))
        return g2 + g3

    all_goodness = jax.vmap(goodness_for_class)(jnp.arange(10))
    return jnp.argmax(all_goodness, axis=0)


@jax.jit
def ff_predict_readout(x_img, weights, w_out):
    w1, w2, w3 = weights
    B = x_img.shape[0]
    x_neutral = jnp.concatenate([x_img, jnp.zeros((B, 32, 32, 1), dtype=jnp.float32)], axis=-1)
    y1 = centered_layer_norm(forward_ff_layer(x_neutral, w1, (B, 16, 16, 32)))
    y2 = centered_layer_norm(forward_ff_layer(y1, w2, (B, 8, 8, 64)))
    y3 = centered_layer_norm(forward_ff_layer(y2, w3, (B, 4, 4, 128)))
    feats = jnp.concatenate([y2.reshape(B, -1), y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=-1)
    return jnp.argmax(feats @ w_out, axis=-1)


def init_ff_model(key):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = jax.random.normal(k1, (37, 32)) * jnp.sqrt(2.0 / 36)
    w2 = jax.random.normal(k2, (289, 64)) * jnp.sqrt(2.0 / 288)
    w3 = jax.random.normal(k3, (577, 128)) * jnp.sqrt(2.0 / 576)
    w_out = jax.random.normal(k4, (6145, 10)) * 0.01
    weights = (w1, w2, w3)
    opt_states = tuple((jnp.zeros_like(w), jnp.zeros_like(w)) for w in weights)
    return weights, w_out, opt_states


# --- Forward-Forward on the photonic chip (inference) -----------------------
def forward_ff_layer_photonic(x_in, w, out_shape, drift, key, bits: int = 6,
                              det_noise: float = 0.10):
    w_hw = quantize_weights(w, bits=bits) * drift
    X_col = im2col(x_in)
    Z = X_col @ w_hw
    noise = jax.random.normal(key, Z.shape) * det_noise
    return relu(Z + noise).reshape(out_shape)


@jax.jit(static_argnames=("bits", "det_noise"))
def ff_predict_readout_photonic(x_img, weights, w_out, drifts, key, bits: int = 6,
                                det_noise: float = 0.10):
    w1, w2, w3 = weights
    d1, d2, d3 = drifts
    k1, k2, k3 = jax.random.split(key, 3)
    B = x_img.shape[0]
    x_neutral = jnp.concatenate([x_img, jnp.zeros((B, 32, 32, 1), dtype=jnp.float32)], axis=-1)
    y1 = centered_layer_norm(forward_ff_layer_photonic(x_neutral, w1, (B, 16, 16, 32), d1, k1, bits, det_noise))
    y2 = centered_layer_norm(forward_ff_layer_photonic(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise))
    y3 = centered_layer_norm(forward_ff_layer_photonic(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise))
    feats = jnp.concatenate([y2.reshape(B, -1), y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=-1)
    return jnp.argmax(feats @ w_out, axis=-1)


# --- Legacy planar-label Forward-Forward (hinton_ff.py) helpers -------------
def embed_label(x_img, y_onehot):
    B, H, W, _ = x_img.shape
    label_planes = jnp.broadcast_to(y_onehot[:, None, None, :], (B, H, W, 10))
    return jnp.concatenate([x_img, label_planes], axis=-1)


def peer_norm(y, eps: float = 1e-5):
    norm = jnp.sqrt(jnp.mean(y ** 2, axis=-1, keepdims=True) + eps)
    return y / norm


# ============================================================================
# 4. Photonic DFA (Direct Feedback Alignment)
# ============================================================================
def init_system(key):
    """Initialize weights and static DFA projection matrices (7-key split)."""
    k1, k2, k3, k4, kb1, kb2, kb3 = jax.random.split(key, 7)
    w1 = jax.random.normal(k1, (28, 32)) * jnp.sqrt(2.0 / 27)
    w2 = jax.random.normal(k2, (289, 64)) * jnp.sqrt(2.0 / 288)
    w3 = jax.random.normal(k3, (577, 128)) * jnp.sqrt(2.0 / 576)
    w_out = jax.random.normal(k4, (2049, 10)) * 0.01
    B1 = jax.random.normal(kb1, (10, 16 * 16 * 32)) * 0.05
    B2 = jax.random.normal(kb2, (10, 8 * 8 * 64)) * 0.05
    B3 = jax.random.normal(kb3, (10, 4 * 4 * 128)) * 0.05
    return (w1, w2, w3, w_out), (B1, B2, B3)


init_all_system = init_system


def make_dfa_insitu_step(bits: int, det_noise: float, lam_scale: float,
                         slope: float = DEFAULT_SLOPE, clip: float = DEFAULT_CLIP,
                         noise_cfg=None):
    """In-situ Photonic DFA step (benchmark formulation, forward-only chip)."""
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in (10.0, 5.0, 2.0, 1.0))

    @jax.jit
    def step_dfa(x_batch, y_onehot, weights, dfa_mats, drifts, key, lr_state: float = 0.25,
                 beta: float = 0.06):
        w1, w2, w3, w_out = weights
        B1, B2, B3 = dfa_mats
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope, noise_cfg)
        y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope, noise_cfg)
        y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope, noise_cfg)

        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        err_out = (y3_bias @ w_out) - z_target

        y3_opt = jnp.clip(y3 - lr_state * (err_out @ B3).reshape(y3.shape), -6.0, 6.0)
        y2_opt = jnp.clip(y2 - lr_state * (err_out @ B2).reshape(y2.shape), -6.0, 6.0)
        y1_opt = jnp.clip(y1 - lr_state * (err_out @ B1).reshape(y1.shape), -6.0, 6.0)

        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=lam_out, beta=beta, clip=clip)
        w3_n = update_conv_weights(y2, y3_opt, w3, lam=lam_w3, beta=beta, clip=clip, slope=slope)
        w2_n = update_conv_weights(y1, y2_opt, w2, lam=lam_w2, beta=beta, clip=clip, slope=slope)
        w1_n = update_conv_weights(x_batch, y1_opt, w1, lam=lam_w1, beta=beta, clip=clip, slope=slope)
        return (w1_n, w2_n, w3_n, w_out_n), jnp.mean(err_out ** 2)

    return step_dfa


@jax.jit
def dfa_train_step_ideal(x_batch, y_onehot, weights, dfa_matrices, lr_state: float = 0.25,
                         beta: float = 0.08):
    """Ideal-arithmetic DFA step (markov_photon.py, slope 0.5, clip 5.0)."""
    w1, w2, w3, w_out = weights
    B1, B2, B3 = dfa_matrices
    B = x_batch.shape[0]
    slope = 0.5
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv(y2, w3, (B, 4, 4, 128), slope)

    y3_flat = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    logits = y3_flat @ w_out

    z_target = z_target_from_onehot(y_onehot)
    error_out = logits - z_target

    y3_opt = jnp.clip(y3 - lr_state * (error_out @ B3).reshape(y3.shape), -8.0, 8.0)
    y2_opt = jnp.clip(y2 - lr_state * (error_out @ B2).reshape(y2.shape), -8.0, 8.0)
    y1_opt = jnp.clip(y1 - lr_state * (error_out @ B1).reshape(y1.shape), -8.0, 8.0)

    y3_opt_flat = jnp.concatenate([y3_opt.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    D_out = y3_opt_flat.shape[-1]
    A_out = y3_opt_flat.T @ y3_opt_flat + 5.0 * jnp.eye(D_out, dtype=jnp.float32)
    w_out_analytical = jnp.linalg.solve(A_out, y3_opt_flat.T @ z_target)
    w_out_new = (1.0 - beta) * w_out + beta * w_out_analytical

    w3_new = update_conv_weights(y2, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=slope)
    w2_new = update_conv_weights(y1, y2_opt, w2, lam=2.0, beta=beta, clip=5.0, slope=slope)
    w1_new = update_conv_weights(x_batch, y1_opt, w1, lam=1.0, beta=beta, clip=5.0, slope=slope)
    loss = jnp.mean(error_out ** 2)
    return (w1_new, w2_new, w3_new, w_out_new), loss


# ============================================================================
# 5. In-situ Sliding Window (1st-order state correction + Ridge weights)
# ============================================================================
def backward_state_step(y_prev, y_curr_opt, w_conv, lr_state: float = 0.25, slope: float = 0.5):
    """Transposed-conv back-propagation of target activations (mark_ph3_w1w2)."""
    out_shape = y_curr_opt.shape
    # Legacy mark_ph3_w1w2.forward_conv has fixed slope=0.5 for this prediction;
    # only the Jacobian multiplier uses the ``slope`` argument.
    y_curr_pred = forward_conv(y_prev, w_conv, out_shape, 0.5)
    diff = (y_curr_pred - y_curr_opt) * jnp.where(y_curr_pred >= 0, 1.0, slope)

    c_in = y_prev.shape[-1]
    c_out = y_curr_opt.shape[-1]
    kernel = w_conv[:-1, :].reshape(3, 3, c_in, c_out)

    grad_y_prev = lax.conv_transpose(
        lhs=diff,
        rhs=kernel,
        strides=(2, 2),
        padding="SAME",
        dimension_numbers=("NHWC", "HWOI", "NHWC"),
    )
    y_prev_opt = y_prev - lr_state * grad_y_prev
    return jnp.clip(y_prev_opt, -8.0, 8.0)


def make_sliding_insitu_steps(bits: int, det_noise: float, lam_scale: float,
                              forward_slope: float = DEFAULT_SLOPE, state_slope: float = DEFAULT_SLOPE,
                              clip: float = DEFAULT_CLIP, noise_cfg=None):
    """Benchmark Sliding Window step (photonic_stress_benchmark formulation).

    Note: the legacy benchmark passes ``slope=0.4`` explicitly to
    ``backward_state_step`` as well, so both the forward chip path and the
    state correction use slope 0.4.
    """
    lam_out, lam_w3, lam_w2, lam_w1 = (l * lam_scale for l in (10.0, 5.0, 2.0, 1.0))

    @jax.jit
    def step_sw(x_batch, y_onehot, weights, drifts, key, stage, lr_state: float = 0.25,
                beta: float = 0.06):
        w1, w2, w3, w_out = weights
        d1, d2, d3 = drifts
        k1, k2, k3 = jax.random.split(key, 3)
        B = x_batch.shape[0]
        z_target = z_target_from_onehot(y_onehot)

        y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, forward_slope, noise_cfg)
        y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, forward_slope, noise_cfg)
        y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, forward_slope, noise_cfg)

        y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
        err_out = (y3_bias @ w_out) - z_target
        y3_opt = jnp.clip(y3 - lr_state * (err_out @ w_out[:-1].T).reshape(y3.shape), -6.0, 6.0)

        w_out_n = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=lam_out, beta=beta, clip=clip)
        w3_n = update_conv_weights(y2, y3_opt, w3, lam=lam_w3, beta=beta, clip=clip, slope=forward_slope)

        def update_lower(_):
            y2_opt = backward_state_step(y2, y3_opt, w3, lr_state=lr_state, slope=state_slope)
            w2_n = update_conv_weights(y1, y2_opt, w2, lam=lam_w2, beta=beta, clip=clip, slope=forward_slope)
            y1_opt = backward_state_step(y1, y2_opt, w2, lr_state=lr_state, slope=state_slope)
            w1_n = update_conv_weights(x_batch, y1_opt, w1, lam=lam_w1, beta=beta, clip=clip, slope=forward_slope)
            return w1_n, w2_n

        w1_n, w2_n = lax.cond(stage == 1, update_lower, lambda _: (w1, w2), operand=None)
        return (w1_n, w2_n, w3_n, w_out_n), jnp.mean(err_out ** 2)

    return step_sw


# --- Ideal-arithmetic Sliding Window blocks (mark_ph3_w1w2.py) -------------
@jax.jit
def sw_step_block1(x_batch, y_onehot, w1, w2, w_aux1, lr_state: float = 0.25, beta: float = 0.08):
    B = x_batch.shape[0]
    slope = 0.5
    z_target = z_target_from_onehot(y_onehot)
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y2_bias = jnp.concatenate([y2.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_aux = (y2_bias @ w_aux1) - z_target
    y2_opt = jnp.clip(y2 - lr_state * (err_aux @ w_aux1[:-1].T).reshape(y2.shape), -8.0, 8.0)
    y1_opt = backward_state_step(y1, y2_opt, w2, lr_state=lr_state, slope=slope)
    w_aux1_new = update_linear_weights(y2_opt.reshape(B, -1), z_target, w_aux1, lam=10.0, beta=beta, clip=5.0)
    w2_new = update_conv_weights(y1_opt, y2_opt, w2, lam=2.0, beta=beta, clip=5.0, slope=slope)
    w1_new = update_conv_weights(x_batch, y1_opt, w1, lam=1.0, beta=beta, clip=5.0, slope=slope)
    return w1_new, w2_new, w_aux1_new, jnp.mean(err_aux ** 2)


@jax.jit
def sw_step_block2(x_batch, y_onehot, w1, w2, w3, w_aux2, lr_state: float = 0.25, beta: float = 0.08):
    B = x_batch.shape[0]
    slope = 0.5
    z_target = z_target_from_onehot(y_onehot)
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv(y2, w3, (B, 4, 4, 128), slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_aux = (y3_bias @ w_aux2) - z_target
    y3_opt = jnp.clip(y3 - lr_state * (err_aux @ w_aux2[:-1].T).reshape(y3.shape), -8.0, 8.0)
    y2_opt = backward_state_step(y2, y3_opt, w3, lr_state=lr_state, slope=slope)
    w_aux2_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_aux2, lam=5.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2_opt, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=slope)
    w2_new = update_conv_weights(y1, y2_opt, w2, lam=2.0, beta=beta, clip=5.0, slope=slope)
    return w2_new, w3_new, w_aux2_new, jnp.mean(err_aux ** 2)


@jax.jit
def sw_step_block3(x_batch, y_onehot, w1, w2, w3, w_out, lr_state: float = 0.25, beta: float = 0.08):
    B = x_batch.shape[0]
    slope = 0.5
    z_target = z_target_from_onehot(y_onehot)
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv(y2, w3, (B, 4, 4, 128), slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    err_out = (y3_bias @ w_out) - z_target
    y3_opt = jnp.clip(y3 - lr_state * (err_out @ w_out[:-1].T).reshape(y3.shape), -8.0, 8.0)
    w_out_new = update_linear_weights(y3_opt.reshape(B, -1), z_target, w_out, lam=5.0, beta=beta, clip=5.0)
    w3_new = update_conv_weights(y2, y3_opt, w3, lam=5.0, beta=beta, clip=5.0, slope=slope)
    return w3_new, w_out_new, jnp.mean(err_out ** 2)
