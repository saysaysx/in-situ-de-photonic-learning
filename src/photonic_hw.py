"""Simulator of the physical photonic chip layer.

Models:
  * DAC/phase-shifter weight quantization to ``bits`` bits on [-max_val, max_val],
  * static fabrication spread (multiplicative drift per weight),
  * photodetector thermal/shot noise (Gaussian on pre-activation),
  * optional temporal (thermal) drift update between epochs,
  * optional dynamic drift jump mid-training (handled by the caller swapping
    the ``drifts`` tuple).
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .model import DEFAULT_SLOPE, forward_conv, im2col, leaky_relu, predict_ideal


# ----------------------------------------------------------------------------
# Weight quantization
# ----------------------------------------------------------------------------
def quantize_weights(w, bits: int = 6, max_val: float = 3.0):
    levels = (2 ** bits) - 1
    w_clipped = jnp.clip(w, -max_val, max_val)
    step = (2.0 * max_val) / levels
    return jnp.round((w_clipped + max_val) / step) * step - max_val


# ----------------------------------------------------------------------------
# Photonic forward passes
# ----------------------------------------------------------------------------
def forward_conv_photonic(x_in, w, out_shape, static_drift, noise_key, bits: int = 6,
                          det_noise: float = 0.08, slope: float = DEFAULT_SLOPE):
    """Layer forward with quantization + static spread + detector noise.

    Identical to ``no_ideal_adam.forward_conv_photonic``.
    """
    w_hw = quantize_weights(w, bits=bits) * static_drift
    X_col = im2col(x_in)
    Z = X_col @ w_hw
    noise = jax.random.normal(noise_key, Z.shape) * det_noise
    return leaky_relu(Z + noise, slope).reshape(out_shape)


def forward_photonic_custom(x_in, w, out_shape, drift, key, bits: int = 6,
                            det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    """Benchmark simulator with an ideal bypass for (bits>=32, noise==0)."""
    if bits >= 32 and det_noise == 0.0:
        return forward_conv(x_in, w * drift, out_shape, slope)
    w_hw = quantize_weights(w, bits=bits, max_val=3.0) * drift
    X_col = im2col(x_in)
    Z = X_col @ w_hw
    noise = jax.random.normal(key, Z.shape) * det_noise if det_noise > 0.0 else 0.0
    return leaky_relu(Z + noise, slope).reshape(out_shape)


def forward_conv_photonic_ste(x_in, w, out_shape, drift, noise_key, bits: int = 6,
                              det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    """QAT-style forward: straight-through gradient through weight quantization."""
    w_q = quantize_weights(w, bits=bits)
    w_ste = w + lax.stop_gradient(w_q - w)
    w_hw = w_ste * drift
    X_col = im2col(x_in)
    Z = X_col @ w_hw
    noise = jax.random.normal(noise_key, Z.shape) * det_noise
    return leaky_relu(Z + noise, slope).reshape(out_shape)


# ----------------------------------------------------------------------------
# Full-network photonic forward / prediction
# ----------------------------------------------------------------------------
def photonic_forward_net(x_batch, weights, drifts, key, bits: int = 6,
                         det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    w1, w2, w3, w_out = weights
    d1, d2, d3 = drifts
    k1, k2, k3 = jax.random.split(key, 3)
    B = x_batch.shape[0]
    y1 = forward_photonic_custom(x_batch, w1, (B, 16, 16, 32), d1, k1, bits, det_noise, slope)
    y2 = forward_photonic_custom(y1, w2, (B, 8, 8, 64), d2, k2, bits, det_noise, slope)
    y3 = forward_photonic_custom(y2, w3, (B, 4, 4, 128), d3, k3, bits, det_noise, slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    return y3_bias @ w_out


@jax.jit(static_argnames=("bits", "det_noise", "slope"))
def predict_photonic(x_batch, weights, drifts, key, bits: int = 6,
                     det_noise: float = 0.10, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(photonic_forward_net(x_batch, weights, drifts, key, bits, det_noise, slope), axis=-1)


# ----------------------------------------------------------------------------
# Hardware non-idealities
# ----------------------------------------------------------------------------
def make_drifts(key, weights, drift_std: float):
    """Static multiplicative fabrication spread for the 3 conv layers."""
    if drift_std == 0.0:
        return tuple(jnp.ones_like(w) for w in weights[:3])
    ks = jax.random.split(key, 3)
    return tuple(1.0 + jax.random.normal(k, w.shape) * drift_std for k, w in zip(ks, weights[:3]))


def init_hardware_and_weights(key, drift_std: float = 0.12):
    """Exact replica of ``no_ideal_adam.init_hardware_and_weights``."""
    k1, k2, k3, k4, kd1, kd2, kd3 = jax.random.split(key, 7)
    w1 = jax.random.normal(k1, (28, 32)) * jnp.sqrt(2.0 / 27)
    w2 = jax.random.normal(k2, (289, 64)) * jnp.sqrt(2.0 / 288)
    w3 = jax.random.normal(k3, (577, 128)) * jnp.sqrt(2.0 / 576)
    w_out = jax.random.normal(k4, (2049, 10)) * 0.01
    d1 = 1.0 + jax.random.normal(kd1, w1.shape) * drift_std
    d2 = 1.0 + jax.random.normal(kd2, w2.shape) * drift_std
    d3 = 1.0 + jax.random.normal(kd3, w3.shape) * drift_std
    return (w1, w2, w3, w_out), (d1, d2, d3)


def thermal_drift_step(drifts, key, sigma: float = 0.01):
    """Slow multiplicative random walk of the static spread (one epoch)."""
    if sigma == 0.0:
        return drifts
    ks = jax.random.split(key, len(drifts))
    return tuple(d * (1.0 + jax.random.normal(k, d.shape) * sigma) for k, d in zip(ks, drifts))


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate_ideal(x_test, y_test_lbl, weights, slope: float = DEFAULT_SLOPE, n_chunks: int = 20):
    preds = []
    for xb in np.array_split(x_test, n_chunks):
        preds.append(np.array(predict_ideal(jnp.array(xb), weights, slope)))
    return float(np.mean(np.concatenate(preds) == y_test_lbl) * 100.0)


def evaluate_photonic(x_test, y_test_lbl, weights, drifts, key, bits: int = 6,
                      det_noise: float = 0.10, slope: float = DEFAULT_SLOPE, n_chunks: int = 20):
    preds = []
    for idx, xb in enumerate(np.array_split(x_test, n_chunks)):
        chunk_key = jax.random.fold_in(key, idx)
        preds.append(np.array(predict_photonic(jnp.array(xb), weights, drifts, chunk_key, bits, det_noise, slope)))
    return float(np.mean(np.concatenate(preds) == y_test_lbl) * 100.0)
