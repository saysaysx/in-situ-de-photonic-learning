"""Shared model primitives for the 3-layer photonic CNN.

Architecture (identical to the legacy scripts):
    input  (B, 32, 32, 3)
    conv1  kernel 3x3, stride 2, SAME -> (B, 16, 16, 32), weight (28, 32)  [27 inputs + bias]
    conv2                               -> (B,  8,  8, 64), weight (289, 64)
    conv3                               -> (B,  4,  4, 128), weight (577, 128)
    readout linear                      -> (B, 10),         weight (2049, 10)

The activation is an invertible (leaky) ReLU.  ``slope`` is explicit so that
every legacy script can be reproduced exactly (0.4 in ``no_ideal_adam`` /
``photonic_stress_benchmark``, 0.5 in ``mark_ph3_w1w2`` / ``adam_classic``,
0.35 in ``mar6_ph``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

DEFAULT_SLOPE = 0.4
DEFAULT_CLIP = 3.0
IDEAL_POS_TARGET = 2.0
IDEAL_NEG_TARGET = -2.0


# ----------------------------------------------------------------------------
# Activations (invertible leaky ReLU)
# ----------------------------------------------------------------------------
def leaky_relu(z, slope: float = DEFAULT_SLOPE):
    return jnp.where(z >= 0, z, slope * z)


def inv_leaky_relu(y, slope: float = DEFAULT_SLOPE):
    y_clipped = jnp.clip(y, -6.0, 6.0)
    return jnp.where(y_clipped >= 0, y_clipped, y_clipped / slope)


def z_target_from_onehot(y_onehot, pos: float = IDEAL_POS_TARGET, neg: float = IDEAL_NEG_TARGET):
    return jnp.where(y_onehot > 0.5, pos, neg)


# ----------------------------------------------------------------------------
# im2col / forward pass
# ----------------------------------------------------------------------------
def im2col(x, kernel_size=(3, 3), stride=(2, 2)):
    patches = lax.conv_general_dilated_patches(
        lhs=x,
        filter_shape=kernel_size,
        window_strides=stride,
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    B, H_out, W_out, D = patches.shape
    patches_flat = patches.reshape(-1, D)
    N_patches, _ = patches_flat.shape
    ones = jnp.ones((N_patches, 1), dtype=jnp.float32)
    return jnp.concatenate([patches_flat, ones], axis=1)


def forward_conv(x_in, w, out_shape, slope: float = DEFAULT_SLOPE):
    X_col = im2col(x_in)
    Z = X_col @ w
    return leaky_relu(Z, slope).reshape(out_shape)


def forward_net_ideal(x_batch, weights, slope: float = DEFAULT_SLOPE):
    """Ideal digital forward pass returning logits (B, 10)."""
    w1, w2, w3, w_out = weights
    B = x_batch.shape[0]
    y1 = forward_conv(x_batch, w1, (B, 16, 16, 32), slope)
    y2 = forward_conv(y1, w2, (B, 8, 8, 64), slope)
    y3 = forward_conv(y2, w3, (B, 4, 4, 128), slope)
    y3_bias = jnp.concatenate([y3.reshape(B, -1), jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    return y3_bias @ w_out


@jax.jit
def predict_ideal(x_batch, weights, slope: float = DEFAULT_SLOPE):
    return jnp.argmax(forward_net_ideal(x_batch, weights, slope), axis=-1)


# ----------------------------------------------------------------------------
# Initialization (matches no_ideal_adam / mark_ph3_w1w2 / photonic benchmark)
# ----------------------------------------------------------------------------
def init_weights(key):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = jax.random.normal(k1, (28, 32)) * jnp.sqrt(2.0 / 27)
    w2 = jax.random.normal(k2, (289, 64)) * jnp.sqrt(2.0 / 288)
    w3 = jax.random.normal(k3, (577, 128)) * jnp.sqrt(2.0 / 576)
    w_out = jax.random.normal(k4, (2049, 10)) * 0.01
    return (w1, w2, w3, w_out)


def init_opt_state(weights):
    m = tuple(jnp.zeros_like(w) for w in weights)
    v = tuple(jnp.zeros_like(w) for w in weights)
    return (m, v)


# ----------------------------------------------------------------------------
# Analytical Ridge weight update (pseudo-inverse) shared by solvers/baselines
# ----------------------------------------------------------------------------
def update_conv_weights(x_in, y_target, w_old, lam, beta, clip: float = DEFAULT_CLIP,
                        slope: float = DEFAULT_SLOPE):
    X_col = im2col(x_in)
    Y_mat = y_target.reshape(-1, y_target.shape[-1])
    _, D = X_col.shape
    Z_target = inv_leaky_relu(Y_mat, slope)
    A = X_col.T @ X_col + lam * jnp.eye(D, dtype=jnp.float32)
    B = X_col.T @ Z_target
    w_analytical = jnp.linalg.solve(A, B)
    w_new = (1.0 - beta) * w_old + beta * w_analytical
    return jnp.clip(w_new, -clip, clip)


def update_linear_weights(x_flat, z_target, w_old, lam, beta, clip: float = DEFAULT_CLIP):
    B, _ = x_flat.shape
    x_bias = jnp.concatenate([x_flat, jnp.ones((B, 1), dtype=jnp.float32)], axis=1)
    _, D = x_bias.shape
    A = x_bias.T @ x_bias + lam * jnp.eye(D, dtype=jnp.float32)
    B_mat = x_bias.T @ z_target
    w_analytical = jnp.linalg.solve(A, B_mat)
    w_new = (1.0 - beta) * w_old + beta * w_analytical
    return jnp.clip(w_new, -clip, clip)
