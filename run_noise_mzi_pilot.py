#!/usr/bin/env python3
"""Realistic thermal+shot detector noise and direct MZI phase training on a
compact photonic MLP (MNIST 8x8 -> 64 -> 32 -> 16 -> 10).

Compared methods (same architecture, same output digital readout):
  w_adam_ideal   dense hidden weights, ideal digital forward/backward
  w_qat          dense hidden weights, QAT/STE through weight quantisation +
                 static fabrication drift + thermal/shot detector noise
  mzi_posthoc    w_qat weights mapped post-hoc to an MZI mesh via SVD ->
                 phase quantisation + thermal phase offsets (deployment)
  mzi_qat        direct training of MZI phase angles (QAT/STE) under phase
                 quantisation + thermal phase offsets + thermal/shot detector noise

Supports the reduced-budget CPU pilot protocol and a larger GPU protocol
(--seeds 42,123,777 --epochs 15 --train-size 0 --test-size 0 --max-batches 0).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import time
from pathlib import Path

import numpy as np
import jax

# Compatibility with JAX 0.6.x on the external GPU worker: allow the
# ``@jax.jit(static_argnames=...)`` decorator form used by the stable ``src/``.
if not getattr(jax.jit, "_de_compat", False):
    _jax_jit_orig = jax.jit

    def _de_compat_jit(fun=None, *jit_args, **jit_kwargs):
        if fun is None:
            return functools.partial(_jax_jit_orig, *jit_args, **jit_kwargs)
        return _jax_jit_orig(fun, *jit_args, **jit_kwargs)

    _de_compat_jit._de_compat = True
    jax.jit = _de_compat_jit

import jax.numpy as jnp
from jax import lax

from src.data import load_mnist
from src.model import DEFAULT_SLOPE, leaky_relu, z_target_from_onehot
from src.photonic_hw import detector_noise, quantize_weights
from src.photonic_noise import REALISTIC_REGIMES, effective_noise_std, realistic_regime_dicts
from src.mzi import (
    build_orthogonal,
    factorized_layer_from_matrix_np,
    mzi_layer_matrix,
    phase_matrix_error,
    phase_orthogonality_error,
)
from src.logging_utils import ProgressLogger

DTYPE = jnp.float32


# ----------------------------------------------------------------------------
# Data: MNIST downsampled to 8x8
# ----------------------------------------------------------------------------
def load_mnist_8x8():
    (x_tr, y_tr_oh, y_tr), (x_te, y_te_oh, y_te) = load_mnist()
    # x are (N,32,32,3) in [-1,1] after zero-padding; take channel 0 and 4x4 avg pool.
    def prep(x):
        g = x[..., 0]
        return g.reshape(-1, 8, 4, 8, 4).mean(axis=(2, 4)).reshape(-1, 64).astype(np.float32)
    return x_tr, y_tr_oh.astype(np.float32), y_tr, x_te, y_te_oh.astype(np.float32), y_te, prep(x_tr), prep(x_te)


# ----------------------------------------------------------------------------
# Regimes for the MLP pilot (include phase-domain imperfections)
# ----------------------------------------------------------------------------
MLP_REGIMES = [
    {"regime": "ideal", "regime_id": 0, "bits": 32, "drift": 0.0, "det_noise": 0.0,
     "lam_scale": 1.0, "thermal_std": 0.0, "shot_coeff": 0.0, "ref_power": 0.0,
     "p_scale": 1.0, "exact_poisson": 0, "phase_bits": 32, "phase_noise_std": 0.0},
    {"regime": "light", "regime_id": 1, "bits": 8, "drift": 0.05, "det_noise": 0.04,
     "lam_scale": 3.0, "thermal_std": 0.02, "shot_coeff": 0.03, "ref_power": 0.5,
     "p_scale": 1.0, "exact_poisson": 0, "phase_bits": 8, "phase_noise_std": 0.01},
    {"regime": "typical", "regime_id": 2, "bits": 6, "drift": 0.12, "det_noise": 0.10,
     "lam_scale": 8.0, "thermal_std": 0.05, "shot_coeff": 0.08, "ref_power": 0.5,
     "p_scale": 1.0, "exact_poisson": 0, "phase_bits": 6, "phase_noise_std": 0.02},
    {"regime": "harsh", "regime_id": 3, "bits": 5, "drift": 0.18, "det_noise": 0.15,
     "lam_scale": 15.0, "thermal_std": 0.05, "shot_coeff": 0.11, "ref_power": 1.0,
     "p_scale": 1.0, "exact_poisson": 0, "phase_bits": 5, "phase_noise_std": 0.05},
]


def _make_noise_cfg(r):
    return (float(r["thermal_std"]), float(r["shot_coeff"]), float(r["ref_power"]),
            float(r["p_scale"]), int(r["exact_poisson"]))


# ----------------------------------------------------------------------------
# Model initialisation
# ----------------------------------------------------------------------------
DIMS = (64, 32, 16, 10)


def init_dense_params(seed):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    w1 = jax.random.normal(k1, (DIMS[0], DIMS[1]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[0])
    w2 = jax.random.normal(k2, (DIMS[1], DIMS[2]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[1])
    w3 = jax.random.normal(k3, (DIMS[2], DIMS[3]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[2])
    b1 = jnp.zeros((DIMS[1],), dtype=DTYPE)
    b2 = jnp.zeros((DIMS[2],), dtype=DTYPE)
    b3 = jnp.zeros((DIMS[3],), dtype=DTYPE)
    return ((w1, w2), (b1, b2), w3, b3)


def init_phase_params(seed):
    """Initialise both hidden layers from SVD factorisation of Xavier weights."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    rng_w1 = jax.random.normal(k1, (DIMS[0], DIMS[1]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[0])
    rng_w2 = jax.random.normal(k2, (DIMS[1], DIMS[2]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[1])
    w3 = jax.random.normal(k3, (DIMS[2], DIMS[3]), dtype=DTYPE) * jnp.sqrt(2.0 / DIMS[2])
    l1 = factorized_layer_from_matrix_np(np.asarray(rng_w1), dtype=np.float32)
    l2 = factorized_layer_from_matrix_np(np.asarray(rng_w2), dtype=np.float32)
    p1 = tuple(jnp.asarray(x) for x in l1)
    p2 = tuple(jnp.asarray(x) for x in l2)
    b1 = jnp.zeros((DIMS[1],), dtype=DTYPE)
    b2 = jnp.zeros((DIMS[2],), dtype=DTYPE)
    b3 = jnp.zeros((DIMS[3],), dtype=DTYPE)
    return ((p1, p2), (b1, b2), w3, b3)


def phase_offsets_for(seed, phase_noise_std):
    """Static thermal phase offsets per MZI in both hidden layers."""
    if phase_noise_std == 0.0:
        out = []
        for d, c in ((DIMS[0], DIMS[1]), (DIMS[1], DIMS[2])):
            out.append((jnp.zeros((d * (d - 1) // 2,), dtype=DTYPE),
                        jnp.zeros((c * (c - 1) // 2,), dtype=DTYPE)))
        return tuple(out)
    rng = np.random.default_rng(int(seed) + 12345)
    out = []
    for d, c in ((DIMS[0], DIMS[1]), (DIMS[1], DIMS[2])):
        n_u = d * (d - 1) // 2
        n_v = c * (c - 1) // 2
        out.append((jnp.asarray(rng.normal(0.0, phase_noise_std, n_u).astype(np.float32)),
                    jnp.asarray(rng.normal(0.0, phase_noise_std, n_v).astype(np.float32))))
    return tuple(out)


def drift_for(seed, drift_std):
    if drift_std == 0.0:
        return (jnp.ones((DIMS[0], DIMS[1]), dtype=DTYPE),
                jnp.ones((DIMS[1], DIMS[2]), dtype=DTYPE))
    rng = np.random.default_rng(int(seed) + 777)
    return tuple(jnp.asarray((1.0 + rng.normal(0.0, drift_std, size=sh)).astype(np.float32))
                 for sh in ((DIMS[0], DIMS[1]), (DIMS[1], DIMS[2])))


# ----------------------------------------------------------------------------
# Physical forward / losses
# ----------------------------------------------------------------------------
def dense_forward_ste(params, x, regime, drifts, key, ste=True):
    """Dense-weight MLP with QAT STE weight quantisation + drift + detector noise."""
    (w1, w2), (b1, b2), w3, b3 = params
    bits = int(regime["bits"])
    noise_cfg = _make_noise_cfg(regime)
    k1, k2 = jax.random.split(key)

    def wq(w, d):
        if bits >= 32:
            return w * d
        q = quantize_weights(w, bits=bits, max_val=3.0)
        ws = w + lax.stop_gradient(q - w) if ste else q
        return ws * d

    z1 = x @ wq(w1, drifts[0]) + b1
    n1 = lax.stop_gradient(detector_noise(k1, z1, noise_cfg)) if ste else detector_noise(k1, z1, noise_cfg)
    h1 = leaky_relu(z1 + n1, DEFAULT_SLOPE)
    z2 = h1 @ wq(w2, drifts[1]) + b2
    n2 = lax.stop_gradient(detector_noise(k2, z2, noise_cfg)) if ste else detector_noise(k2, z2, noise_cfg)
    h2 = leaky_relu(z2 + n2, DEFAULT_SLOPE)
    return h2 @ w3 + b3


def dense_forward_ideal(params, x):
    (w1, w2), (b1, b2), w3, b3 = params
    h1 = leaky_relu(x @ w1 + b1, DEFAULT_SLOPE)
    h2 = leaky_relu(h1 @ w2 + b2, DEFAULT_SLOPE)
    return h2 @ w3 + b3


def phase_forward_ste(params, x, regime, offsets, key, phase_bits=None, phase_noise_std=None,
                      ste=True, extra_phase_noise_key=None):
    """MZI phase-parameterised hidden layers with phase errors + detector noise.

    If ``phase_noise_std`` is provided and ``extra_phase_noise_key`` is not
    None, additional fresh thermal phase jitter is sampled (used in sensitivity
    sweeps); otherwise the static ``offsets`` are used.
    """
    (p1, p2), (b1, b2), w3, b3 = params
    bits = int(regime["phase_bits"] if phase_bits is None else phase_bits)
    noise_cfg = _make_noise_cfg(regime)
    k1, k2, kj1, kj2 = jax.random.split(key, 4)
    ou1, ov1 = offsets[0]
    ou2, ov2 = offsets[1]
    jitter = 0.0 if phase_noise_std is None else float(phase_noise_std)
    if extra_phase_noise_key is not None and jitter > 0.0:
        # sample additional phase jitter via the jitter key
        jk1, jk2 = jax.random.split(extra_phase_noise_key)
        j1 = (jax.random.normal(jk1, ou1.shape) * jitter, jax.random.normal(jk1, ov1.shape) * jitter)
        j2 = (jax.random.normal(jk2, ou2.shape) * jitter, jax.random.normal(jk2, ov2.shape) * jitter)
        ou1, ov1 = ou1 + j1[0], ov1 + j1[1]
        ou2, ov2 = ou2 + j2[0], ov2 + j2[1]
    W1 = mzi_layer_matrix(p1, DIMS[0], DIMS[1], phase_bits=bits,
                          phase_offsets_u=ou1, phase_offsets_v=ov1, ste=ste)
    z1 = x @ W1 + b1
    n1 = lax.stop_gradient(detector_noise(k1, z1, noise_cfg)) if ste else detector_noise(k1, z1, noise_cfg)
    h1 = leaky_relu(z1 + n1, DEFAULT_SLOPE)
    W2 = mzi_layer_matrix(p2, DIMS[1], DIMS[2], phase_bits=bits,
                          phase_offsets_u=ou2, phase_offsets_v=ov2, ste=ste)
    z2 = h1 @ W2 + b2
    n2 = lax.stop_gradient(detector_noise(k2, z2, noise_cfg)) if ste else detector_noise(k2, z2, noise_cfg)
    h2 = leaky_relu(z2 + n2, DEFAULT_SLOPE)
    return h2 @ w3 + b3


def phase_forward_ideal(params, x):
    (p1, p2), (b1, b2), w3, b3 = params
    W1 = mzi_layer_matrix(p1, DIMS[0], DIMS[1], phase_bits=32, ste=False)
    W2 = mzi_layer_matrix(p2, DIMS[1], DIMS[2], phase_bits=32, ste=False)
    h1 = leaky_relu(x @ W1 + b1, DEFAULT_SLOPE)
    h2 = leaky_relu(h1 @ W2 + b2, DEFAULT_SLOPE)
    return h2 @ w3 + b3


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def _adam_update(params, grads, m, v, step, lr):
    def upd(p, g, mi, vi):
        return p, (0.9 * mi + 0.1 * g), (0.999 * vi + 0.001 * g * g)
    # flatten leaves
    leaves, treedef = jax.tree_util.tree_flatten(params)
    gleaves = jax.tree_util.tree_leaves(grads)
    mleaves = jax.tree_util.tree_leaves(m)
    vleaves = jax.tree_util.tree_leaves(v)
    new_p, new_m, new_v = [], [], []
    for p, g, mi, vi in zip(leaves, gleaves, mleaves, vleaves):
        mn = 0.9 * mi + 0.1 * g
        vn = 0.999 * vi + 0.001 * g * g
        mh = mn / (1.0 - 0.9 ** step)
        vh = vn / (1.0 - 0.999 ** step)
        new_p.append(p - lr * mh / (jnp.sqrt(vh) + 1e-8))
        new_m.append(mn)
        new_v.append(vn)
    return (jax.tree_util.tree_unflatten(treedef, new_p),
            jax.tree_util.tree_unflatten(treedef, new_m),
            jax.tree_util.tree_unflatten(treedef, new_v))


def train_model(method, regime, seed, x_tr, y_tr_oh, x_te, y_te, epochs=4, batch_size=128,
                max_batches=None, lr=2e-3, verbose=False):
    rng = np.random.default_rng(seed)
    use_phase = method in ("mzi_qat", "mzi_posthoc", "mzi_ideal")
    if use_phase:
        params = init_phase_params(seed)
    else:
        params = init_dense_params(seed)
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    offsets = phase_offsets_for(seed, float(regime["phase_noise_std"])) if use_phase else None
    drifts = drift_for(seed, float(regime["drift"])) if not use_phase else None
    nb = len(x_tr) // batch_size
    if max_batches:
        nb = min(nb, int(max_batches))
    zt = z_target_from_onehot(y_tr_oh)

    if use_phase:
        def loss_fn(p, xb, zb, key):
            logits = phase_forward_ste(p, xb, regime, offsets, key, ste=True)
            return jnp.mean((logits - zb) ** 2)
        @jax.jit
        def step_fn(p, m, v, xb, zb, key, step):
            loss, grads = jax.value_and_grad(loss_fn)(p, xb, zb, key)
            return (*_adam_update(p, grads, m, v, step, lr), loss)
    elif method in ("w_adam_ideal", "w_ideal"):
        def loss_fn(p, xb, zb, key):
            logits = dense_forward_ideal(p, xb)
            return jnp.mean((logits - zb) ** 2)
        @jax.jit
        def step_fn(p, m, v, xb, zb, key, step):
            loss, grads = jax.value_and_grad(loss_fn)(p, xb, zb, key)
            return (*_adam_update(p, grads, m, v, step, lr), loss)
    else:
        def loss_fn(p, xb, zb, key):
            logits = dense_forward_ste(p, xb, regime, drifts, key, ste=True)
            return jnp.mean((logits - zb) ** 2)
        @jax.jit
        def step_fn(p, m, v, xb, zb, key, step):
            loss, grads = jax.value_and_grad(loss_fn)(p, xb, zb, key)
            return (*_adam_update(p, grads, m, v, step, lr), loss)

    step = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_tr))
        ep_loss = 0.0
        for bi in range(nb):
            idx = perm[bi * batch_size:(bi + 1) * batch_size]
            xb = jnp.asarray(x_tr[idx])
            zb = jnp.asarray(zt[idx])
            key = jax.random.PRNGKey(seed * 100000 + epoch * 1000 + bi)
            step += 1
            params, m, v, loss = step_fn(params, m, v, xb, zb, key, step)
            ep_loss += float(loss)
        # evaluate on chip
        acc_ph, acc_id = evaluate_model(method, params, regime, offsets, drifts,
                                        x_te, y_te, eval_key=jax.random.PRNGKey(999),
                                        phase_bits=None, phase_noise_std=None)
        rec = {"epoch": epoch, "train_loss": ep_loss / nb, "epoch_time_sec": time.time() - t0,
               "test_acc_chip": acc_ph, "test_acc_ideal": acc_id}
        records.append(rec)
        if verbose:
            print(f"  [{method} {regime['regime']} seed={seed} ep{epoch}] loss={rec['train_loss']:.4f} "
                  f"chip={acc_ph:.2f}% ideal={acc_id:.2f}% t={rec['epoch_time_sec']:.2f}s", flush=True)
    return params, records, offsets, drifts


def evaluate_model(method, params, regime, offsets, drifts, x_te, y_te, eval_key,
                   phase_bits=None, phase_noise_std=None, fresh_offsets_seed=None, ste=False):
    def predict(batch, key):
        if method in ("w_adam_ideal", "w_ideal"):
            if int(regime["bits"]) >= 32 and _make_noise_cfg(regime) == (0.0, 0.0, 0.0, 1.0, 0):
                return dense_forward_ideal(params, batch)
            return dense_forward_ste(params, batch, regime, drifts, key, ste=False)
        if method == "w_qat":
            if int(regime["bits"]) >= 32 and _make_noise_cfg(regime) == (0.0, 0.0, 0.0, 1.0, 0):
                return dense_forward_ideal(params, batch)
            return dense_forward_ste(params, batch, regime, drifts, key, ste=False)
        if method == "mzi_qat" or method == "mzi_ideal":
            if phase_bits is None and int(regime["phase_bits"]) >= 32 and float(regime["phase_noise_std"]) == 0.0 \
                    and _make_noise_cfg(regime) == (0.0, 0.0, 0.0, 1.0, 0):
                return phase_forward_ideal(params, batch)
            offs = offsets
            if fresh_offsets_seed is not None:
                offs = phase_offsets_for(fresh_offsets_seed, float(phase_noise_std if phase_noise_std is not None else regime["phase_noise_std"]))
            return phase_forward_ste(params, batch, regime, offs, key,
                                     phase_bits=phase_bits, phase_noise_std=None, ste=False)
        if method == "mzi_posthoc":
            return phase_forward_ste(params, batch, regime, offsets, key,
                                     phase_bits=phase_bits, phase_noise_std=None, ste=False)
        raise ValueError(method)

    predict_jit = jax.jit(predict)
    if method in ("mzi_qat", "mzi_ideal", "mzi_posthoc"):
        ideal_jit = jax.jit(lambda b: phase_forward_ideal(params, b))
    else:
        ideal_jit = jax.jit(lambda b: dense_forward_ideal(params, b))
    logits = []
    for ci, idx in enumerate(np.array_split(np.arange(len(x_te)), 8)):
        key = jax.random.fold_in(eval_key, ci)
        logits.append(np.asarray(predict_jit(jnp.asarray(x_te[idx]), key)))
    logits = np.concatenate(logits, axis=0)
    acc_chip = float(np.mean(np.argmax(logits, axis=-1) == y_te) * 100.0)
    id_logits = []
    for idx in np.array_split(np.arange(len(x_te)), 8):
        id_logits.append(np.asarray(ideal_jit(jnp.asarray(x_te[idx]))))
    acc_id = float(np.mean(np.argmax(np.concatenate(id_logits), axis=-1) == y_te) * 100.0)
    return acc_chip, acc_id


def posthoc_mzi_from_dense(dense_params, regime, seed):
    """Map trained dense hidden weights to MZI phase params via SVD."""
    (w1, w2), (b1, b2), w3, b3 = dense_params
    l1 = factorized_layer_from_matrix_np(np.asarray(w1), dtype=np.float32)
    l2 = factorized_layer_from_matrix_np(np.asarray(w2), dtype=np.float32)
    p1 = tuple(jnp.asarray(x) for x in l1)
    p2 = tuple(jnp.asarray(x) for x in l2)
    params = ((p1, p2), (jnp.asarray(b1), jnp.asarray(b2)), jnp.asarray(w3), jnp.asarray(b3))
    offsets = phase_offsets_for(seed, float(regime["phase_noise_std"]))
    return params, offsets


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
SUMMARY_FIELDS = [
    "run_mode", "dataset", "method", "regime", "bits", "drift_pct", "thermal_std",
    "shot_coeff", "phase_bits", "phase_noise_std", "seed", "epochs",
    "test_acc_chip_mean", "test_acc_chip_std", "test_acc_ideal_mean", "test_acc_ideal_std",
    "epoch_time_sec_mean", "final_train_loss_mean", "n_phase_params", "n_weight_params",
]
RAW_FIELDS = [
    "method", "regime", "seed", "epochs", "test_acc_chip", "test_acc_ideal",
    "mean_epoch_time_sec", "final_train_loss", "bits", "drift_pct", "thermal_std",
    "shot_coeff", "phase_bits", "phase_noise_std", "n_phase_params", "n_weight_params",
]
CURVE_FIELDS = ["method", "regime", "seed", "epoch", "train_loss", "test_acc_chip",
                "test_acc_ideal", "epoch_time_sec"]


def _n_params():
    phase = (DIMS[0] * (DIMS[0] - 1) // 2 + DIMS[1] * (DIMS[1] - 1) // 2 + DIMS[1]
             + DIMS[1] * (DIMS[1] - 1) // 2 + DIMS[2] * (DIMS[2] - 1) // 2 + DIMS[2])
    weight = DIMS[0] * DIMS[1] + DIMS[1] * DIMS[2] + DIMS[1] + DIMS[2] + DIMS[2] * DIMS[3] + DIMS[3]
    return phase, weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,123")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-batches", type=int, default=40, help="batches per epoch (<=0 all)")
    ap.add_argument("--train-size", type=int, default=6000,
                    help="<=0 uses the full 60000 MNIST training set")
    ap.add_argument("--test-size", type=int, default=2000,
                    help="<=0 uses the full 10000 MNIST test set")
    ap.add_argument("--regimes", type=str, default="ideal,typical,harsh")
    ap.add_argument("--methods", type=str,
                    default="w_adam_ideal,w_qat,mzi_posthoc,mzi_qat")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--run-mode", type=str, default="gpu_full")
    ap.add_argument("--output-dir", type=str, default="results/noise_mzi_benchmark")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    regime_names = [r.strip() for r in args.regimes.split(",")]
    regimes = [r for r in MLP_REGIMES if r["regime"] in regime_names]

    (x_tr_full, y_tr_oh_full, y_tr_full, x_te_full, y_te_oh_full, y_te_full,
     x_tr_flat, x_te_flat) = load_mnist_8x8()
    x_tr = x_tr_flat if args.train_size <= 0 else x_tr_flat[:args.train_size]
    y_tr_oh = y_tr_oh_full if args.train_size <= 0 else y_tr_oh_full[:args.train_size]
    x_te = x_te_flat if args.test_size <= 0 else x_te_flat[:args.test_size]
    y_te = y_te_full if args.test_size <= 0 else y_te_full[:args.test_size]
    print(f"8x8 MNIST: train={x_tr.shape} test={x_te.shape}", flush=True)

    raw_rows, curve_rows = [], []
    trained = {}  # (regime, seed) -> cache
    t_all = time.time()
    for regime in regimes:
        for seed in seeds:
            drifts = drift_for(seed, float(regime["drift"]))
            offsets = phase_offsets_for(seed, float(regime["phase_noise_std"]))
            for method in methods:
                print(f"\n[{method} | {regime['regime']} | seed={seed}]", flush=True)
                t0 = time.time()
                if method == "mzi_posthoc":
                    # train a dense QAT model (cache) and map post-hoc
                    ck = (regime["regime"], seed)
                    if ck not in trained:
                        p_dense, recs_dense, _, _ = train_model(
                            "w_qat", regime, seed, x_tr, y_tr_oh, x_te, y_te,
                            epochs=args.epochs, batch_size=args.batch_size,
                            max_batches=None if args.max_batches <= 0 else args.max_batches,
                            lr=args.lr, verbose=True)
                        trained[ck] = (p_dense, recs_dense)
                    p_dense, recs_dense = trained[ck]
                    params, offs = posthoc_mzi_from_dense(p_dense, regime, seed)
                    recs = [{"epoch": r["epoch"], "train_loss": r["train_loss"],
                             "epoch_time_sec": 0.0,
                             "test_acc_chip": r["test_acc_chip"],
                             "test_acc_ideal": r["test_acc_ideal"]} for r in recs_dense]
                    # evaluate posthoc MZI on chip (phase quant + offsets + detector)
                    acc_ph, acc_id = evaluate_model(
                        "mzi_posthoc", params, regime, offs, drifts, x_te, y_te,
                        eval_key=jax.random.PRNGKey(999), phase_bits=int(regime["phase_bits"]))
                    recs[-1]["test_acc_chip"] = acc_ph
                    recs[-1]["test_acc_ideal"] = acc_id
                    meta_method = "w_qat"
                else:
                    params, recs, offs, _ = train_model(
                        method, regime, seed, x_tr, y_tr_oh, x_te, y_te,
                        epochs=args.epochs, batch_size=args.batch_size,
                        max_batches=None if args.max_batches <= 0 else args.max_batches,
                        lr=args.lr, verbose=True)
                    meta_method = method
                if method in ("w_adam_ideal", "w_qat", "mzi_qat", "mzi_ideal"):
                    trained[(regime["regime"], seed, method)] = (params, offs)
                    if method == "w_qat":
                        trained[(regime["regime"], seed)] = (params, recs)
                final = recs[-1]
                n_phase, n_weight = _n_params()
                raw_rows.append({
                    "method": method, "regime": regime["regime"], "seed": seed,
                    "epochs": args.epochs, "test_acc_chip": final["test_acc_chip"],
                    "test_acc_ideal": final["test_acc_ideal"],
                    "mean_epoch_time_sec": float(np.mean([r["epoch_time_sec"] for r in recs])),
                    "final_train_loss": final["train_loss"],
                    "bits": regime["bits"], "drift_pct": int(round(regime["drift"] * 100)),
                    "thermal_std": regime["thermal_std"], "shot_coeff": regime["shot_coeff"],
                    "phase_bits": regime["phase_bits"], "phase_noise_std": regime["phase_noise_std"],
                    "n_phase_params": n_phase if method.startswith("mzi") else 0,
                    "n_weight_params": n_weight if not method.startswith("mzi") else 0,
                })
                for r in recs:
                    curve_rows.append({"method": method, "regime": regime["regime"],
                                       "seed": seed, "epoch": r["epoch"],
                                       "train_loss": r["train_loss"],
                                       "test_acc_chip": r["test_acc_chip"],
                                       "test_acc_ideal": r["test_acc_ideal"],
                                       "epoch_time_sec": r["epoch_time_sec"]})
                print(f"  -> final chip={final['test_acc_chip']:.2f}% ideal={final['test_acc_ideal']:.2f}% "
                      f"wall={time.time()-t0:.1f}s", flush=True)

    # aggregate
    groups = {}
    for row in raw_rows:
        groups.setdefault((row["method"], row["regime"]), []).append(row)
    summary = []
    for (method, reg), rows in groups.items():
        def stat(f):
            vals = np.array([float(r[f]) for r in rows])
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ph_m, ph_s = stat("test_acc_chip")
        id_m, id_s = stat("test_acc_ideal")
        et_m, _ = stat("mean_epoch_time_sec")
        fl_m, _ = stat("final_train_loss")
        r0 = rows[0]
        summary.append({
            "run_mode": args.run_mode, "dataset": "mnist_8x8", "method": method,
            "regime": reg, "bits": r0["bits"], "drift_pct": r0["drift_pct"],
            "thermal_std": r0["thermal_std"], "shot_coeff": r0["shot_coeff"],
            "phase_bits": r0["phase_bits"], "phase_noise_std": r0["phase_noise_std"],
            "seed": "aggregate", "epochs": r0["epochs"],
            "test_acc_chip_mean": ph_m, "test_acc_chip_std": ph_s,
            "test_acc_ideal_mean": id_m, "test_acc_ideal_std": id_s,
            "epoch_time_sec_mean": et_m, "final_train_loss_mean": fl_m,
            "n_phase_params": r0["n_phase_params"], "n_weight_params": r0["n_weight_params"],
        })

    def write_csv(path, fields, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    write_csv(out_dir / "mzi_pilot_raw.csv", RAW_FIELDS, raw_rows)
    write_csv(out_dir / "mzi_pilot_summary.csv", SUMMARY_FIELDS, summary)
    write_csv(out_dir / "mzi_pilot_curves.csv", CURVE_FIELDS, curve_rows)

    # Phase-bit / thermal sensitivity sweep for a trained (typical, first seed)
    sweep_rows = []
    target_regimes = [r for r in regimes if r["regime"] in ("typical", "harsh")]
    for regime in target_regimes:
        seed = seeds[0]
        for method in ("mzi_qat", "mzi_posthoc"):
            if method == "mzi_posthoc":
                ck = (regime["regime"], seed)
                if ck not in trained:
                    continue
                p_dense, _ = trained[ck]
                params, offs = posthoc_mzi_from_dense(p_dense, regime, seed)
            else:
                ck2 = (regime["regime"], seed, "mzi_qat")
                if ck2 in trained:
                    params, offs = trained[ck2]
                else:
                    continue
            for pb in (4, 5, 6, 7, 8, 10, 32):
                acc, _ = evaluate_model(method, params, regime, offs, drifts, x_te, y_te,
                                        eval_key=jax.random.PRNGKey(999), phase_bits=pb)
                sweep_rows.append({"sweep": "phase_bits", "method": method,
                                   "regime": regime["regime"], "seed": seed,
                                   "phase_bits": pb, "phase_noise_std": float(regime["phase_noise_std"]),
                                   "test_acc_chip": acc})
            for pn in (0.0, 0.01, 0.02, 0.05, 0.1):
                # use offsets re-drawn at pn to vary thermal phase error
                offs_s = phase_offsets_for(seed, pn)
                acc, _ = evaluate_model(method, params, regime, offs_s, drifts, x_te, y_te,
                                        eval_key=jax.random.PRNGKey(999),
                                        phase_bits=int(regime["phase_bits"]))
                sweep_rows.append({"sweep": "phase_noise", "method": method,
                                   "regime": regime["regime"], "seed": seed,
                                   "phase_bits": int(regime["phase_bits"]),
                                   "phase_noise_std": pn, "test_acc_chip": acc})
    if sweep_rows:
        fields = ["sweep", "method", "regime", "seed", "phase_bits", "phase_noise_std",
                  "test_acc_chip"]
        write_csv(out_dir / "phase_sensitivity.csv", fields, sweep_rows)

    # Mesh diagnostics: phase error metrics level (synthetic, no training)
    diag_rows = []
    for n in (16, 32, 64):
        for pb in (4, 5, 6, 8, 10):
            for pn in (0.0, 0.01, 0.02, 0.05):
                diag_rows.append({
                    "n_modes": n, "phase_bits": pb, "phase_noise_std": pn,
                    "rel_matrix_error": phase_matrix_error(n, pb, trials=3, seed=0, phase_noise_std=pn),
                    "orthogonality_error": phase_orthogonality_error(n, pb, trials=2, seed=0, phase_noise_std=pn),
                })
    write_csv(out_dir / "mzi_mesh_diagnostics.csv",
              ["n_modes", "phase_bits", "phase_noise_std", "rel_matrix_error", "orthogonality_error"],
              diag_rows)

    print("\n=== MZI pilot summary ===")
    for r in summary:
        print(f"{r['method']:<14} {r['regime']:<8} chip={r['test_acc_chip_mean']:.2f}±"
              f"{r['test_acc_chip_std']:.2f} ideal={r['test_acc_ideal_mean']:.2f} "
              f"t={r['epoch_time_sec_mean']:.2f}s")
    print(f"Total wall: {time.time() - t_all:.1f}s; saved to {out_dir}")


if __name__ == "__main__":
    main()
