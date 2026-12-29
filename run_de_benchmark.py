#!/usr/bin/env python3
"""Unified benchmark for In-situ DE-DeltaY (forward-only evolutionary targets)
and the reference methods on CIFAR-10 / MNIST.

Methods
-------
  offchip_adam             Off-chip Adam trained in ideal digital arithmetic
  insitu_photonic_dfa      In-situ Photonic DFA (forward-only baseline)
  insitu_lm_subchains      In-situ Linear LM-DeltaY + Random Sub-chains (old method)
  de_pinv                  In-situ DE-DeltaY (Pseudoinverse M-step)
  de_orth                  In-situ DE-DeltaY (Orthogonal / MZI Procrustes M-step)
  hybrid_de                Off-chip Adam fine-tuned for 3 epochs by DE-DeltaY

All in-situ methods execute the real noisy photonic forward simulator
(quantisation + static drift + detector noise).  DE-DeltaY never calls
autodiff or CG: candidate targets are scored exclusively by direct forward
passes through the upper noisy photonic layers.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import time
from pathlib import Path

_jax_cache_dir = Path.cwd() / ".jax_cache"
_jax_cache_dir.mkdir(exist_ok=True)
_autotune_dir = _jax_cache_dir / "autotune"
_autotune_dir.mkdir(exist_ok=True)
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(_jax_cache_dir)


def _sanitize_xla_flags():
    import shlex
    flags = shlex.split(os.environ.get("XLA_FLAGS", ""))
    out = []
    for f in flags:
        if f.startswith("--xla_gpu_per_fusion_autotune_cache_dir"):
            continue
        if f.startswith("--xla_gpu_strict_conv_algorithm_picker"):
            continue
        out.append(f)
    out.append(f"--xla_gpu_per_fusion_autotune_cache_dir={_autotune_dir}")
    out.append("--xla_gpu_strict_conv_algorithm_picker=false")
    os.environ["XLA_FLAGS"] = " ".join(out)


_sanitize_xla_flags()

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

from src.data import load_dataset
from src.logging_utils import ProgressLogger, ProgressTracker
from src.model import DEFAULT_SLOPE, init_opt_state, init_weights, predict_ideal
from src.photonic_hw import make_drifts, predict_photonic, predict_photonic_realistic, thermal_drift_step
from src.solvers import make_lm_insitu_step, random_subchain_choice
from src.de_solvers import make_de_insitu_step, sample_subchain_choice
from src.baselines import (
    init_system,
    make_adam_step,
    make_dfa_insitu_step,
    make_qat_adam_step,
    make_sliding_insitu_steps,
)
from src.residual_solvers import (
    make_de_insitu_step_residual,
    make_lm_insitu_step_residual,
    predict_ideal_residual,
    predict_photonic_residual,
)

# ----------------------------------------------------------------------------
# Regimes and methods
# ----------------------------------------------------------------------------
REGIMES = [
    {"regime": "ideal", "regime_id": 0, "name": "Ideal (32-bit, 0%)",
     "bits": 32, "drift": 0.00, "det_noise": 0.00, "lam_scale": 1.0},
    {"regime": "light", "regime_id": 1, "name": "Light noise (8-bit, 5%)",
     "bits": 8, "drift": 0.05, "det_noise": 0.04, "lam_scale": 3.0},
    {"regime": "typical", "regime_id": 2, "name": "Typical chip (6-bit, 12%)",
     "bits": 6, "drift": 0.12, "det_noise": 0.10, "lam_scale": 8.0},
    {"regime": "harsh", "regime_id": 3, "name": "Harsh analog (5-bit, 18%)",
     "bits": 5, "drift": 0.18, "det_noise": 0.15, "lam_scale": 15.0},
]

METHODS = [
    "offchip_adam",
    "insitu_photonic_dfa",
    "insitu_lm_subchains",
    "de_pinv",
    "de_orth",
    "hybrid_de",
    # Alternative 3-epoch fine-tuning methods starting from the SAME
    # 15-epoch Off-chip Adam checkpoint (comparison of post-pretraining algorithms).
    "ft_qat",
    "ft_lm",
    "ft_dfa",
    "ft_de_orth",
    "ft_sliding",
    # Residual-shortcut (forward skip) variants, trained from scratch 15 epochs.
    "res_lm",
    "res_de_pinv",
    "res_de_orth",
    # EMA-smoothing transfer / fine-tuning variants.
    "offchip_ema",
    "ft_de_ema_init",
    "ft_de_ema_ft",
    "ft_de_ema_both",
]

RESIDUAL_METHODS = {"res_lm", "res_de_pinv", "res_de_orth"}
EMA_METHODS = {"offchip_ema", "ft_de_ema_init", "ft_de_ema_ft", "ft_de_ema_both"}

# Methods that start from the Off-chip Adam pretrained weights and run 3
# in-situ fine-tuning epochs (``hybrid_de`` is the DE-ΔY Pseudoinverse member).
FT_METHODS = {"hybrid_de", "ft_qat", "ft_lm", "ft_dfa", "ft_de_orth", "ft_sliding",
              "ft_de_ema_init", "ft_de_ema_ft", "ft_de_ema_both"}

OFFCHIP_METHODS = {"offchip_adam", "offchip_ema"}

EVAL_KEY_TAGS = {
    "offchip_adam": 200,
    "insitu_photonic_dfa": 500,
    "insitu_lm_subchains": 300,
    "de_pinv": 700,
    "de_orth": 800,
    "hybrid_de": 900,
    "ft_qat": 210,
    "ft_lm": 310,
    "ft_dfa": 510,
    "ft_de_orth": 810,
    "ft_sliding": 410,
    "res_lm": 320,
    "res_de_pinv": 720,
    "res_de_orth": 820,
    "offchip_ema": 220,
    "ft_de_ema_init": 910,
    "ft_de_ema_ft": 920,
    "ft_de_ema_both": 930,
}

N_CHUNKS = 20

DE_DEFAULT = {
    "K": 8,
    "eps": 1.0,
    "eta": 1.0,
    "pop_mode": "channel",
    "use_de_tail": False,
    "F": 0.5,
    "p_top": 0.30,
    "p_mid": 0.35,
    "p_full": 0.35,
    "beta_base": 0.04,
    "beta_decay": 0.90,
    "beta_min": 0.015,
    "orth_top": False,
    "orth_scale": "none",
    "mu": 1.2,
    "hybrid_beta_base": 0.02,
    "hybrid_beta_decay": 0.90,
    "hybrid_beta_min": 0.015,
    "hybrid_epochs": 3,
    "hybrid_source_epochs": 15,
    "ft_qat_lr": 3e-4,
    "ft_sliding_lr_state": 0.22,
    "res_lm_beta_base": 0.07,
    # EMA smoothing experiments
    "ema_pre_decay": 0.99,
    "ema_ft_decay": 0.95,
}


def _num_batches(n_train: int, batch_size: int, max_batches: int | None) -> int:
    nb = n_train // batch_size
    if max_batches is not None and max_batches > 0:
        nb = min(nb, max_batches)
    return nb


def _slices(x_shuffled, y_shuffled, nb, batch_size):
    for i in range(nb):
        yield i, x_shuffled[i * batch_size:(i + 1) * batch_size], y_shuffled[i * batch_size:(i + 1) * batch_size]


# ----------------------------------------------------------------------------
# Trainers
# ----------------------------------------------------------------------------
def train_offchip_adam(x_train, y_train_oh, epochs, batch_size, seed, max_batches=None,
                       epoch_cb=None, ema_decay=None, return_ema=False):
    rng = np.random.default_rng(seed)
    weights = init_weights(jax.random.PRNGKey(seed))
    ema_weights = weights
    opt_state = init_opt_state(weights)
    step_fn = make_adam_step(slope=DEFAULT_SLOPE, lr=1e-3)
    nb = _num_batches(len(x_train), batch_size, max_batches)
    step = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        epoch_loss = 0.0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            step += 1
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            weights, opt_state, loss = step_fn(xb, yb, weights, opt_state, step)
            if ema_decay is not None:
                ema_weights = tuple(ema_decay * e + (1.0 - ema_decay) * w
                                    for e, w in zip(ema_weights, weights))
            epoch_loss += float(loss)
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0,
            "state": ema_weights if (ema_decay is not None and return_ema) else weights,
            "cum_chip_passes": 0, "epoch_chip_passes": 0,
            "cum_candidate_passes": 0, "epoch_candidate_passes": 0,
            "drifts": None,
        }
        if ema_decay is not None:
            rec["state_ema"] = ema_weights
            rec["state_raw"] = weights
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
    return records


def train_insitu_dfa(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                     max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None,
                     init_state=None, beta_base=0.07, beta_decay=0.90, beta_min=0.015,
                     key_offset=0):
    rng = np.random.default_rng(seed)
    weights, dfa_mats = init_system(jax.random.PRNGKey(seed))
    if init_state is not None:
        weights = init_state
    step_fn = make_dfa_insitu_step(regime["bits"], regime["det_noise"], regime["lam_scale"],
                                   slope=DEFAULT_SLOPE, noise_cfg=regime.get("noise_cfg"))
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        beta = max(beta_min, beta_base * (beta_decay ** (epoch - 1)))
        epoch_loss = 0.0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            weights, loss = step_fn(xb, yb, weights, dfa_mats, drifts,
                                    jax.random.PRNGKey(key_offset + epoch * 3000 + i),
                                    lr_state=0.22, beta=beta)
            epoch_loss += float(loss)
            cum_passes += 1
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0, "state": weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": 0, "epoch_candidate_passes": 0,
            "drifts": drifts,
        }
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


def train_insitu_lm(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                    max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None,
                    init_state=None, beta_base=0.07, beta_decay=0.90, beta_min=0.015,
                    key_offset=0):
    rng = np.random.default_rng(seed)
    weights = init_state if init_state is not None else init_weights(jax.random.PRNGKey(seed))
    step_fn = make_lm_insitu_step(regime["bits"], regime["det_noise"], regime["lam_scale"],
                                  slope=DEFAULT_SLOPE, cg_maxiter=4, noise_cfg=regime.get("noise_cfg"))
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        beta = max(beta_min, beta_base * (beta_decay ** (epoch - 1)))
        epoch_loss = 0.0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            choice = random_subchain_choice(rng, 0.35)
            weights, loss = step_fn(xb, yb, weights, drifts,
                                    jax.random.PRNGKey(key_offset + epoch * 1000 + i), choice,
                                    mu=1.2, beta=beta)
            epoch_loss += float(loss)
            cum_passes += 1
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0, "state": weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": 0, "epoch_candidate_passes": 0,
            "drifts": drifts,
        }
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


def train_insitu_de(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                    max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None,
                    de_cfg=None, weight_update="pseudoinverse", init_state=None,
                    beta_schedule=None, key_offset=0, ema_decay=None, return_ema=False):
    """Train with In-situ DE-DeltaY.

    Each batch executes one base forward pass and, for the randomly selected
    sub-chain, K direct candidate forward passes per DE-searched hidden layer
    through the *real noisy* upper photonic layers.  ``epoch_candidate_passes``
    counts these candidate upper-path forward passes.
    """
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    rng = np.random.default_rng(seed)
    weights = init_state if init_state is not None else init_weights(jax.random.PRNGKey(seed))
    ema_weights = weights
    step_fn = make_de_insitu_step(
        regime["bits"], regime["det_noise"], regime["lam_scale"],
        K=int(cfg["K"]), eps=float(cfg["eps"]), eta=float(cfg["eta"]),
        pop_mode=str(cfg["pop_mode"]), use_de_tail=bool(cfg["use_de_tail"]),
        F=float(cfg["F"]), weight_update=weight_update,
        orth_scale=str(cfg["orth_scale"]), orth_top=bool(cfg["orth_top"]),
        slope=DEFAULT_SLOPE, noise_cfg=regime.get("noise_cfg"),
    )
    K = int(cfg["K"])
    p_top, p_mid, p_full = float(cfg["p_top"]), float(cfg["p_mid"]), float(cfg["p_full"])
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    cum_cand = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if beta_schedule == "hybrid":
            beta = max(float(cfg["hybrid_beta_min"]),
                       float(cfg["hybrid_beta_base"]) * (float(cfg["hybrid_beta_decay"]) ** (epoch - 1)))
        else:
            beta = max(float(cfg["beta_min"]),
                       float(cfg["beta_base"]) * (float(cfg["beta_decay"]) ** (epoch - 1)))
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        epoch_loss = 0.0
        epoch_cand = 0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            choice = sample_subchain_choice(rng, p_top=p_top, p_mid=p_mid, p_full=p_full)
            weights, loss = step_fn(xb, yb, weights, drifts,
                                    jax.random.PRNGKey(key_offset + epoch * 1000 + i),
                                    choice, beta, float(cfg["mu"]))
            if ema_decay is not None:
                ema_weights = tuple(ema_decay * e + (1.0 - ema_decay) * w
                                    for e, w in zip(ema_weights, weights))
            epoch_loss += float(loss)
            cum_passes += 1
            if choice == 1:
                c = K
            elif choice == 2:
                c = 2 * K
            else:
                c = 0
            epoch_cand += c
            cum_cand += c
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0,
            "state": ema_weights if (ema_decay is not None and return_ema) else weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": cum_cand, "epoch_candidate_passes": epoch_cand,
            "drifts": drifts,
        }
        if ema_decay is not None:
            rec["state_ema"] = ema_weights
            rec["state_raw"] = weights
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


def train_hybrid_de(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                    max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None, de_cfg=None):
    """Off-chip Adam for ``hybrid_source_epochs`` then DE-DeltaY fine-tuning."""
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    source_epochs = int(cfg["hybrid_source_epochs"])
    # Hybrid fine-tuning is always limited to cfg['hybrid_epochs'] (default 3),
    # independently of the 15-epoch source Off-chip Adam schedule.
    ft_epochs = int(cfg["hybrid_epochs"])
    base_recs = train_offchip_adam(x_train, y_train_oh, source_epochs, batch_size, seed,
                                   max_batches=max_batches)
    init_state = base_recs[-1]["state"]
    return train_insitu_de(
        x_train, y_train_oh, regime, drifts, ft_epochs, batch_size, seed,
        max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma, epoch_cb=epoch_cb,
        de_cfg=cfg, weight_update="pseudoinverse", init_state=init_state,
        beta_schedule="hybrid", key_offset=50000,
    )


def train_ft_de(x_train, y_train_oh, regime, drifts, init_state, batch_size, seed,
                de_cfg=None, weight_update="pseudoinverse", max_batches=None,
                thermal_drift_sigma=0.0, epoch_cb=None):
    """3-epoch DE-DeltaY fine-tuning from a supplied pretrained state."""
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    ft_epochs = int(cfg["hybrid_epochs"])
    return train_insitu_de(
        x_train, y_train_oh, regime, drifts, ft_epochs, batch_size, seed,
        max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma, epoch_cb=epoch_cb,
        de_cfg=cfg, weight_update=weight_update, init_state=init_state,
        beta_schedule="hybrid", key_offset=50000,
    )


def train_ft_qat(x_train, y_train_oh, regime, drifts, init_state, batch_size, seed,
                 max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None,
                 lr=1e-3, key_offset=60000, de_cfg=None):
    """QAT / Noise-aware Adam fine-tuning from a supplied pretrained state."""
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    ft_epochs = int(cfg["hybrid_epochs"])
    rng = np.random.default_rng(seed)
    weights = init_state
    opt_state = init_opt_state(weights)
    step_fn = make_qat_adam_step(bits=regime["bits"], det_noise=regime["det_noise"],
                                 slope=DEFAULT_SLOPE, lr=lr, noise_cfg=regime.get("noise_cfg"))
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    records = []
    for epoch in range(1, ft_epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        epoch_loss = 0.0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            key = jax.random.PRNGKey(key_offset + epoch * 4000 + i)
            weights, opt_state, loss = step_fn(xb, yb, weights, drifts, key, opt_state, epoch * nb + i + 1)
            epoch_loss += float(loss)
            cum_passes += 1
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0, "state": weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": 0, "epoch_candidate_passes": 0,
            "drifts": drifts,
        }
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


def train_ft_sliding(x_train, y_train_oh, regime, drifts, init_state, batch_size, seed,
                     max_batches=None, thermal_drift_sigma=0.0, epoch_cb=None,
                     de_cfg=None, lr_state=0.22, key_offset=70000):
    """Sliding-Window fine-tuning from a supplied pretrained state."""
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    ft_epochs = int(cfg["hybrid_epochs"])
    rng = np.random.default_rng(seed)
    weights = init_state
    step_fn = make_sliding_insitu_steps(regime["bits"], regime["det_noise"], regime["lam_scale"],
                                        forward_slope=DEFAULT_SLOPE, state_slope=DEFAULT_SLOPE,
                                        noise_cfg=regime.get("noise_cfg"))
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    records = []
    for epoch in range(1, ft_epochs + 1):
        t0 = time.time()
        beta = max(float(cfg["hybrid_beta_min"]),
                   float(cfg["hybrid_beta_base"]) * (float(cfg["hybrid_beta_decay"]) ** (epoch - 1)))
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        stage = 1 if epoch <= 2 else 0
        epoch_loss = 0.0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            weights, loss = step_fn(xb, yb, weights, drifts,
                                    jax.random.PRNGKey(key_offset + epoch * 2000 + i), stage,
                                    lr_state=lr_state, beta=beta)
            epoch_loss += float(loss)
            cum_passes += 1
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0, "state": weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": 0, "epoch_candidate_passes": 0,
            "drifts": drifts,
        }
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


def train_residual_insitu(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                          mode="de_pinv", max_batches=None, thermal_drift_sigma=0.0,
                          epoch_cb=None, de_cfg=None, init_state=None):
    """Train residual-architecture LM-DeltaY or DE-DeltaY from scratch."""
    cfg = dict(DE_DEFAULT)
    if de_cfg:
        cfg.update(de_cfg)
    rng = np.random.default_rng(seed)
    weights = init_state if init_state is not None else init_weights(jax.random.PRNGKey(seed))
    K = int(cfg["K"])
    if mode == "lm":
        step_fn = make_lm_insitu_step_residual(
            regime["bits"], regime["det_noise"], regime["lam_scale"],
            slope=DEFAULT_SLOPE, cg_maxiter=4)
    else:
        step_fn = make_de_insitu_step_residual(
            regime["bits"], regime["det_noise"], regime["lam_scale"],
            K=K, eps=float(cfg["eps"]), eta=float(cfg["eta"]),
            pop_mode=str(cfg["pop_mode"]), use_de_tail=bool(cfg["use_de_tail"]),
            F=float(cfg["F"]),
            weight_update=("orthogonal" if mode == "de_orth" else "pseudoinverse"),
            orth_scale=str(cfg["orth_scale"]), slope=DEFAULT_SLOPE)
    nb = _num_batches(len(x_train), batch_size, max_batches)
    cum_passes = 0
    cum_cand = 0
    records = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if mode == "lm":
            beta = max(0.015, float(cfg["res_lm_beta_base"]) * (0.90 ** (epoch - 1)))
        else:
            beta = max(float(cfg["beta_min"]),
                       float(cfg["beta_base"]) * (float(cfg["beta_decay"]) ** (epoch - 1)))
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train_oh[perm]
        epoch_loss = 0.0
        epoch_cand = 0
        for i, xb_raw, yb_raw in _slices(x_shuf, y_shuf, nb, batch_size):
            xb, yb = jnp.array(xb_raw), jnp.array(yb_raw)
            if mode == "lm":
                choice = random_subchain_choice(rng, 0.35)
            else:
                choice = sample_subchain_choice(
                    rng, p_top=float(cfg["p_top"]), p_mid=float(cfg["p_mid"]),
                    p_full=float(cfg["p_full"]))
            weights, loss = step_fn(xb, yb, weights, drifts,
                                    jax.random.PRNGKey(epoch * 1000 + i), choice, beta,
                                    float(cfg["mu"]))
            epoch_loss += float(loss)
            cum_passes += 1
            if mode != "lm":
                c = K if choice == 1 else (2 * K if choice == 2 else 0)
                epoch_cand += c
                cum_cand += c
        rec = {
            "epoch": epoch, "train_loss": epoch_loss / nb,
            "epoch_time_sec": time.time() - t0, "state": weights,
            "cum_chip_passes": cum_passes, "epoch_chip_passes": nb,
            "cum_candidate_passes": cum_cand, "epoch_candidate_passes": epoch_cand,
            "drifts": drifts,
        }
        if epoch_cb is not None:
            epoch_cb(epoch, rec)
        records.append(rec)
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + epoch), thermal_drift_sigma)
    return records


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate_state(method, state, x_test, y_test_lbl, drifts, regime,
                   eval_chunks=N_CHUNKS, include_ideal=True):
    bits, det_noise = regime["bits"], regime["det_noise"]
    tag = EVAL_KEY_TAGS[method]
    key = jax.random.PRNGKey(tag)
    ph_preds, id_preds = [], []
    is_res = method in RESIDUAL_METHODS
    for idx, xb in enumerate(np.array_split(x_test, eval_chunks)):
        xb_j = jnp.array(xb)
        chunk_key = jax.random.fold_in(key, idx)
        if is_res:
            ph_preds.append(np.array(predict_photonic_residual(
                xb_j, state, drifts, chunk_key, bits, det_noise, DEFAULT_SLOPE)))
            if include_ideal:
                id_preds.append(np.array(predict_ideal_residual(xb_j, state, DEFAULT_SLOPE)))
        else:
            noise_cfg = regime.get("noise_cfg")
            if noise_cfg is not None:
                ph_preds.append(np.array(predict_photonic_realistic(
                    xb_j, state, drifts, chunk_key, bits, tuple(noise_cfg), DEFAULT_SLOPE)))
            else:
                ph_preds.append(np.array(predict_photonic(
                    xb_j, state, drifts, chunk_key, bits, det_noise, DEFAULT_SLOPE)))
            if include_ideal:
                id_preds.append(np.array(predict_ideal(xb_j, state, DEFAULT_SLOPE)))
    acc_ph = float(np.mean(np.concatenate(ph_preds) == y_test_lbl) * 100.0)
    acc_id = float(np.mean(np.concatenate(id_preds) == y_test_lbl) * 100.0) if include_ideal else float("nan")
    return acc_ph, acc_id


# ----------------------------------------------------------------------------
# CSV schemas / aggregation
# ----------------------------------------------------------------------------
SUMMARY_FIELDS = [
    "run_mode", "dataset", "method", "regime", "bits", "drift_pct", "det_noise", "n_seeds",
    "test_acc_photonic_mean", "test_acc_photonic_std", "test_acc_photonic_pm_std",
    "test_acc_ideal_mean", "test_acc_ideal_std",
    "epoch_time_sec_mean", "epoch_time_sec_std",
    "total_train_time_sec_mean", "total_train_time_sec_std",
    "chip_forward_passes_mean", "chip_forward_passes_std",
    "candidate_forward_passes_mean", "candidate_forward_passes_std",
    "final_train_loss_mean", "final_train_loss_std",
]
CURVE_FIELDS = [
    "run_mode", "dataset", "method", "regime", "bits", "drift_pct", "det_noise", "seed", "epoch",
    "train_loss", "test_acc_photonic", "test_acc_ideal", "epoch_time_sec",
    "chip_forward_passes", "cumulative_chip_forward_passes",
    "candidate_forward_passes", "cumulative_candidate_forward_passes",
]
RAW_FIELDS = [
    "run_mode", "dataset", "method", "regime", "bits", "drift_pct", "det_noise", "seed",
    "test_acc_photonic", "test_acc_ideal", "final_train_loss",
    "total_train_time_sec", "mean_epoch_time_sec", "total_chip_forward_passes",
    "total_candidate_forward_passes",
]


def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate_summary(raw_rows):
    groups = {}
    for row in raw_rows:
        key = (row["run_mode"], row["dataset"], row["method"], row["regime"])
        groups.setdefault(key, []).append(row)
    out = []
    for (run_mode, dataset, method, regime), rows in groups.items():
        def stats(field):
            vals = np.array([float(r[field]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return mean, std

        ph_mean, ph_std = stats("test_acc_photonic")
        id_mean, id_std = stats("test_acc_ideal")
        et_mean, et_std = stats("mean_epoch_time_sec")
        tt_mean, tt_std = stats("total_train_time_sec")
        cp_mean, cp_std = stats("total_chip_forward_passes")
        cand_mean, cand_std = stats("total_candidate_forward_passes")
        fl_mean, fl_std = stats("final_train_loss")
        r0 = rows[0]
        out.append({
            "run_mode": run_mode, "dataset": dataset, "method": method, "regime": regime,
            "bits": r0["bits"], "drift_pct": r0["drift_pct"], "det_noise": r0["det_noise"],
            "n_seeds": len(rows),
            "test_acc_photonic_mean": ph_mean, "test_acc_photonic_std": ph_std,
            "test_acc_photonic_pm_std": f"{ph_mean:.2f} ± {ph_std:.2f}",
            "test_acc_ideal_mean": id_mean, "test_acc_ideal_std": id_std,
            "epoch_time_sec_mean": et_mean, "epoch_time_sec_std": et_std,
            "total_train_time_sec_mean": tt_mean, "total_train_time_sec_std": tt_std,
            "chip_forward_passes_mean": cp_mean, "chip_forward_passes_std": cp_std,
            "candidate_forward_passes_mean": cand_mean, "candidate_forward_passes_std": cand_std,
            "final_train_loss_mean": fl_mean, "final_train_loss_std": fl_std,
        })
    method_order = {m: i for i, m in enumerate(METHODS)}
    regime_order = {r["regime"]: r["regime_id"] for r in REGIMES}
    out.sort(key=lambda r: (method_order.get(r["method"], 99), regime_order.get(r["regime"], 99)))
    return out


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def _resolve_regimes(names):
    if not names:
        return REGIMES
    lut = {r["regime"]: r for r in REGIMES}
    lut.update({str(r["regime_id"]): r for r in REGIMES})
    out = []
    for n in names:
        if n not in lut:
            raise ValueError(f"Unknown regime {n!r}; choose from {list(lut)}")
        out.append(lut[n])
    return out


def run_benchmark(seeds, regimes, methods, epochs, batch_size, dataset="cifar10",
                  max_batches=None, thermal_drift_sigma=0.0, run_mode="full",
                  output_dir="results", eval_chunks=N_CHUNKS, verbose=True,
                  logger=None, de_cfg=None, eval_every_epoch=True):
    log = logger if logger is not None else ProgressLogger()
    run_cfg = dict(DE_DEFAULT)
    if de_cfg:
        run_cfg.update(de_cfg)
    log.header(f"DE benchmark START mode={run_mode} dataset={dataset} seeds={seeds} "
               f"epochs={epochs} batch={batch_size} max_batches={max_batches or 'all'} methods={methods}")
    log(f"DE config: {json.dumps(run_cfg)}")
    log(f"Loading {dataset} ...")
    (x_train, y_train_oh, y_train_lbl), (x_test, y_test_oh, y_test_lbl) = load_dataset(dataset)
    log(f"Dataset: {dataset} | train={len(x_train)} test={len(x_test)}")

    curve_rows = []
    raw_rows = []
    total_t0 = time.time()

    for seed in seeds:
        offchip_cache = {}
        pretrained_cache = {}

        def _get_pretrained(_seed):
            """Train the 15-epoch Off-chip Adam checkpoint once per seed (raw + EMA)."""
            if "state" not in pretrained_cache:
                src_epochs = int(run_cfg["hybrid_source_epochs"])
                log(f"\n[seed={_seed}] Training Off-chip Adam pretraining checkpoint "
                    f"({src_epochs} epochs, ideal arithmetic, EMA decay={run_cfg['ema_pre_decay']}) ...")
                pre_recs = train_offchip_adam(
                    x_train, y_train_oh, src_epochs, batch_size, _seed,
                    max_batches=max_batches, ema_decay=float(run_cfg["ema_pre_decay"]))
                pretrained_cache["state"] = pre_recs[-1]["state"]
                pretrained_cache["state_ema"] = pre_recs[-1]["state_ema"]
                log(f"  pretrain done: loss {pre_recs[0]['train_loss']:.4f} -> "
                    f"{pre_recs[-1]['train_loss']:.4f}")
            return pretrained_cache["state"]

        def _get_pretrained_ema(_seed):
            _get_pretrained(_seed)
            return pretrained_cache["state_ema"]

        for regime in regimes:
            drifts = make_drifts(jax.random.PRNGKey(100 + regime["regime_id"]),
                                 init_weights(jax.random.PRNGKey(seed)), regime["drift"])

            for method in methods:
                # Off-chip Adam / Off-chip EMA are trained once per seed and evaluated on every regime.
                if method in ("offchip_adam", "offchip_ema"):
                    ck = (seed, method)
                    if ck not in offchip_cache:
                        log(f"\n[seed={seed}] Training {method} (ideal arithmetic) ...")
                        if method == "offchip_ema":
                            offchip_cache[ck] = train_offchip_adam(
                                x_train, y_train_oh, epochs, batch_size, seed,
                                max_batches=max_batches,
                                ema_decay=float(run_cfg["ema_pre_decay"]), return_ema=True)
                        else:
                            offchip_cache[ck] = train_offchip_adam(
                                x_train, y_train_oh, epochs, batch_size, seed, max_batches=max_batches)
                        log(f"  done: loss {offchip_cache[ck][0]['train_loss']:.4f} -> "
                            f"{offchip_cache[ck][-1]['train_loss']:.4f}")
                    recs = offchip_cache[ck]
                    log(f"\n[seed={seed} | regime={regime['regime']}] Evaluating {method} ...")
                    for rec in recs:
                        if eval_every_epoch:
                            acc_ph, acc_id = evaluate_state(method, rec["state"], x_test, y_test_lbl,
                                                            drifts, regime, eval_chunks)
                        else:
                            acc_ph, acc_id = float("nan"), float("nan")
                        curve_rows.append(_curve_row(method, dataset, regime, seed, rec, acc_ph, acc_id, run_mode))
                    acc_ph, acc_id = evaluate_state(method, recs[-1]["state"], x_test, y_test_lbl,
                                                    drifts, regime, eval_chunks)
                    raw_rows.append(_raw_row(method, dataset, regime, seed, recs, acc_ph, acc_id, run_mode))
                    log(f"  -> {method:<24} | {regime['regime']:<7} | seed={seed} | "
                        f"chip={acc_ph:.2f}% ideal={acc_id:.2f}%")
                    continue

                log(f"\n[seed={seed} | regime={regime['regime']}] Training {method} on-chip ...")
                t0 = time.time()
                display_epochs = int(run_cfg["hybrid_epochs"]) if method in FT_METHODS else epochs

                def _cb(epoch, rec, _method=method, _regime=regime, _disp_epochs=display_epochs):
                    if eval_every_epoch:
                        acc_ph, acc_id = evaluate_state(_method, rec["state"], x_test, y_test_lbl,
                                                        rec["drifts"], _regime, eval_chunks)
                        rec["_acc_ph"] = acc_ph
                        rec["_acc_id"] = acc_id
                        log(f"    [{_method} | {_regime['regime']} | seed={seed} | epoch {epoch}/{_disp_epochs}] "
                            f"loss={rec['train_loss']:.4f} chip={acc_ph:.2f}% ideal={acc_id:.2f}% "
                            f"t={rec['epoch_time_sec']:.2f}s")

                if method == "insitu_photonic_dfa":
                    recs = train_insitu_dfa(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                                            max_batches, thermal_drift_sigma, epoch_cb=_cb)
                elif method == "insitu_lm_subchains":
                    recs = train_insitu_lm(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                                           max_batches, thermal_drift_sigma, epoch_cb=_cb)
                elif method == "de_pinv":
                    recs = train_insitu_de(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                                           max_batches, thermal_drift_sigma, epoch_cb=_cb, de_cfg=de_cfg,
                                           weight_update="pseudoinverse")
                elif method == "de_orth":
                    recs = train_insitu_de(x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                                           max_batches, thermal_drift_sigma, epoch_cb=_cb, de_cfg=de_cfg,
                                           weight_update="orthogonal")
                elif method == "hybrid_de":
                    recs = train_ft_de(x_train, y_train_oh, regime, drifts, _get_pretrained(seed),
                                       batch_size, seed, de_cfg=de_cfg, weight_update="pseudoinverse",
                                       max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma,
                                       epoch_cb=_cb)
                elif method == "ft_de_orth":
                    recs = train_ft_de(x_train, y_train_oh, regime, drifts, _get_pretrained(seed),
                                       batch_size, seed, de_cfg=de_cfg, weight_update="orthogonal",
                                       max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma,
                                       epoch_cb=_cb)
                elif method == "ft_qat":
                    recs = train_ft_qat(x_train, y_train_oh, regime, drifts, _get_pretrained(seed),
                                        batch_size, seed, max_batches=max_batches,
                                        thermal_drift_sigma=thermal_drift_sigma, epoch_cb=_cb,
                                        lr=float(run_cfg["ft_qat_lr"]), de_cfg=de_cfg)
                elif method == "ft_lm":
                    recs = train_insitu_lm(
                        x_train, y_train_oh, regime, drifts, int(run_cfg["hybrid_epochs"]),
                        batch_size, seed, max_batches=max_batches,
                        thermal_drift_sigma=thermal_drift_sigma, epoch_cb=_cb,
                        init_state=_get_pretrained(seed),
                        beta_base=float(run_cfg["hybrid_beta_base"]),
                        beta_decay=float(run_cfg["hybrid_beta_decay"]),
                        beta_min=float(run_cfg["hybrid_beta_min"]), key_offset=40000)
                elif method == "ft_dfa":
                    recs = train_insitu_dfa(
                        x_train, y_train_oh, regime, drifts, int(run_cfg["hybrid_epochs"]),
                        batch_size, seed, max_batches=max_batches,
                        thermal_drift_sigma=thermal_drift_sigma, epoch_cb=_cb,
                        init_state=_get_pretrained(seed),
                        beta_base=float(run_cfg["hybrid_beta_base"]),
                        beta_decay=float(run_cfg["hybrid_beta_decay"]),
                        beta_min=float(run_cfg["hybrid_beta_min"]), key_offset=45000)
                elif method == "ft_sliding":
                    recs = train_ft_sliding(
                        x_train, y_train_oh, regime, drifts, _get_pretrained(seed), batch_size, seed,
                        max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma, epoch_cb=_cb,
                        de_cfg=de_cfg, lr_state=float(run_cfg["ft_sliding_lr_state"]))
                elif method in ("ft_de_ema_init", "ft_de_ema_ft", "ft_de_ema_both"):
                    ft_epochs = int(run_cfg["hybrid_epochs"])
                    if method in ("ft_de_ema_init", "ft_de_ema_both"):
                        init_st = _get_pretrained_ema(seed)
                    else:
                        init_st = _get_pretrained(seed)
                    use_ema = method in ("ft_de_ema_ft", "ft_de_ema_both")
                    recs = train_insitu_de(
                        x_train, y_train_oh, regime, drifts, ft_epochs, batch_size, seed,
                        max_batches=max_batches, thermal_drift_sigma=thermal_drift_sigma,
                        epoch_cb=_cb, de_cfg=de_cfg, weight_update="pseudoinverse",
                        init_state=init_st, beta_schedule="hybrid", key_offset=50000,
                        ema_decay=(float(run_cfg["ema_ft_decay"]) if use_ema else None),
                        return_ema=use_ema)
                elif method in RESIDUAL_METHODS:
                    _mode = {"res_lm": "lm", "res_de_pinv": "de_pinv",
                             "res_de_orth": "de_orth"}[method]
                    recs = train_residual_insitu(
                        x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                        mode=_mode, max_batches=max_batches,
                        thermal_drift_sigma=thermal_drift_sigma, epoch_cb=_cb, de_cfg=de_cfg)
                else:
                    raise ValueError(f"Unknown method {method!r}")

                for rec in recs:
                    if "_acc_ph" in rec:
                        acc_ph, acc_id = rec["_acc_ph"], rec["_acc_id"]
                    else:
                        acc_ph, acc_id = evaluate_state(method, rec["state"], x_test, y_test_lbl,
                                                        rec["drifts"], regime, eval_chunks)
                    curve_rows.append(_curve_row(method, dataset, regime, seed, rec, acc_ph, acc_id, run_mode))
                acc_ph, acc_id = evaluate_state(method, recs[-1]["state"], x_test, y_test_lbl,
                                                drifts, regime, eval_chunks)
                raw_rows.append(_raw_row(method, dataset, regime, seed, recs, acc_ph, acc_id, run_mode))
                log(f"  -> {method:<24} | {regime['regime']:<7} | seed={seed} | "
                    f"chip={acc_ph:.2f}% ideal={acc_id:.2f}% | loss={recs[-1]['train_loss']:.4f} | "
                    f"epoch={np.mean([r['epoch_time_sec'] for r in recs]):.2f}s | "
                    f"base_passes={recs[-1]['cum_chip_passes']} "
                    f"candidate_passes={recs[-1]['cum_candidate_passes']} | wall={time.time()-t0:.1f}s")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = aggregate_summary(raw_rows)
    _write_csv(out_dir / "de_benchmark_summary.csv", SUMMARY_FIELDS, summary_rows)
    _write_csv(out_dir / "de_learning_curves.csv", CURVE_FIELDS, curve_rows)
    _write_csv(out_dir / "de_benchmark_raw.csv", RAW_FIELDS, raw_rows)
    log(f"\nSaved:\n  {out_dir / 'de_benchmark_summary.csv'}\n  "
        f"{out_dir / 'de_learning_curves.csv'}\n  {out_dir / 'de_benchmark_raw.csv'}")
    log(f"Total wall time: {time.time() - total_t0:.1f}s")
    log("\n=== DE benchmark summary (chip test accuracy, %) ===")
    header = (f"{'method':<24} {'regime':<8} {'chip acc':<18} {'ideal':<8} {'epoch s':<8} "
              f"{'base passes':<12} {'candidate passes':<16}")
    log(header)
    log("-" * len(header))
    for r in summary_rows:
        log(f"{r['method']:<24} {r['regime']:<8} {r['test_acc_photonic_pm_std']:<18} "
            f"{r['test_acc_ideal_mean']:<8.2f} {r['epoch_time_sec_mean']:<8.2f} "
            f"{r['chip_forward_passes_mean']:<12.0f} {r['candidate_forward_passes_mean']:<16.0f}")
    log.header(f"DE benchmark DONE mode={run_mode} wall={time.time() - total_t0:.1f}s")
    return summary_rows


def _curve_row(method, dataset, regime, seed, rec, acc_ph, acc_id, run_mode):
    return {
        "run_mode": run_mode, "dataset": dataset, "method": method, "regime": regime["regime"],
        "bits": regime["bits"], "drift_pct": int(round(regime["drift"] * 100)),
        "det_noise": regime["det_noise"], "seed": seed, "epoch": rec["epoch"],
        "train_loss": rec["train_loss"], "test_acc_photonic": acc_ph, "test_acc_ideal": acc_id,
        "epoch_time_sec": rec["epoch_time_sec"],
        "chip_forward_passes": rec.get("epoch_chip_passes", 0),
        "cumulative_chip_forward_passes": rec["cum_chip_passes"],
        "candidate_forward_passes": rec.get("epoch_candidate_passes", 0),
        "cumulative_candidate_forward_passes": rec.get("cum_candidate_passes", 0),
    }


def _raw_row(method, dataset, regime, seed, recs, acc_ph, acc_id, run_mode):
    return {
        "run_mode": run_mode, "dataset": dataset, "method": method, "regime": regime["regime"],
        "bits": regime["bits"], "drift_pct": int(round(regime["drift"] * 100)),
        "det_noise": regime["det_noise"], "seed": seed,
        "test_acc_photonic": acc_ph, "test_acc_ideal": acc_id,
        "final_train_loss": recs[-1]["train_loss"],
        "total_train_time_sec": float(sum(r["epoch_time_sec"] for r in recs)),
        "mean_epoch_time_sec": float(np.mean([r["epoch_time_sec"] for r in recs])),
        "total_chip_forward_passes": recs[-1]["cum_chip_passes"],
        "total_candidate_forward_passes": recs[-1].get("cum_candidate_passes", 0),
    }


def run_tune(seeds, regimes, methods, epochs, batch_size, dataset, max_batches,
             de_configs, output_dir="results/de_tune", eval_chunks=N_CHUNKS):
    """Run a grid of DE hyperparameter configurations (used for GPU tuning)."""
    (x_train, y_train_oh, y_train_lbl), (x_test, y_test_oh, y_test_lbl) = load_dataset(dataset)
    rows = []
    t_all = time.time()
    for ci, cfg_override in enumerate(de_configs):
        cfg = dict(DE_DEFAULT)
        cfg.update(cfg_override)
        for seed in seeds:
            for regime in regimes:
                drifts = make_drifts(jax.random.PRNGKey(100 + regime["regime_id"]),
                                     init_weights(jax.random.PRNGKey(seed)), regime["drift"])
                for method in methods:
                    t0 = time.time()
                    if method == "insitu_lm_subchains":
                        recs = train_insitu_lm(x_train, y_train_oh, regime, drifts, epochs,
                                               batch_size, seed, max_batches=max_batches)
                    elif method in ("de_pinv", "de_orth"):
                        recs = train_insitu_de(
                            x_train, y_train_oh, regime, drifts, epochs, batch_size, seed,
                            max_batches=max_batches, de_cfg=cfg,
                            weight_update=("orthogonal" if method == "de_orth" else "pseudoinverse"))
                    elif method == "hybrid_de":
                        recs = train_hybrid_de(x_train, y_train_oh, regime, drifts, epochs,
                                               batch_size, seed, max_batches=max_batches, de_cfg=cfg)
                    else:
                        raise ValueError(method)
                    acc_ph, acc_id = evaluate_state(method, recs[-1]["state"], x_test, y_test_lbl,
                                                    drifts, regime, eval_chunks)
                    # Also evaluate intermediate epochs (cheap, useful for convergence)
                    accs = []
                    for rec in recs:
                        a, _ = evaluate_state(method, rec["state"], x_test, y_test_lbl,
                                              drifts, regime, eval_chunks)
                        accs.append(a)
                    row = {
                        "config_id": ci, "config": json.dumps(cfg_override, sort_keys=True),
                        "method": method, "dataset": dataset, "regime": regime["regime"],
                        "seed": seed, "epochs": epochs,
                        "final_acc_chip": acc_ph, "final_acc_ideal": acc_id,
                        "acc_curve": ";".join(f"{a:.2f}" for a in accs),
                        "final_loss": recs[-1]["train_loss"],
                        "mean_epoch_time": float(np.mean([r["epoch_time_sec"] for r in recs])),
                        "wall": time.time() - t0,
                    }
                    rows.append(row)
                    print(f"[tune {ci} {method} {regime['regime']} seed={seed}] "
                          f"chip={acc_ph:.2f}% ideal={acc_id:.2f}% curve={row['acc_curve']} "
                          f"t={row['mean_epoch_time']:.2f}s cfg={cfg_override}", flush=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "de_tune_summary.csv", list(rows[0].keys()), rows)
    print(f"Total tune wall: {time.time() - t_all:.1f}s; saved {out_dir / 'de_tune_summary.csv'}")
    return rows


def parse_args():
    p = argparse.ArgumentParser(description="Unified In-situ DE-DeltaY benchmark")
    p.add_argument("--seeds", type=str, default="42,123,777")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--methods", type=str, default=",".join(METHODS))
    p.add_argument("--regimes", type=str, default=None)
    p.add_argument("--dataset", type=str, default="cifar10", help="cifar10 | mnist")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--thermal-drift", type=float, default=0.0)
    p.add_argument("--eval-chunks", type=int, default=N_CHUNKS)
    p.add_argument("--eval-every-epoch", type=int, default=1)
    p.add_argument("--output-dir", type=str, default="results/de_benchmark")
    p.add_argument("--run-mode", type=str, default="full")
    p.add_argument("--de-config", type=str, default=None,
                   help="JSON dict (or path to JSON file) overriding DE_DEFAULT")
    p.add_argument("--tune", action="store_true", help="Run hyperparameter grid instead of benchmark")
    p.add_argument("--tune-configs", type=str, default=None,
                   help="JSON list of config overrides (or path to JSON file)")
    return p.parse_args()


def _load_json_arg(text):
    """Parse a JSON literal or a path to a JSON file."""
    s = str(text).strip()
    if s.startswith("{") or s.startswith("["):
        return json.loads(s)
    return json.loads(Path(s).read_text())


def main():
    args = parse_args()
    de_cfg = _load_json_arg(args.de_config) if args.de_config else None
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"Unknown method {m!r}; choose from {METHODS}")
    regimes = _resolve_regimes([r.strip() for r in args.regimes.split(",")] if args.regimes else None)
    max_batches = None if args.max_batches is None or args.max_batches <= 0 else args.max_batches
    if args.tune:
        if not args.tune_configs:
            raise ValueError("--tune requires --tune-configs")
        tune_cfgs = _load_json_arg(args.tune_configs)
        run_tune(seeds, regimes, methods, args.epochs, args.batch_size, args.dataset,
                 max_batches, tune_cfgs, output_dir=args.output_dir, eval_chunks=args.eval_chunks)
        return
    run_benchmark(
        seeds=seeds, regimes=regimes, methods=methods, epochs=args.epochs,
        batch_size=args.batch_size, dataset=args.dataset, max_batches=max_batches,
        thermal_drift_sigma=args.thermal_drift, run_mode=args.run_mode,
        output_dir=args.output_dir, eval_chunks=args.eval_chunks,
        de_cfg=de_cfg, eval_every_epoch=bool(args.eval_every_epoch),
    )


if __name__ == "__main__":
    main()
