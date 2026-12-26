#!/usr/bin/env python3
"""Standard 5-layer MLP (784-500-100-100-10, GIFT-style ONN from
Kosmella et al. 2025) trained in-situ with our forward-only DE-DeltaY.

Datasets: MNIST (flattened 28x28 -> 784).  Methods: Off-chip Adam, In-situ
DE-DeltaY (Pseudoinverse), In-situ DE-DeltaY (Orthogonal/MZI), Hybrid
fine-tuning (3 epochs DE-DeltaY Pseudoinverse from Off-chip Adam).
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
    out = [f for f in flags if not f.startswith("--xla_gpu_per_fusion_autotune_cache_dir")
           and not f.startswith("--xla_gpu_strict_conv_algorithm_picker")]
    out.append(f"--xla_gpu_per_fusion_autotune_cache_dir={_autotune_dir}")
    out.append("--xla_gpu_strict_conv_algorithm_picker=false")
    os.environ["XLA_FLAGS"] = " ".join(out)


_sanitize_xla_flags()
os.environ.setdefault("KERAS_HOME", str(Path.cwd() / ".cache" / "keras"))

import numpy as np
import jax

if not getattr(jax.jit, "_mlp_compat", False):
    _jax_jit_orig = jax.jit

    def _mlp_compat_jit(fun=None, *jit_args, **jit_kwargs):
        if fun is None:
            return functools.partial(_jax_jit_orig, *jit_args, **jit_kwargs)
        return _jax_jit_orig(fun, *jit_args, **jit_kwargs)

    _mlp_compat_jit._mlp_compat = True
    jax.jit = _mlp_compat_jit

import jax.numpy as jnp

from src.model import DEFAULT_SLOPE, z_target_from_onehot
from src.photonic_hw import thermal_drift_step
from src.mlp_solvers import (
    init_mlp_weights,
    make_mlp_drifts,
    make_mlp_de_step,
    forward_mlp_net_ideal,
    predict_mlp_ideal,
    predict_mlp_photonic,
)
from src.de_solvers import sample_subchain_choice

REGIMES = [
    {"regime": "ideal", "regime_id": 0, "bits": 32, "drift": 0.00, "det_noise": 0.00, "lam_scale": 1.0},
    {"regime": "light", "regime_id": 1, "bits": 8, "drift": 0.05, "det_noise": 0.04, "lam_scale": 3.0},
    {"regime": "typical", "regime_id": 2, "bits": 6, "drift": 0.12, "det_noise": 0.10, "lam_scale": 8.0},
    {"regime": "harsh", "regime_id": 3, "bits": 5, "drift": 0.18, "det_noise": 0.15, "lam_scale": 15.0},
]
METHODS = ["offchip_adam", "de_pinv", "de_orth", "hybrid_de"]
EVAL_TAGS = {"offchip_adam": 200, "de_pinv": 700, "de_orth": 800, "hybrid_de": 900}
N_CHUNKS = 20


def load_mnist_flat():
    from tensorflow.keras.datasets import mnist
    (x_tr, y_tr), (x_te, y_te) = mnist.load_data()
    x_tr = (x_tr.astype(np.float32) / 127.5) - 1.0
    x_te = (x_te.astype(np.float32) / 127.5) - 1.0
    x_tr = x_tr.reshape(len(x_tr), -1)
    x_te = x_te.reshape(len(x_te), -1)
    y_tr_oh = np.eye(10, dtype=np.float32)[y_tr.squeeze()]
    y_te_oh = np.eye(10, dtype=np.float32)[y_te.squeeze()]
    return (x_tr, y_tr_oh, y_tr.squeeze()), (x_te, y_te_oh, y_te.squeeze())


def train_offchip(x_tr, y_tr, epochs, batch_size, seed, init_scale=1.0):
    rng = np.random.default_rng(seed)
    weights = init_mlp_weights(jax.random.PRNGKey(seed), scale=init_scale)
    m = tuple(jnp.zeros_like(w) for w in weights)
    v = tuple(jnp.zeros_like(w) for w in weights)

    def loss_fn(w, xb, yb):
        return jnp.mean((forward_mlp_net_ideal(xb, w, DEFAULT_SLOPE) - z_target_from_onehot(yb)) ** 2)

    @jax.jit
    def step(xb, yb, w, m, v, step_idx):
        loss, grads = jax.value_and_grad(loss_fn)(w, xb, yb)
        nm, nv, nw = [], [], []
        for wi, gi, mi, vi in zip(w, grads, m, v):
            mi_n = 0.9 * mi + 0.1 * gi
            vi_n = 0.999 * vi + 0.001 * (gi ** 2)
            mh = mi_n / (1.0 - 0.9 ** step_idx)
            vh = vi_n / (1.0 - 0.999 ** step_idx)
            nm.append(mi_n); nv.append(vi_n)
            nw.append(wi - 1e-3 * mh / (jnp.sqrt(vh) + 1e-8))
        return tuple(nw), tuple(nm), tuple(nv), loss

    nb = len(x_tr) // batch_size
    k = 0
    recs = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(x_tr))
        xs, ys = x_tr[perm], y_tr[perm]
        eloss = 0.0
        for i in range(nb):
            k += 1
            xb = jnp.array(xs[i * batch_size:(i + 1) * batch_size])
            yb = jnp.array(ys[i * batch_size:(i + 1) * batch_size])
            weights, m, v, loss = step(xb, yb, weights, m, v, k)
            eloss += float(loss)
        recs.append({"epoch": ep, "train_loss": eloss / nb, "state": weights,
                     "epoch_time": time.time() - t0, "cum_base": 0, "cum_cand": 0})
    return recs


def train_de(x_tr, y_tr, regime, drifts, epochs, batch_size, seed, init_state=None,
             weight_update="pseudoinverse", beta_schedule="scratch", key_offset=0,
             beta_base=0.04, beta_ft_base=0.02, lam_mult=1.0, init_scale=1.0, eps=1.0,
             p_top=0.30, p_mid=0.35, p_full=0.35):
    rng = np.random.default_rng(seed)
    weights = init_state if init_state is not None else init_mlp_weights(jax.random.PRNGKey(seed), scale=init_scale)
    step_fn = make_mlp_de_step(regime["bits"], regime["det_noise"], regime["lam_scale"] * lam_mult,
                               K=8, eps=eps, eta=1.0, use_de_tail=False,
                               weight_update=weight_update, orth_scale="none",
                               slope=DEFAULT_SLOPE)
    nb = len(x_tr) // batch_size
    cum_b = cum_c = 0
    recs = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        if beta_schedule == "hybrid":
            beta = max(0.015, beta_ft_base * (0.90 ** (ep - 1)))
        else:
            beta = max(0.015, beta_base * (0.90 ** (ep - 1)))
        perm = rng.permutation(len(x_tr))
        xs, ys = x_tr[perm], y_tr[perm]
        eloss = 0.0
        ec = 0
        for i in range(nb):
            xb = jnp.array(xs[i * batch_size:(i + 1) * batch_size])
            yb = jnp.array(ys[i * batch_size:(i + 1) * batch_size])
            choice = sample_subchain_choice(rng, p_top, p_mid, p_full)
            weights, loss = step_fn(xb, yb, weights, drifts,
                                    jax.random.PRNGKey(key_offset + ep * 1000 + i),
                                    choice, beta, 1.2)
            eloss += float(loss); cum_b += 1
            ec += 8 if choice == 1 else (16 if choice == 2 else 0)
            cum_c += 8 if choice == 1 else (16 if choice == 2 else 0)
        recs.append({"epoch": ep, "train_loss": eloss / nb, "state": weights,
                     "epoch_time": time.time() - t0, "cum_base": cum_b,
                     "epoch_base": nb, "cum_cand": cum_c, "epoch_cand": ec,
                     "drifts": drifts})
        drifts = thermal_drift_step(drifts, jax.random.PRNGKey(700 + ep), 0.0)
    return recs


def evaluate(method, state, x_te, y_te, drifts, regime, chunks=N_CHUNKS):
    key = jax.random.PRNGKey(EVAL_TAGS[method])
    ph, idl = [], []
    for idx, xb in enumerate(np.array_split(x_te, chunks)):
        xb_j = jnp.array(xb)
        ck = jax.random.fold_in(key, idx)
        ph.append(np.array(predict_mlp_photonic(xb_j, state, drifts, ck,
                                                regime["bits"], regime["det_noise"], DEFAULT_SLOPE)))
        idl.append(np.array(predict_mlp_ideal(xb_j, state, DEFAULT_SLOPE)))
    return (float(np.mean(np.concatenate(ph) == y_te) * 100.0),
            float(np.mean(np.concatenate(idl) == y_te) * 100.0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="42,123,777")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--regimes", default="ideal,light,typical,harsh")
    p.add_argument("--output-dir", default="results/mlp_benchmark")
    p.add_argument("--beta-base", type=float, default=0.04)
    p.add_argument("--beta-ft-base", type=float, default=0.02)
    p.add_argument("--lam-mult", type=float, default=1.0)
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--p-top", type=float, default=0.30)
    p.add_argument("--p-mid", type=float, default=0.35)
    p.add_argument("--p-full", type=float, default=0.35)
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    wanted = set(args.regimes.split(","))
    regimes = [r for r in REGIMES if r["regime"] in wanted]
    (x_tr, y_tr_oh, _), (x_te, y_te_oh, y_te_lbl) = load_mnist_flat()
    print(f"MLP 784-500-100-100-10 | MNIST train={len(x_tr)} test={len(x_te)} methods={methods}", flush=True)
    raw, curves = [], []
    t_all = time.time()
    for seed in seeds:
        offchip_cache = {}
        pretrained = {}
        for regime in regimes:
            drifts = make_mlp_drifts(jax.random.PRNGKey(100 + regime["regime_id"]),
                                     init_mlp_weights(jax.random.PRNGKey(seed)), regime["drift"])
            for method in methods:
                if method == "offchip_adam":
                    if seed not in offchip_cache:
                        offchip_cache[seed] = train_offchip(x_tr, y_tr_oh, args.epochs, args.batch_size, seed, init_scale=args.init_scale)
                    recs = offchip_cache[seed]
                    for rec in recs:
                        ap, ai = evaluate(method, rec["state"], x_te, y_te_lbl, drifts, regime)
                        curves.append({"method": method, "regime": regime["regime"], "seed": seed,
                                       "epoch": rec["epoch"], "train_loss": rec["train_loss"],
                                       "chip_acc": ap, "ideal_acc": ai,
                                       "epoch_time": rec["epoch_time"]})
                    ap, ai = evaluate(method, recs[-1]["state"], x_te, y_te_lbl, drifts, regime)
                    raw.append({"method": method, "regime": regime["regime"], "seed": seed,
                                "chip_acc": ap, "ideal_acc": ai,
                                "final_loss": recs[-1]["train_loss"],
                                "mean_epoch_time": float(np.mean([r["epoch_time"] for r in recs])),
                                "total_time": float(sum(r["epoch_time"] for r in recs)),
                                "total_base": 0, "total_cand": 0})
                    print(f"[{method} seed={seed} {regime['regime']}] chip={ap:.2f} ideal={ai:.2f}", flush=True)
                    continue
                if method == "hybrid_de":
                    if seed not in pretrained:
                        pretrained[seed] = train_offchip(x_tr, y_tr_oh, 15, args.batch_size, seed, init_scale=args.init_scale)[-1]["state"]
                    recs = train_de(x_tr, y_tr_oh, regime, drifts, 3, args.batch_size, seed,
                                    init_state=pretrained[seed], weight_update="pseudoinverse",
                                    beta_schedule="hybrid", key_offset=50000,
                                    beta_ft_base=args.beta_ft_base, lam_mult=args.lam_mult, eps=args.eps,
                                    p_top=args.p_top, p_mid=args.p_mid, p_full=args.p_full)
                elif method in ("de_pinv", "de_orth"):
                    recs = train_de(x_tr, y_tr_oh, regime, drifts, args.epochs, args.batch_size, seed,
                                    weight_update=("orthogonal" if method == "de_orth" else "pseudoinverse"),
                                    beta_base=args.beta_base, lam_mult=args.lam_mult, init_scale=args.init_scale, eps=args.eps,
                                    p_top=args.p_top, p_mid=args.p_mid, p_full=args.p_full)
                else:
                    raise ValueError(method)
                for rec in recs:
                    ap, ai = evaluate(method, rec["state"], x_te, y_te_lbl, rec["drifts"], regime)
                    curves.append({"method": method, "regime": regime["regime"], "seed": seed,
                                   "epoch": rec["epoch"], "train_loss": rec["train_loss"],
                                   "chip_acc": ap, "ideal_acc": ai,
                                   "epoch_time": rec["epoch_time"]})
                ap, ai = evaluate(method, recs[-1]["state"], x_te, y_te_lbl, drifts, regime)
                raw.append({"method": method, "regime": regime["regime"], "seed": seed,
                            "chip_acc": ap, "ideal_acc": ai,
                            "final_loss": recs[-1]["train_loss"],
                            "mean_epoch_time": float(np.mean([r["epoch_time"] for r in recs])),
                            "total_time": float(sum(r["epoch_time"] for r in recs)),
                            "total_base": recs[-1]["cum_base"], "total_cand": recs[-1]["cum_cand"]})
                print(f"[{method} seed={seed} {regime['regime']}] chip={ap:.2f} ideal={ai:.2f} "
                      f"loss={recs[-1]['train_loss']:.4f} ep={raw[-1]['mean_epoch_time']:.2f}s "
                      f"passes={recs[-1]['cum_base']}+{recs[-1]['cum_cand']}", flush=True)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    if raw:
        with (out / "mlp_raw.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(raw[0].keys())); w.writeheader(); w.writerows(raw)
    if curves:
        with (out / "mlp_curves.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(curves[0].keys())); w.writeheader(); w.writerows(curves)
    summary = []
    keys = sorted(set((r["method"], r["regime"]) for r in raw),
                  key=lambda x: (METHODS.index(x[0]), [rg["regime"] for rg in REGIMES].index(x[1])))
    for m, rg in keys:
        sub = [r for r in raw if r["method"] == m and r["regime"] == rg]
        for metric in ("chip_acc", "ideal_acc"):
            pass
        def stat(field):
            vals = np.array([float(r[field]) for r in sub])
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cm, cs = stat("chip_acc"); im, is_ = stat("ideal_acc")
        tm, ts = stat("mean_epoch_time"); lm, ls = stat("final_loss")
        summary.append({"method": m, "regime": rg, "n_seeds": len(sub),
                        "chip_acc_mean": cm, "chip_acc_std": cs,
                        "ideal_acc_mean": im, "ideal_acc_std": is_,
                        "epoch_time_mean": tm, "epoch_time_std": ts,
                        "final_loss_mean": lm, "final_loss_std": ls,
                        "base_passes": sub[0]["total_base"], "cand_passes": sub[0]["total_cand"]})
    with (out / "mlp_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    print("=== MLP summary ===", flush=True)
    for r in summary:
        print(f"{r['method']:<12} {r['regime']:<8} chip={r['chip_acc_mean']:.2f}±{r['chip_acc_std']:.2f} "
              f"ideal={r['ideal_acc_mean']:.2f} ep={r['epoch_time_mean']:.2f}s", flush=True)
    print(f"Total wall {time.time()-t_all:.1f}s; saved {out}", flush=True)


if __name__ == "__main__":
    main()
