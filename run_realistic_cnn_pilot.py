#!/usr/bin/env python3
"""Realistic thermal+shot noise vs legacy Gaussian noise on the 3-layer
photonic CNN for fine-tuning methods.

The script supports both the reduced-budget pilot protocol from the v1.1.0
release and a full GPU protocol (full train/test sets, 3 seeds, 15 pretraining
epochs, 3 fine-tuning epochs, all batches):
  * `--dataset mnist|cifar10`; `--train-size 0 --test-size 0` uses the full
    training/test split (50000/10000 for CIFAR-10, 60000/10000 for MNIST);
  * regimes: old_typical/new_typical (6-bit, 12% drift) and old_harsh/new_harsh
    (5-bit, 18% drift), where old uses homoscedastic Gaussian det_noise and new
    uses thermal + signal-dependent shot detector noise;
  * methods: Off-chip Adam (no fine-tune), LM-DeltaY, Hybrid DE-DeltaY (Pinv),
    DE-DeltaY Orthogonal/MZI, QAT/Noise-aware Adam;
  * each trained state is also cross-evaluated on the other detector model
    with the same bit depth / drift to quantify noise-model mismatch.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import numpy as np
import jax

import run_de_benchmark as rb
from src.data import load_dataset
from src.model import DEFAULT_SLOPE
from src.photonic_hw import make_drifts
from src.model import init_weights, im2col
from src.photonic_hw import quantize_weights
from src.photonic_noise import realistic_regime_dicts, make_noise_cfg

OLD_REGIMES = {
    "old_typical": {"regime": "old_typical", "base": "typical", "regime_id": 2,
                    "bits": 6, "drift": 0.12, "det_noise": 0.10, "lam_scale": 8.0},
    "old_harsh": {"regime": "old_harsh", "base": "harsh", "regime_id": 3,
                  "bits": 5, "drift": 0.18, "det_noise": 0.15, "lam_scale": 15.0},
}


def build_regimes():
    realistic = {r["regime"]: r for r in realistic_regime_dicts(["typical", "harsh"])}
    out = []
    for name, r in OLD_REGIMES.items():
        r = dict(r)
        out.append(r)
        base = r["base"]
        new = dict(realistic[base])
        new["regime"] = "new_" + base
        new["base"] = base
        out.append(new)
    return out


def alt_regime(regime):
    """Same bits/drift, opposite detector noise model."""
    base = regime["base"]
    if regime.get("noise_cfg") is not None:
        old = dict(OLD_REGIMES["old_" + base])
        return old
    new = [r for r in build_regimes() if r["regime"] == "new_" + base][0]
    return dict(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"])
    ap.add_argument("--seeds", type=str, default="42,123")
    ap.add_argument("--pretrain-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-batches", type=int, default=12)
    ap.add_argument("--train-size", type=int, default=3072,
                    help="<=0 uses the full training split")
    ap.add_argument("--test-size", type=int, default=2000,
                    help="<=0 uses the full test split")
    ap.add_argument("--methods", type=str, default="offchip_adam,ft_qat,ft_lm,hybrid_de,ft_de_orth")
    ap.add_argument("--regimes", type=str, default="old_typical,new_typical,old_harsh,new_harsh")
    ap.add_argument("--output-dir", type=str, default="results/noise_mzi_benchmark")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (x_train, y_train_oh, y_train_lbl), (x_test, y_test_oh, y_test_lbl) = load_dataset(args.dataset)
    n_train_total, n_test_total = len(x_train), len(x_test)
    if args.train_size > 0:
        x_train, y_train_oh = x_train[:args.train_size], y_train_oh[:args.train_size]
    if args.test_size > 0:
        x_test, y_test_lbl = x_test[:args.test_size], y_test_lbl[:args.test_size]
    dataset_tag = args.dataset if (len(x_train) == n_train_total and len(x_test) == n_test_total) else f"{args.dataset}_subset"
    print(f"{dataset_tag}: train={len(x_train)} test={len(x_test)}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    all_regimes = build_regimes()
    regimes = [r for r in all_regimes if r["regime"] in args.regimes.split(",")]
    cfg = dict(rb.DE_DEFAULT)
    cfg["hybrid_epochs"] = args.ft_epochs
    cfg["hybrid_source_epochs"] = args.pretrain_epochs

    rows = []
    curves = []
    t_all = time.time()
    for seed in seeds:
        print(f"\n[seed={seed}] Off-chip Adam pretraining ({args.pretrain_epochs} epochs) ...", flush=True)
        t0 = time.time()
        pre_recs = rb.train_offchip_adam(
            x_train, y_train_oh, args.pretrain_epochs, args.batch_size, seed,
            max_batches=args.max_batches)
        init_state = pre_recs[-1]["state"]
        print(f"  pretrain done loss={pre_recs[-1]['train_loss']:.4f} t={time.time()-t0:.1f}s", flush=True)

        for regime in regimes:
            drifts = make_drifts(jax.random.PRNGKey(100 + regime["regime_id"]),
                                 init_weights(jax.random.PRNGKey(seed)), regime["drift"])
            for method in methods:
                print(f"\n[seed={seed} | {regime['regime']} | {method}]", flush=True)
                t0 = time.time()
                if method == "offchip_adam":
                    recs = [dict(r) for r in pre_recs]
                    final_state = init_state
                elif method == "ft_qat":
                    recs = rb.train_ft_qat(
                        x_train, y_train_oh, regime, drifts, init_state, args.batch_size, seed,
                        max_batches=args.max_batches, lr=float(cfg["ft_qat_lr"]), de_cfg=cfg)
                    final_state = recs[-1]["state"]
                elif method == "ft_lm":
                    recs = rb.train_insitu_lm(
                        x_train, y_train_oh, regime, drifts, args.ft_epochs,
                        args.batch_size, seed, max_batches=args.max_batches,
                        init_state=init_state,
                        beta_base=float(cfg["hybrid_beta_base"]),
                        beta_decay=float(cfg["hybrid_beta_decay"]),
                        beta_min=float(cfg["hybrid_beta_min"]), key_offset=40000)
                    final_state = recs[-1]["state"]
                elif method in ("hybrid_de", "ft_de_orth"):
                    recs = rb.train_ft_de(
                        x_train, y_train_oh, regime, drifts, init_state, args.batch_size, seed,
                        de_cfg=cfg,
                        weight_update=("pseudoinverse" if method == "hybrid_de" else "orthogonal"),
                        max_batches=args.max_batches)
                    final_state = recs[-1]["state"]
                else:
                    raise ValueError(method)

                if method != "offchip_adam":
                    acc_ph, acc_id = rb.evaluate_state(
                        method, final_state, x_test, y_test_lbl, drifts, regime,
                        eval_chunks=8)
                    for rec in recs:
                        curves.append({
                            "seed": seed, "regime": regime["regime"], "method": method,
                            "epoch": rec["epoch"], "train_loss": rec["train_loss"],
                            "epoch_time_sec": rec["epoch_time_sec"],
                        })
                else:
                    acc_ph, acc_id = rb.evaluate_state(
                        "offchip_adam", final_state, x_test, y_test_lbl, drifts, regime,
                        eval_chunks=8)

                # cross-evaluate on the other detector noise model
                alt = alt_regime(regime)
                acc_cross, _ = rb.evaluate_state(
                    method, final_state, x_test, y_test_lbl, drifts, alt, eval_chunks=8)

                rows.append({
                    "seed": seed, "regime": regime["regime"], "base_regime": regime["base"],
                    "noise_model": ("thermal_shot" if regime.get("noise_cfg") is not None else "gaussian"),
                    "method": method, "bits": regime["bits"],
                    "drift_pct": int(round(regime["drift"] * 100)),
                    "test_acc_chip": acc_ph, "test_acc_cross_noise": acc_cross,
                    "test_acc_ideal": acc_id,
                    "final_train_loss": recs[-1]["train_loss"],
                    "wall_sec": time.time() - t0,
                })
                print(f"  -> chip={acc_ph:.2f}% cross={acc_cross:.2f}% ideal={acc_id:.2f}% "
                      f"t={time.time()-t0:.1f}s", flush=True)

    raw_fields = list(rows[0].keys())
    with open(out_dir / "realistic_cnn_pilot_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader(); w.writerows(rows)
    curve_fields = ["seed", "regime", "method", "epoch", "train_loss", "epoch_time_sec"]
    with open(out_dir / "realistic_cnn_pilot_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=curve_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(curves)

    # summary per (method, regime)
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["regime"]), []).append(r)
    summary = []
    for (method, reg), g in groups.items():
        def stat(key):
            vals = np.array([float(x[key]) for x in g])
            return float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
        m1, s1 = stat("test_acc_chip"); m2, s2 = stat("test_acc_cross_noise")
        m3, s3 = stat("test_acc_ideal")
        summary.append({
            "dataset": dataset_tag, "method": method, "regime": reg,
            "noise_model": g[0]["noise_model"], "base_regime": g[0]["base_regime"],
            "n_seeds": len(g), "test_acc_chip_mean": m1, "test_acc_chip_std": s1,
            "test_acc_cross_noise_mean": m2, "test_acc_cross_noise_std": s2,
            "test_acc_ideal_mean": m3, "test_acc_ideal_std": s3,
            "final_train_loss_mean": float(np.mean([x["final_train_loss"] for x in g])),
        })
    sf = ["dataset", "method", "regime", "noise_model", "base_regime", "n_seeds",
          "test_acc_chip_mean", "test_acc_chip_std", "test_acc_cross_noise_mean",
          "test_acc_cross_noise_std", "test_acc_ideal_mean", "test_acc_ideal_std",
          "final_train_loss_mean"]
    with open(out_dir / "realistic_cnn_pilot_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sf, extrasaction="ignore")
        w.writeheader(); w.writerows(summary)

    # ---- noise-model activation statistics on a typical chip -------------
    # Pre-activation amplitudes |z| on the test subset for quantized+drifted
    # weights; compare legacy constant sigma with heteroscedastic new noise.
    stats_rows = []
    regime_typ = [r for r in all_regimes if r["regime"] == "new_typical"][0]
    drifts = make_drifts(jax.random.PRNGKey(102), init_weights(jax.random.PRNGKey(seeds[0])),
                         regime_typ["drift"])
    w1, w2, w3, w_out = init_state
    d1, d2, d3 = drifts
    xb = jax.numpy.asarray(x_test[:512])
    y1 = jax.nn.leaky_relu((im2col(xb) @ (quantize_weights(w1, bits=6) * d1)).reshape(-1, 16, 16, 32), DEFAULT_SLOPE)
    y2 = jax.nn.leaky_relu((im2col(y1) @ (quantize_weights(w2, bits=6) * d2)).reshape(-1, 8, 8, 64), DEFAULT_SLOPE)
    z3 = im2col(y2) @ (quantize_weights(w3, bits=6) * d3)
    for li, z in enumerate([im2col(xb) @ (quantize_weights(w1, bits=6) * d1),
                            im2col(y1) @ (quantize_weights(w2, bits=6) * d2), z3], start=1):
        za = np.abs(np.asarray(z))
        cfg = make_noise_cfg(regime_typ)
        eff = np.sqrt(cfg[0] ** 2 + cfg[1] ** 2 * (cfg[2] + cfg[3] * za))
        stats_rows.append({
            "layer": li, "mean_abs_z": float(za.mean()),
            "p50_abs_z": float(np.percentile(za, 50)),
            "p90_abs_z": float(np.percentile(za, 90)),
            "p99_abs_z": float(np.percentile(za, 99)),
            "legacy_sigma": regime_typ["det_noise"],
            "new_mean_sigma": float(eff.mean()),
            "new_p10_sigma": float(np.percentile(eff, 10)),
            "new_p90_sigma": float(np.percentile(eff, 90)),
            "new_p99_sigma": float(np.percentile(eff, 99)),
        })
    with open(out_dir / "noise_activation_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        w.writeheader(); w.writerows(stats_rows)

    print("\n=== Realistic CNN summary ===")
    for r in summary:
        print(f"{r['method']:<14} {r['regime']:<12} chip={r['test_acc_chip_mean']:.2f}±"
              f"{r['test_acc_chip_std']:.2f} cross={r['test_acc_cross_noise_mean']:.2f} "
              f"ideal={r['test_acc_ideal_mean']:.2f}")
    print(f"Total wall: {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
