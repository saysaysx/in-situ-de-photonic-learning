#!/usr/bin/env python3
"""Merge the CIFAR-10 and MNIST DE-DeltaY benchmark outputs and print/write
unified comparison tables (Markdown + CSV) for the article.

Usage:
    python3 scripts/build_de_tables.py \
        --cifar-dir results/de_final_cifar/results \
        --mnist-dir results/de_final_mnist/results \
        --out-dir results/de_benchmark
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METHOD_LABELS = {
    "offchip_adam": "Off-chip Adam",
    "insitu_photonic_dfa": "In-situ Photonic DFA",
    "insitu_lm_subchains": "In-situ Linear LM-ΔY",
    "de_pinv": "In-situ DE-ΔY (Pseudoinverse)",
    "de_orth": "In-situ DE-ΔY (Orthogonal / MZI)",
    "hybrid_de": "Hybrid Fine-tuning (DE-ΔY, 3 ep)",
}
REGIMES = ["ideal", "light", "typical", "harsh"]


def _read(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _pm(row, prefix="test_acc_photonic"):
    m = float(row[f"{prefix}_mean"])
    s = float(row[f"{prefix}_std"])
    return m, s, f"{m:.2f} ± {s:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cifar-dir", default="results/de_final_cifar/results")
    p.add_argument("--mnist-dir", default="results/de_final_mnist/results")
    p.add_argument("--cifar-hybrid-fix", default=None,
                   help="Optional dir with corrected 3-epoch hybrid_de results for CIFAR-10")
    p.add_argument("--mnist-hybrid-fix", default=None,
                   help="Optional dir with corrected 3-epoch hybrid_de results for MNIST")
    p.add_argument("--out-dir", default="results/de_benchmark")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_summary, all_curves, all_raw = [], [], []
    datasets = [
        ("cifar10", Path(args.cifar_dir), Path(args.cifar_hybrid_fix) if args.cifar_hybrid_fix else None),
        ("mnist", Path(args.mnist_dir), Path(args.mnist_hybrid_fix) if args.mnist_hybrid_fix else None),
    ]
    for ds, d, fix_dir in datasets:
        for name, target in (("de_benchmark_summary.csv", all_summary),
                             ("de_learning_curves.csv", all_curves),
                             ("de_benchmark_raw.csv", all_raw)):
            src = d / name
            if not src.exists():
                print(f"[warn] missing {src}")
                continue
            rows = _read(src)
            fix = (fix_dir / name) if fix_dir is not None else None
            if fix is not None and fix.exists():
                rows = [r for r in rows if r.get("method") != "hybrid_de"] + _read(fix)
                print(f"[info] {ds}: replaced hybrid_de rows with corrected 3-epoch fine-tuning from {fix}")
            target.extend(rows)

    _write(out / "unified_summary.csv", all_summary)
    _write(out / "unified_curves.csv", all_curves)
    _write(out / "unified_raw.csv", all_raw)

    # Per-dataset lookup
    lut = {}
    for r in all_summary:
        lut[(r["dataset"], r["method"], r["regime"])] = r

    lines = []
    lines.append("# Unified In-situ DE-ΔY benchmark tables\n")
    lines.append("Generated from `results/de_benchmark/unified_summary.csv` "
                 "(3 seeds [42,123,777], 15 epochs, mean ± std).\n")

    for ds_title, ds in (("CIFAR-10", "cifar10"), ("MNIST", "mnist")):
        lines.append(f"\n## {ds_title}: chip test accuracy (%)\n")
        lines.append("| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), pp |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m, label in METHOD_LABELS.items():
            cells = []
            ideal_m = harsh_m = None
            for reg in REGIMES:
                r = lut.get((ds, m, reg))
                if r is None:
                    cells.append("—")
                else:
                    mean, std, s = _pm(r)
                    cells.append(s)
                    if reg == "ideal":
                        ideal_m = mean
                    if reg == "harsh":
                        harsh_m = mean
            delta = f"{harsh_m - ideal_m:+.2f}" if (ideal_m is not None and harsh_m is not None) else "—"
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {delta} |")

        lines.append(f"\n## {ds_title}: cost in typical regime (6-bit, 12% drift, noise 0.10)\n")
        lines.append("| Method | Chip Acc, % | Ideal Acc, % | Epoch time, s | Total time, s | Base passes | Candidate passes |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m, label in METHOD_LABELS.items():
            r = lut.get((ds, m, "typical"))
            if r is None:
                continue
            chip = _pm(r)
            ideal = _pm(r, "test_acc_ideal")
            lines.append(
                f"| {label} | {chip[2]} | {ideal[2]} | "
                f"{float(r['epoch_time_sec_mean']):.2f} ± {float(r['epoch_time_sec_std']):.2f} | "
                f"{float(r['total_train_time_sec_mean']):.0f} ± {float(r['total_train_time_sec_std']):.0f} | "
                f"{float(r['chip_forward_passes_mean']):.0f} | "
                f"{float(r['candidate_forward_passes_mean']):.0f} |"
            )

    # Learning curves at selected epochs for typical regime
    curves = {}
    for r in all_curves:
        if r["regime"] != "typical":
            continue
        key = (r["dataset"], r["method"], int(r["seed"]), int(r["epoch"]))
        curves[key] = r
    for ds_title, ds in (("CIFAR-10", "cifar10"), ("MNIST", "mnist")):
        lines.append(f"\n## {ds_title}: typical-regime learning curves (chip acc %, mean ± std over 3 seeds)\n")
        lines.append("| Method | Ep. 1 | Ep. 5 | Ep. 10 | Ep. 15 | Final train loss |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m, label in METHOD_LABELS.items():
            cells = []
            for ep in (1, 5, 10, 15):
                vals = []
                for seed in (42, 123, 777):
                    r = curves.get((ds, m, seed, ep))
                    if r is not None:
                        vals.append(float(r["test_acc_photonic"]))
                if vals:
                    cells.append(f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.2f}")
                else:
                    cells.append("—")
            # final loss from summary
            r = lut.get((ds, m, "typical"))
            loss_s = f"{float(r['final_train_loss_mean']):.4f} ± {float(r['final_train_loss_std']):.4f}" if r else "—"
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {loss_s} |")

    text = "\n".join(lines) + "\n"
    (out / "unified_tables.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out / 'unified_tables.md'}")


if __name__ == "__main__":
    main()
