#!/usr/bin/env python3
"""Compile the GPU hyperparameter-tuning sweeps into a Markdown table.

The sweeps were run with seed 42 on CIFAR-10, typical regime (or typical+harsh
for the hybrid-beta sweep).  They are preliminary single-seed tuning runs; the
article's main results use 3 seeds.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

RUNS = [
    ("results/de_tune_pinv1/results/de_tune_summary.csv",
     "DE-ΔY Pseudoinverse: population scale / mode / selection / mixing (3 epochs)"),
    ("results/de_tune_pinv2/results/de_tune_summary.csv",
     "DE-ΔY Pseudoinverse: ε and DE-difference tail (15 epochs)"),
    ("results/de_tune_pinv3/results/de_tune_summary.csv",
     "DE-ΔY Pseudoinverse: Ridge step β and mixing (15 epochs)"),
    ("results/de_tune_orth1/results/de_tune_summary.csv",
     "DE-ΔY Orthogonal/MZI: Procrustes scaling and orth_top (15 epochs)"),
    ("results/de_tune_hybrid1/results/de_tune_summary.csv",
     "Hybrid fine-tuning: β₀ on typical and harsh (3 fine-tuning epochs)"),
]


def main():
    lines = ["# GPU hyperparameter tuning (CIFAR-10, seed 42, preliminary)\n"]
    for path, title in RUNS:
        p = Path(path)
        if not p.exists():
            continue
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        lines.append(f"\n## {title}\n")
        lines.append("| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |")
        lines.append("|---:|---|---|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['config_id']} | {r['regime']} | `{r['config']}` | "
                f"{float(r['final_acc_chip']):.2f} | {float(r['final_acc_ideal']):.2f} | "
                f"{float(r['mean_epoch_time']):.2f} | {float(r['wall']):.1f} |"
            )
    out = Path("results/de_benchmark/hyperparam_tuning.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("saved", out)


if __name__ == "__main__":
    main()
