#!/usr/bin/env python3
"""Figures for the In-situ DE-DeltaY article (300 DPI).

Inputs:
    results/de_benchmark/unified_summary.csv
    results/de_benchmark/unified_curves.csv
Outputs (results/figures/):
    fig_de1_robustness.png
    fig_de2_lm_vs_de.png
    fig_de3_cost.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_ORDER = [
    "offchip_adam",
    "insitu_photonic_dfa",
    "insitu_lm_subchains",
    "de_pinv",
    "de_orth",
    "hybrid_de",
]
LABELS = {
    "offchip_adam": "Off-chip Adam",
    "insitu_photonic_dfa": "In-situ Photonic DFA",
    "insitu_lm_subchains": "In-situ Linear LM-ΔY",
    "de_pinv": "In-situ DE-ΔY (PInv)",
    "de_orth": "In-situ DE-ΔY (Orth./MZI)",
    "hybrid_de": "Hybrid Fine-tuning",
}
COLORS = {
    "offchip_adam": "#7f7f7f",
    "insitu_photonic_dfa": "#2ca02c",
    "insitu_lm_subchains": "#1f77b4",
    "de_pinv": "#d62728",
    "de_orth": "#ff7f0e",
    "hybrid_de": "#9467bd",
}
MARKERS = {
    "offchip_adam": "o",
    "insitu_photonic_dfa": "s",
    "insitu_lm_subchains": "^",
    "de_pinv": "D",
    "de_orth": "v",
    "hybrid_de": "P",
}
REGIMES = ["ideal", "light", "typical", "harsh"]
REGIME_LABELS = ["Ideal\n32b/0%", "Light\n8b/5%", "Typical\n6b/12%", "Harsh\n5b/18%"]


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _summary_lut(rows):
    lut = {}
    for r in rows:
        lut[(r["dataset"], r["method"], r["regime"])] = r
    return lut


def fig_robustness(rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=False)
    for ax, (ds, title) in zip(axes, [("cifar10", "CIFAR-10"), ("mnist", "MNIST")]):
        x = np.arange(len(REGIMES))
        for m in METHOD_ORDER:
            means, stds = [], []
            for reg in REGIMES:
                r = next((r for r in rows if r["dataset"] == ds and r["method"] == m and r["regime"] == reg), None)
                if r is None:
                    means.append(np.nan); stds.append(0.0)
                else:
                    means.append(float(r["test_acc_photonic_mean"]))
                    stds.append(float(r["test_acc_photonic_std"]))
            ax.errorbar(x, means, yerr=stds, marker=MARKERS[m], color=COLORS[m],
                        label=LABELS[m], capsize=3, linewidth=1.8, markersize=6)
        ax.set_xticks(x)
        ax.set_xticklabels(REGIME_LABELS, fontsize=9)
        ax.set_title(f"{title}: test accuracy on photonic chip", fontsize=11)
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3, linestyle="--")
        if ds == "cifar10":
            ax.set_ylim(10, 70)
        else:
            ax.set_ylim(30, 101)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path = out_dir / "fig_de1_robustness.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


def fig_lm_vs_de(summary_rows, curve_rows, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    # Top row: typical-regime convergence curves
    for j, (ds, title) in enumerate([("cifar10", "CIFAR-10"), ("mnist", "MNIST")]):
        ax = axes[0, j]
        for m in ["insitu_lm_subchains", "de_pinv", "de_orth"]:
            vals = {}
            for r in curve_rows:
                if r["dataset"] == ds and r["method"] == m and r["regime"] == "typical":
                    vals.setdefault(int(r["epoch"]), []).append(float(r["test_acc_photonic"]))
            if not vals:
                continue
            eps = sorted(vals)
            mean = np.array([np.mean(vals[e]) for e in eps])
            std = np.array([np.std(vals[e], ddof=1) if len(vals[e]) > 1 else 0.0 for e in eps])
            ax.plot(eps, mean, color=COLORS[m], label=LABELS[m], linewidth=1.8)
            ax.fill_between(eps, mean - std, mean + std, color=COLORS[m], alpha=0.18)
        ax.set_title(f"{title}: convergence on typical chip (6-bit, 12%)", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test accuracy on chip (%)")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, frameon=False, loc="lower right")

    # Bottom row: DE - LM gain per regime (paired seeds)
    for j, (ds, title) in enumerate([("cifar10", "CIFAR-10"), ("mnist", "MNIST")]):
        ax = axes[1, j]
        x = np.arange(len(REGIMES))
        width = 0.36
        all_means = {}
        for k, m in enumerate(["de_pinv", "de_orth"]):
            diffs = []
            for reg in REGIMES:
                vals_lm, vals_de = [], []
                for r in summary_rows:
                    if r["dataset"] == ds and r["regime"] == reg and r["method"] == "insitu_lm_subchains":
                        vals_lm.append(float(r["test_acc_photonic_mean"]))
                    if r["dataset"] == ds and r["regime"] == reg and r["method"] == m:
                        vals_de.append(float(r["test_acc_photonic_mean"]))
                diffs.append(vals_de[0] - vals_lm[0] if (vals_de and vals_lm) else 0.0)
            all_means[m] = diffs
            ax.bar(x + (k - 0.5) * width, diffs, width, color=COLORS[m], alpha=0.85,
                   label=LABELS[m])
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(REGIMES)
        ax.set_title(f"{title}: Δ accuracy relative to In-situ Linear LM-ΔY", fontsize=11)
        ax.set_ylabel("Δ test accuracy, pp")
        ax.grid(alpha=0.3, axis="y", linestyle="--")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = out_dir / "fig_de2_lm_vs_de.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


def fig_cost(rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax, (ds, title) in zip(axes, [("cifar10", "CIFAR-10"), ("mnist", "MNIST")]):
        methods = [m for m in METHOD_ORDER
                   if any(r["dataset"] == ds and r["method"] == m and r["regime"] == "typical" for r in rows)]
        accs, times, cands = [], [], []
        for m in methods:
            r = next(r for r in rows if r["dataset"] == ds and r["method"] == m and r["regime"] == "typical")
            accs.append(float(r["test_acc_photonic_mean"]))
            times.append(float(r["epoch_time_sec_mean"]))
            cands.append(float(r.get("candidate_forward_passes_mean", 0.0)))
        y = np.arange(len(methods))
        ax.barh(y, times, color=[COLORS[m] for m in methods], alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[m] for m in methods], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Mean epoch time (s)")
        ax.set_title(f"{title}: cost on typical chip", fontsize=11)
        for i, (t, a, c) in enumerate(zip(times, accs, cands)):
            txt = f"{t:.2f}s | {a:.1f}%"
            if c > 0:
                txt += f" | {c:.0f} cand. passes"
            ax.text(t + 0.02 * max(times), i, txt, va="center", fontsize=7.5)
        ax.set_xlim(0, max(times) * 1.85)
        ax.grid(alpha=0.3, axis="x", linestyle="--")
    fig.tight_layout()
    path = out_dir / "fig_de3_cost.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="results/de_benchmark/unified_summary.csv")
    p.add_argument("--curves", default="results/de_benchmark/unified_curves.csv")
    p.add_argument("--out-dir", default="results/figures")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read(Path(args.summary))
    curves = _read(Path(args.curves))
    fig_robustness(rows, out_dir)
    fig_lm_vs_de(rows, curves, out_dir)
    fig_cost(rows, out_dir)


if __name__ == "__main__":
    main()
