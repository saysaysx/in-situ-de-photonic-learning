#!/usr/bin/env python3
"""Generate 300-DPI figures for the realistic noise + MZI phase-domain study."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.photonic_noise import realistic_regime_dicts, make_noise_cfg, effective_noise_std

ROOT = Path(__file__).resolve().parent
RES = Path(os.environ.get("NOISE_MZI_DIR", ROOT / "results" / "noise_mzi_benchmark"))
if not RES.is_absolute():
    RES = ROOT / RES
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_noise_model():
    z = np.linspace(0, 5, 300)
    regimes = {r["regime"]: r for r in realistic_regime_dicts()}
    stats_files = [("MNIST", RES / "noise_activation_stats_mnist.csv"),
                   ("CIFAR-10", RES / "noise_activation_stats_cifar.csv")]
    existing = [(lbl, p) for lbl, p in stats_files if p.exists()]
    if not existing and (RES / "noise_activation_stats.csv").exists():
        existing = [("MNIST subset", RES / "noise_activation_stats.csv")]
    ncols = 1 + max(1, len(existing))
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.2), squeeze=False)
    axes = axes[0]
    ax = axes[0]
    for name, color in (("light", "tab:green"), ("typical", "tab:orange"), ("harsh", "tab:red")):
        r = regimes[name]
        sig = np.asarray(effective_noise_std(z, make_noise_cfg(r)))
        ax.plot(z, sig, color=color, label=f"{name}: thermal={r['thermal_std']}, shot={r['shot_coeff']}")
        ax.axhline(r["det_noise"], color=color, ls="--", lw=1.2, alpha=0.7,
                   label=f"legacy {name} σ={r['det_noise']:.2f}")
    ax.set_xlabel("|pre-activation z| (optical power units, p_scale=1)")
    ax.set_ylabel("RMS detector noise σ(z)")
    ax.set_title("Thermal + shot noise vs legacy Gaussian")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    for j, (ds_label, p) in enumerate(existing or [(None, None)], start=1):
        ax = axes[j]
        if p is not None:
            rows = read_csv(p)
            layers = [f"L{r['layer']}" for r in rows]
            x = np.arange(len(layers))
            legacy = [float(r["legacy_sigma"]) for r in rows]
            mean = [float(r["new_mean_sigma"]) for r in rows]
            p10 = [float(r["new_p10_sigma"]) for r in rows]
            p90 = [float(r["new_p90_sigma"]) for r in rows]
            ax.bar(x - 0.18, legacy, width=0.34, label="legacy σ (constant)", color="gray", alpha=0.7)
            ax.bar(x + 0.18, mean, width=0.34, label="new mean σ(z)", color="tab:blue", alpha=0.8)
            ax.errorbar(x + 0.18, mean, yerr=[np.array(mean) - np.array(p10), np.array(p90) - np.array(mean)],
                        fmt="none", ecolor="black", capsize=4, lw=1.2, label="new p10–p90")
            ax.set_xticks(x); ax.set_xticklabels(layers)
            ax.set_ylabel("Detector noise σ")
            ax.set_title(f"Activation-dependent noise across CNN layers — {ds_label} (typical)")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG / "fig_noise1_model.png", dpi=300)
    plt.close(fig)


def plot_cnn_pilot():
    p = RES / "realistic_cnn_gpu_summary.csv"
    if not p.exists():
        p = RES / "realistic_cnn_pilot_summary.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    datasets = []
    for r in rows:
        d = r.get("dataset", "mnist_subset")
        if d not in datasets:
            datasets.append(d)
    methods = [m for m in ["offchip_adam", "ft_qat", "ft_lm", "hybrid_de", "ft_de_orth"]
               if any(r["method"] == m for r in rows)]
    labels = {"offchip_adam": "Off-chip Adam", "ft_qat": "QAT", "ft_lm": "LM-ΔY",
              "hybrid_de": "Hybrid DE-Pinv", "ft_de_orth": "DE-Orth/MZI"}
    ds_labels = {"mnist": "MNIST", "cifar10": "CIFAR-10",
                 "mnist_subset": "MNIST subset"}
    if len(datasets) > 1:
        fig, axes = plt.subplots(len(datasets), 2, figsize=(11, 3.8 * len(datasets)),
                                 squeeze=False)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), squeeze=False)
        datasets = [None]
    for i, ds in enumerate(datasets):
        for j, (base, title) in enumerate((("typical", "Typical (6-bit, 12% drift)"),
                                           ("harsh", "Harsh (5-bit, 18% drift)"))):
            ax = axes[i, j]
            x = np.arange(len(methods))
            w = 0.36
            old = []; new = []; old_s = []; new_s = []
            for m in methods:
                def sel(regime):
                    cands = [r for r in rows if r["method"] == m and r["regime"] == regime]
                    if ds is not None:
                        cands = [r for r in cands if r.get("dataset", "mnist_subset") == ds]
                    return cands[0] if cands else None
                ro = sel("old_" + base)
                rn = sel("new_" + base)
                old.append(float(ro["test_acc_chip_mean"]) if ro else np.nan)
                old_s.append(float(ro["test_acc_chip_std"]) if ro else 0.0)
                new.append(float(rn["test_acc_chip_mean"]) if rn else np.nan)
                new_s.append(float(rn["test_acc_chip_std"]) if rn else 0.0)
            ax.bar(x - w / 2, old, w, yerr=old_s, capsize=3, label="legacy Gaussian", color="tab:gray")
            ax.bar(x + w / 2, new, w, yerr=new_s, capsize=3, label="thermal+shot", color="tab:blue")
            ax.set_xticks(x); ax.set_xticklabels([labels.get(m, m) for m in methods], rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Chip test accuracy, %")
            ds_pref = ds_labels.get(ds, ds) + ": " if ds else ""
            ax.set_title(ds_pref + title)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "fig_noise2_cnn_pilot.png", dpi=300)
    plt.close(fig)


def plot_mzi_pilot():
    p = RES / "mzi_pilot_summary.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    methods = [m for m in ["w_adam_ideal", "w_qat", "mzi_posthoc", "mzi_qat"]
               if any(r["method"] == m for r in rows)]
    labels = {"w_adam_ideal": "Dense ideal", "w_qat": "Dense QAT", "mzi_posthoc": "Post-hoc MZI SVD",
              "mzi_qat": "Phase QAT (MZI)"}
    regimes = [r for r in ["ideal", "typical", "harsh"] if any(x["regime"] == r for x in rows)]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(regimes)); w = 0.8 / max(1, len(methods))
    colors = ["tab:gray", "tab:blue", "tab:orange", "tab:green"]
    for j, m in enumerate(methods):
        vals = []
        for rg in regimes:
            rr = [r for r in rows if r["method"] == m and r["regime"] == rg]
            vals.append(float(rr[0]["test_acc_chip_mean"]) if rr else np.nan)
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, vals, w, label=labels.get(m, m), color=colors[j % len(colors)])
    ax.set_xticks(x); ax.set_xticklabels(regimes)
    ax.set_ylabel("Chip test accuracy, %")
    ax.set_title("Direct MZI phase training vs dense-weight QAT (8×8 MNIST MLP)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "fig_mzi1_pilot.png", dpi=300)
    plt.close(fig)

    p = RES / "phase_sensitivity.csv"
    if not p.exists():
        return
    srows = read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for regime, marker in (("typical", "o"), ("harsh", "s")):
        for method, ls in (("mzi_qat", "-"), ("mzi_posthoc", "--")):
            pts = sorted([r for r in srows if r["sweep"] == "phase_bits" and
                          r["regime"] == regime and r["method"] == method],
                         key=lambda r: float(r["phase_bits"]))
            if pts:
                axes[0].plot([float(r["phase_bits"]) for r in pts],
                             [float(r["test_acc_chip"]) for r in pts],
                             ls=ls, marker=marker, label=f"{method} / {regime}")
            pts2 = sorted([r for r in srows if r["sweep"] == "phase_noise" and
                           r["regime"] == regime and r["method"] == method],
                          key=lambda r: float(r["phase_noise_std"]))
            if pts2:
                axes[1].plot([float(r["phase_noise_std"]) for r in pts2],
                             [float(r["test_acc_chip"]) for r in pts2],
                             ls=ls, marker=marker, label=f"{method} / {regime}")
    axes[0].set_xlabel("Phase DAC bits"); axes[0].set_ylabel("Chip accuracy, %")
    axes[0].set_title("Phase quantisation sensitivity"); axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Thermal phase error σφ, rad"); axes[1].set_ylabel("Chip accuracy, %")
    axes[1].set_title("Thermal phase-noise sensitivity"); axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(FIG / "fig_mzi2_sensitivity.png", dpi=300)
    plt.close(fig)


def plot_mesh_diagnostics():
    p = RES / "mzi_mesh_diagnostics.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for n in sorted(set(int(r["n_modes"]) for r in rows)):
        for pn, ls in ((0.0, "-"), (0.02, "--"), (0.05, ":")):
            pts = sorted([r for r in rows if int(r["n_modes"]) == n and
                          abs(float(r["phase_noise_std"]) - pn) < 1e-9],
                         key=lambda r: float(r["phase_bits"]))
            if pts:
                ax.plot([float(r["phase_bits"]) for r in pts],
                        [float(r["rel_matrix_error"]) for r in pts],
                        ls=ls, marker="o", label=f"n={n}, σφ={pn}")
    ax.set_xlabel("Phase DAC bits"); ax.set_ylabel("Relative Frobenius matrix error")
    ax.set_title("Reck mesh: phase quantisation/noise rotates the unitary\n(orthogonality remains exact)")
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(FIG / "fig_mzi3_mesh_error.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_noise_model()
    plot_cnn_pilot()
    plot_mzi_pilot()
    plot_mesh_diagnostics()
    print("Figures written to", FIG)
