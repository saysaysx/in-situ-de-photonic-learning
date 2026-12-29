#!/usr/bin/env python3
"""Build Markdown tables from the noise/MZI pilot CSV artefacts."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "noise_mzi_benchmark"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    out = []
    out.append("# Noise-model and MZI phase-domain pilot tables\n")
    out.append("Generated programmatically from CSV artefacts in "
               "`results/noise_mzi_benchmark/`.\n")

    # --- realistic CNN pilot ---
    p = RES / "realistic_cnn_pilot_summary.csv"
    if p.exists():
        rows = read_csv(p)
        methods = ["offchip_adam", "ft_qat", "ft_lm", "hybrid_de", "ft_de_orth"]
        regimes = ["old_typical", "new_typical", "old_harsh", "new_harsh"]
        lut = {(r["method"], r["regime"]): r for r in rows}
        out.append("\n## Table A. CNN fine-tuning pilot: legacy Gaussian vs thermal+shot noise (MNIST subset)\n")
        out.append("| Method | " + " | ".join(regimes) + " |")
        out.append("|---|" + "---:|" * len(regimes))
        for m in methods:
            if not any((m, rg) in lut for rg in regimes):
                continue
            cells = []
            for rg in regimes:
                r = lut.get((m, rg))
                if r:
                    cells.append(f"{float(r['test_acc_chip_mean']):.2f} ± {float(r['test_acc_chip_std']):.2f}")
                else:
                    cells.append("—")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("\nCross-noise evaluation (same bit depth/drift, other detector model):\n")
        out.append("| Method | Regime | Trained chip % | Cross-noise % | Ideal % |")
        out.append("|---|---|---:|---:|---:|")
        for m in methods:
            for rg in regimes:
                r = lut.get((m, rg))
                if r:
                    out.append(f"| {m} | {rg} | {float(r['test_acc_chip_mean']):.2f} ± "
                               f"{float(r['test_acc_chip_std']):.2f} | "
                               f"{float(r['test_acc_cross_noise_mean']):.2f} ± "
                               f"{float(r['test_acc_cross_noise_std']):.2f} | "
                               f"{float(r['test_acc_ideal_mean']):.2f} |")
        out.append("")

    # --- activation noise stats ---
    p = RES / "noise_activation_stats.csv"
    if p.exists():
        rows = read_csv(p)
        out.append("\n## Table B. Heteroscedastic detector noise across CNN layers (typical chip)\n")
        out.append("| Layer | mean |z| | p50 |z| | p90 |z| | p99 |z| | Legacy σ | New mean σ | New p10–p90 σ |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            out.append(f"| {r['layer']} | {float(r['mean_abs_z']):.3f} | {float(r['p50_abs_z']):.3f} | "
                       f"{float(r['p90_abs_z']):.3f} | {float(r['p99_abs_z']):.3f} | "
                       f"{float(r['legacy_sigma']):.3f} | {float(r['new_mean_sigma']):.3f} | "
                       f"{float(r['new_p10_sigma']):.3f}–{float(r['new_p90_sigma']):.3f} |")
        out.append("")

    # --- MZI pilot ---
    p = RES / "mzi_pilot_summary.csv"
    if p.exists():
        rows = read_csv(p)
        regimes = ["ideal", "typical", "harsh"]
        methods = ["w_adam_ideal", "w_qat", "mzi_posthoc", "mzi_qat"]
        lut = {(r["method"], r["regime"]): r for r in rows}
        out.append("\n## Table C. MZI phase-domain pilot (8×8 MNIST MLP, 2 seeds)\n")
        out.append("| Method | " + " | ".join(regimes) + " |")
        out.append("|---|" + "---:|" * len(regimes))
        for m in methods:
            if not any((m, rg) in lut for rg in regimes):
                continue
            cells = []
            for rg in regimes:
                r = lut.get((m, rg))
                if r:
                    cells.append(f"{float(r['test_acc_chip_mean']):.2f} ± {float(r['test_acc_chip_std']):.2f}")
                else:
                    cells.append("—")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("")

    # --- phase sensitivity ---
    p = RES / "phase_sensitivity.csv"
    if p.exists():
        rows = read_csv(p)
        out.append("\n## Table D. Phase-shifter quantisation and thermal-phase-noise sensitivity\n")
        for sweep in ("phase_bits", "phase_noise"):
            out.append(f"\n### {sweep}\n")
            out.append("| Method | Regime | Parameter | Chip accuracy % |")
            out.append("|---|---|---:|---:|")
            for r in rows:
                if r["sweep"] != sweep:
                    continue
                val = r["phase_bits"] if sweep == "phase_bits" else r["phase_noise_std"]
                out.append(f"| {r['method']} | {r['regime']} | {val} | {float(r['test_acc_chip']):.2f} |")
        out.append("")


    out.append("\n## Table E. Phase-parameter budgets for Reck embedding vs rectangular CG mesh\n")
    out.append("| Layer | Shape (D×C) | Dense weights DC | Reck phases (M4) | Reck/DC | Rectangular CG phases |")
    out.append("|---|---|---:|---:|---:|---:|")
    for name, D, C in [("CNN W1", 28, 32), ("CNN W2", 289, 64), ("CNN W3", 577, 128),
                       ("CNN readout", 2049, 10), ("MLP L1", 64, 32), ("MLP L2", 32, 16)]:
        d, c = max(D, C), min(D, C)
        w = d * c
        reck = d * (d - 1) // 2 + c * (c - 1) // 2 + c
        out.append(f"| {name} | {d}×{c} | {w} | {reck} | {reck / w:.2f}× | {w} |")
    out.append("")

    # --- mesh diagnostics ---
    p = RES / "mzi_mesh_diagnostics.csv"
    if p.exists():
        rows = read_csv(p)
        out.append("\n## Table F. Reck mesh matrix error vs phase quantisation and thermal noise\n")
        out.append("| n modes | phase bits | thermal σφ (rad) | rel. matrix error | orthogonality error |")
        out.append("|---:|---:|---:|---:|---:|")
        for r in rows:
            out.append(f"| {r['n_modes']} | {r['phase_bits']} | {float(r['phase_noise_std']):.3f} | "
                       f"{float(r['rel_matrix_error']):.4f} | {float(r['orthogonality_error']):.2e} |")
        out.append("")

    (RES / "noise_mzi_tables.md").write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {RES / 'noise_mzi_tables.md'}")


if __name__ == "__main__":
    main()
