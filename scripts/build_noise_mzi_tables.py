#!/usr/bin/env python3
"""Build Markdown tables from the noise/MZI CSV artefacts.

Supports both the v1.1.0 reduced CPU pilot (single MNIST subset file) and the
full GPU runs stored as dataset-specific files in
``results/noise_mzi_benchmark/``.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "noise_mzi_benchmark"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_cnn_summary():
    rows = []
    sources = [
        ("mnist", RES / "realistic_cnn_gpu_mnist_summary.csv"),
        ("cifar10", RES / "realistic_cnn_gpu_cifar_summary.csv"),
    ]
    found = []
    for ds, p in sources:
        if p.exists():
            for r in read_csv(p):
                r = dict(r)
                r.setdefault("dataset", ds)
                rows.append(r)
            found.append(ds)
    if found:
        return rows, found
    p = RES / "realistic_cnn_pilot_summary.csv"
    if p.exists():
        rows = read_csv(p)
        return rows, list(dict.fromkeys(r.get("dataset", "mnist_subset") for r in rows))
    return [], []


def _fmt_ms(mean, std, nd=2):
    return f"{float(mean):.{nd}f} ± {float(std):.{nd}f}"


def main():
    out = []
    out.append("# Noise-model and MZI phase-domain tables\n")
    out.append("Generated programmatically from CSV artefacts in "
               "`results/noise_mzi_benchmark/` (GPU runs; reduced CPU pilot is "
               "archived in `results/noise_mzi_benchmark_cpu_pilot/`).\n")

    # --- realistic CNN old vs new noise ---
    rows, datasets = _load_cnn_summary()
    if rows:
        methods = ["offchip_adam", "ft_qat", "ft_lm", "hybrid_de", "ft_de_orth"]
        regimes = ["old_typical", "new_typical", "old_harsh", "new_harsh"]
        lut = {(r.get("dataset", ""), r["method"], r["regime"]): r for r in rows}
        for idxi, ds in enumerate(datasets, start=1):
            n_seeds = max(int(float(lut[(ds, m, rg)]["n_seeds"]))
                          for m in methods for rg in regimes
                          if (ds, m, rg) in lut)
            out.append(f"\n## Table A{idxi}. CNN fine-tuning: legacy Gaussian vs thermal+shot noise — {ds} "
                       f"({n_seeds} seeds, full train/test)\n")
            out.append("| Method | " + " | ".join(regimes) + " |")
            out.append("|---|" + "---:|" * len(regimes))
            for m in methods:
                if not any((ds, m, rg) in lut for rg in regimes):
                    continue
                cells = []
                for rg in regimes:
                    r = lut.get((ds, m, rg))
                    cells.append(_fmt_ms(r["test_acc_chip_mean"], r["test_acc_chip_std"])
                                 if r else "—")
                out.append(f"| {m} | " + " | ".join(cells) + " |")
            out.append("")

        out.append("\n### Cross-noise evaluation (trained on one detector model, evaluated on the other)\n")
        out.append("| Dataset | Method | Regime | Trained chip % | Cross-noise % | |Δ|, п.п. | Ideal % |")
        out.append("|---|---|---|---:|---:|---:|---:|")
        for ds in datasets:
            for m in methods:
                for rg in regimes:
                    r = lut.get((ds, m, rg))
                    if not r:
                        continue
                    chip = float(r["test_acc_chip_mean"])
                    cross = float(r["test_acc_cross_noise_mean"])
                    out.append(
                        f"| {ds} | {m} | {rg} | {chip:.2f} ± {float(r['test_acc_chip_std']):.2f} | "
                        f"{cross:.2f} ± {float(r['test_acc_cross_noise_std']):.2f} | "
                        f"{abs(chip - cross):.2f} | {float(r['test_acc_ideal_mean']):.2f} |"
                    )
        out.append("")

    # --- activation noise stats ---
    stats_rows = []
    for ds, p in (("mnist", RES / "noise_activation_stats_mnist.csv"),
                  ("cifar10", RES / "noise_activation_stats_cifar.csv"),
                  (None, RES / "noise_activation_stats.csv")):
        if p.exists():
            for r in read_csv(p):
                r = dict(r)
                if ds is not None:
                    r["dataset"] = ds
                stats_rows.append(r)
    if stats_rows:
        out.append("\n## Table B. Heteroscedastic detector noise across CNN layers (typical chip)\n")
        out.append("| Dataset | Layer | mean |z| | p50 |z| | p90 |z| | p99 |z| | Legacy σ | New mean σ | New p10–p90 σ | New p99 σ |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in stats_rows:
            out.append(
                f"| {r.get('dataset', '—')} | {r['layer']} | {float(r['mean_abs_z']):.3f} | "
                f"{float(r['p50_abs_z']):.3f} | {float(r['p90_abs_z']):.3f} | "
                f"{float(r['p99_abs_z']):.3f} | {float(r['legacy_sigma']):.3f} | "
                f"{float(r['new_mean_sigma']):.3f} | "
                f"{float(r['new_p10_sigma']):.3f}–{float(r['new_p90_sigma']):.3f} | "
                f"{float(r['new_p99_sigma']):.3f} |"
            )
        out.append("")

    # --- MZI pilot ---
    p = RES / "mzi_pilot_summary.csv"
    if p.exists():
        rows = read_csv(p)
        regimes = ["ideal", "typical", "harsh"]
        methods = ["w_adam_ideal", "w_qat", "mzi_posthoc", "mzi_qat"]
        lut = {(r["method"], r["regime"]): r for r in rows}
        epochs = rows[0].get("epochs", "—")
        run_mode = rows[0].get("run_mode", "—")
        out.append(f"\n## Table C. MZI phase-domain training (8×8 MNIST MLP, run_mode={run_mode}, epochs={epochs})\n")
        out.append("| Method | " + " | ".join(regimes) + " |")
        out.append("|---|" + "---:|" * len(regimes))
        for m in methods:
            if not any((m, rg) in lut for rg in regimes):
                continue
            cells = []
            for rg in regimes:
                r = lut.get((m, rg))
                cells.append(_fmt_ms(r["test_acc_chip_mean"], r["test_acc_chip_std"])
                             if r else "—")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        if any("epoch_time_sec_mean" in r for r in rows):
            out.append("\nEpoch time (s):\n")
            out.append("| Method | " + " | ".join(regimes) + " |")
            out.append("|---|" + "---:|" * len(regimes))
            for m in methods:
                if not any((m, rg) in lut for rg in regimes):
                    continue
                cells = []
                for rg in regimes:
                    r = lut.get((m, rg))
                    cells.append(f"{float(r['epoch_time_sec_mean']):.2f}" if r else "—")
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
