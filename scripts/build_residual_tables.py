#!/usr/bin/env python3
"""Build residual-shortcut comparison tables.

Residual runs: results/residual_final_{cifar,mnist}/results/de_benchmark_summary.csv
Non-residual baselines: results/de_benchmark/unified_summary.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

LABELS = {
    "insitu_lm_subchains": "In-situ Linear LM-ΔY",
    "res_lm": "Residual + In-situ Linear LM-ΔY",
    "de_pinv": "In-situ DE-ΔY (Pseudoinverse)",
    "res_de_pinv": "Residual + DE-ΔY (Pseudoinverse)",
    "de_orth": "In-situ DE-ΔY (Orthogonal/MZI)",
    "res_de_orth": "Residual + DE-ΔY (Orthogonal/MZI)",
}
ORDER = ["insitu_lm_subchains", "res_lm", "de_pinv", "res_de_pinv", "de_orth", "res_de_orth"]
PAIRS = [("insitu_lm_subchains", "res_lm"), ("de_pinv", "res_de_pinv"), ("de_orth", "res_de_orth")]
REGIMES = ["ideal", "light", "typical", "harsh"]


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = []
    rows += read("results/residual_final_cifar/results/de_benchmark_summary.csv")
    rows += read("results/residual_final_mnist/results/de_benchmark_summary.csv")
    base = read("results/de_benchmark/unified_summary.csv")
    rows += [r for r in base if r["method"] in ("insitu_lm_subchains", "de_pinv", "de_orth")]
    out_dir = Path("results/residual_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out_dir / "residual_unified_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    lut = {(r["dataset"], r["method"], r["regime"]): r for r in rows}
    lines = ["# Residual-shortcut experiment\n",
             "Fixed parameter-free shortcuts `y_l = phi(X_l W_l) + repeat(avgpool2x2(y_{l-1}), 2)` "
             "in layers 2 and 3. All methods trained 15 epochs from scratch, CIFAR-10/MNIST, "
             "seeds 42/123/777, mean ± std.\n"]
    for ds, title in (("cifar10", "CIFAR-10"), ("mnist", "MNIST")):
        lines.append(f"\n## {title}: chip test accuracy (%)\n")
        lines.append("| Method | Ideal | Light | Typical | Harsh |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in ORDER:
            cells = []
            for reg in REGIMES:
                r = lut.get((ds, m, reg))
                cells.append("—" if r is None else
                             f"{float(r['test_acc_photonic_mean']):.2f} ± {float(r['test_acc_photonic_std']):.2f}")
            lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
        lines.append(f"\n## {title}: residual minus non-residual (pp)\n")
        lines.append("| Pair | Ideal | Light | Typical | Harsh |")
        lines.append("|---|---:|---:|---:|---:|")
        for a, b in PAIRS:
            d = []
            for reg in REGIMES:
                ra, rb = lut.get((ds, a, reg)), lut.get((ds, b, reg))
                if ra is None or rb is None:
                    d.append("—")
                else:
                    d.append(f"{float(rb['test_acc_photonic_mean']) - float(ra['test_acc_photonic_mean']):+.2f}")
            lines.append(f"| {LABELS[b]} − {LABELS[a]} | " + " | ".join(d) + " |")
    text = "\n".join(lines) + "\n"
    (out_dir / "residual_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
