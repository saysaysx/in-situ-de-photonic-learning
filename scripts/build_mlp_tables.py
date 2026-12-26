#!/usr/bin/env python3
"""Build standard-architecture (5-layer MLP, GIFT dims 784-500-100-100-10) tables."""
from __future__ import annotations

import csv
from pathlib import Path

LABELS = {
    "offchip_adam": "Off-chip Adam (5-layer MLP)",
    "de_pinv": "In-situ DE-ΔY (Pseudoinverse)",
    "de_orth": "In-situ DE-ΔY (Orthogonal/MZI)",
    "hybrid_de": "Hybrid DE-ΔY (3 ep from Off-chip Adam)",
}
ORDER = ["offchip_adam", "de_pinv", "de_orth", "hybrid_de"]
REGIMES = ["ideal", "light", "typical", "harsh"]


def main():
    p = Path("results/mlp_final/results/mlp_summary.csv")
    if not p.exists():
        print("missing", p); return
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    lut = {(r["method"], r["regime"]): r for r in rows}
    out = Path("results/mlp_benchmark"); out.mkdir(parents=True, exist_ok=True)
    lines = ["# Standard 5-layer MLP (784-500-100-100-10) on MNIST\n",
             "GIFT-style architecture (Kosmella et al. 2025), leaky-ReLU, photonic hardware model; "
             "3 seeds, 15 epochs (Hybrid: 3 epochs after 15 Off-chip epochs).\n"]
    lines.append("| Method | Ideal | Light | Typical | Harsh |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in ORDER:
        cells = []
        for reg in REGIMES:
            r = lut.get((m, reg))
            cells.append("—" if r is None else f"{float(r['chip_acc_mean']):.2f} ± {float(r['chip_acc_std']):.2f}")
        lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    lines.append("\n## Cost (typical)\n")
    lines.append("| Method | Chip Acc, % | Epoch time, s | Base passes | Candidate passes |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in ORDER:
        r = lut.get((m, "typical"))
        if r:
            lines.append(f"| {LABELS[m]} | {float(r['chip_acc_mean']):.2f} ± {float(r['chip_acc_std']):.2f} | "
                         f"{float(r['epoch_time_mean']):.2f} | {float(r['base_passes']):.0f} | {float(r['cand_passes']):.0f} |")
    text = "\n".join(lines) + "\n"
    (out / "mlp_tables.md").write_text(text, encoding="utf-8")
    (out / "mlp_unified_summary.csv").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
