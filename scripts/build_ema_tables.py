#!/usr/bin/env python3
"""Build EMA transfer / fine-tuning comparison tables."""
from __future__ import annotations

import csv
from pathlib import Path

LABELS = {
    "offchip_adam": "Off-chip Adam (raw weights)",
    "offchip_ema": "Off-chip Adam → EMA weights (no fine-tune)",
    "hybrid_de": "Off-chip Adam → DE-ΔY (raw init, raw FT)",
    "ft_de_ema_init": "Off-chip EMA init → DE-ΔY (raw FT)",
    "ft_de_ema_ft": "Off-chip raw init → DE-ΔY + EMA FT",
    "ft_de_ema_both": "Off-chip EMA init → DE-ΔY + EMA FT",
}
ORDER = ["offchip_adam", "offchip_ema", "hybrid_de", "ft_de_ema_init", "ft_de_ema_ft", "ft_de_ema_both"]
REGIMES = ["ideal", "light", "typical", "harsh"]


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = []
    rows += read("results/ema_final_cifar/results/de_benchmark_summary.csv")
    rows += read("results/ema_final_mnist/results/de_benchmark_summary.csv")
    base = read("results/de_benchmark/unified_summary.csv")
    rows += [r for r in base if r["method"] == "offchip_adam"]
    out = Path("results/ema_benchmark")
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "ema_unified_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    lut = {(r["dataset"], r["method"], r["regime"]): r for r in rows}
    lines = ["# EMA transfer / fine-tuning experiment\n",
             "Off-chip Adam EMA decay = 0.99 per batch; fine-tune EMA decay = 0.95 per batch. "
             "CIFAR-10/MNIST, seeds 42/123/777, mean ± std.\n"]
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
    text = "\n".join(lines) + "\n"
    (out / "ema_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
