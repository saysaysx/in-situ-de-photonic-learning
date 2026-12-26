#!/usr/bin/env python3
"""Build unified comparison tables for 3-epoch fine-tuning methods that start
from the same 15-epoch Off-chip Adam checkpoint.

Inputs:
  results/ft_final_cifar/results/de_benchmark_summary.csv
  results/ft_final_mnist/results/de_benchmark_summary.csv
  results/de_benchmark/unified_summary.csv  (for Off-chip Adam baseline)
Outputs:
  results/finetune_benchmark/ft_unified_summary.csv
  results/finetune_benchmark/ft_tables.md
"""
from __future__ import annotations

import csv
from pathlib import Path

METHOD_LABELS = {
    "offchip_adam": "Off-chip Adam (no fine-tuning, 15 ep)",
    "hybrid_de": "Off-chip Adam → DE-ΔY (Pseudoinverse)",
    "ft_de_orth": "Off-chip Adam → DE-ΔY (Orthogonal/MZI)",
    "ft_qat": "Off-chip Adam → QAT / Noise-aware Adam",
    "ft_lm": "Off-chip Adam → In-situ Linear LM-ΔY",
    "ft_dfa": "Off-chip Adam → In-situ Photonic DFA",
    "ft_sliding": "Off-chip Adam → In-situ Sliding Window",
}
ORDER = ["offchip_adam", "hybrid_de", "ft_de_orth", "ft_qat", "ft_lm", "ft_dfa", "ft_sliding"]
REGIMES = ["ideal", "light", "typical", "harsh"]


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = []
    rows += read("results/ft_final_cifar/results/de_benchmark_summary.csv")
    rows += read("results/ft_final_mnist/results/de_benchmark_summary.csv")
    base = read("results/de_benchmark/unified_summary.csv")
    rows += [r for r in base if r["method"] == "offchip_adam"]
    out_dir = Path("results/finetune_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out_dir / "ft_unified_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    lut = {(r["dataset"], r["method"], r["regime"]): r for r in rows}
    lines = ["# Fine-tuning comparison from the same Off-chip Adam checkpoint\n",
             "All fine-tuning methods run 3 epochs on the target chip from the identical "
             "15-epoch Off-chip Adam checkpoint (CIFAR-10 / MNIST, seeds 42/123/777). "
             "Mean ± std over 3 seeds.\n"]
    for ds, title in (("cifar10", "CIFAR-10"), ("mnist", "MNIST")):
        lines.append(f"\n## {title}: chip test accuracy (%)\n")
        lines.append("| Method | Ideal | Light | Typical | Harsh |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in ORDER:
            cells = []
            for reg in REGIMES:
                r = lut.get((ds, m, reg))
                if r is None:
                    cells.append("—")
                else:
                    cells.append(f"{float(r['test_acc_photonic_mean']):.2f} ± {float(r['test_acc_photonic_std']):.2f}")
            lines.append(f"| {METHOD_LABELS[m]} | " + " | ".join(cells) + " |")
        lines.append(f"\n## {title}: cost in typical regime\n")
        lines.append("| Method | Chip Acc, % | Epoch time, s | Base passes | Candidate passes |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in ORDER:
            r = lut.get((ds, m, "typical"))
            if r is None:
                continue
            lines.append(
                f"| {METHOD_LABELS[m]} | {float(r['test_acc_photonic_mean']):.2f} ± {float(r['test_acc_photonic_std']):.2f} | "
                f"{float(r['epoch_time_sec_mean']):.2f} | {float(r['chip_forward_passes_mean']):.0f} | "
                f"{float(r['candidate_forward_passes_mean']):.0f} |")
    text = "\n".join(lines) + "\n"
    (out_dir / "ft_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
