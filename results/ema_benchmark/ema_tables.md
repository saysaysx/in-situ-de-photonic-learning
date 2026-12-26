# EMA transfer / fine-tuning experiment

Off-chip Adam EMA decay = 0.99 per batch; fine-tune EMA decay = 0.95 per batch. CIFAR-10/MNIST, seeds 42/123/777, mean ± std.


## CIFAR-10: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (raw weights) | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 |
| Off-chip Adam → EMA weights (no fine-tune) | 63.42 ± 0.19 | 61.48 ± 0.48 | 44.12 ± 4.46 | 29.49 ± 1.54 |
| Off-chip Adam → DE-ΔY (raw init, raw FT) | 63.81 ± 0.22 | 62.11 ± 0.36 | 57.39 ± 0.53 | 52.06 ± 1.43 |
| Off-chip EMA init → DE-ΔY (raw FT) | 63.59 ± 0.21 | 61.80 ± 0.28 | 57.28 ± 0.31 | 51.99 ± 1.71 |
| Off-chip raw init → DE-ΔY + EMA FT | 63.82 ± 0.29 | 62.09 ± 0.48 | 57.41 ± 0.32 | 52.04 ± 2.11 |
| Off-chip EMA init → DE-ΔY + EMA FT | 63.60 ± 0.18 | 61.73 ± 0.38 | 56.97 ± 0.20 | 51.66 ± 2.28 |

## MNIST: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (raw weights) | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 |
| Off-chip Adam → EMA weights (no fine-tune) | 98.51 ± 0.04 | 98.36 ± 0.11 | 94.70 ± 1.23 | 67.25 ± 12.30 |
| Off-chip Adam → DE-ΔY (raw init, raw FT) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 |
| Off-chip EMA init → DE-ΔY (raw FT) | 98.23 ± 0.04 | 97.96 ± 0.10 | 96.96 ± 0.06 | 95.38 ± 0.38 |
| Off-chip raw init → DE-ΔY + EMA FT | 98.26 ± 0.06 | 97.97 ± 0.09 | 97.05 ± 0.14 | 95.33 ± 0.41 |
| Off-chip EMA init → DE-ΔY + EMA FT | 98.22 ± 0.06 | 97.95 ± 0.15 | 96.90 ± 0.12 | 95.26 ± 0.33 |
