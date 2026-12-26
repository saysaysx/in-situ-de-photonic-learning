# Fine-tuning comparison from the same Off-chip Adam checkpoint

All fine-tuning methods run 3 epochs on the target chip from the identical 15-epoch Off-chip Adam checkpoint (CIFAR-10 / MNIST, seeds 42/123/777). Mean ± std over 3 seeds.


## CIFAR-10: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (no fine-tuning, 15 ep) | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 |
| Off-chip Adam → DE-ΔY (Pseudoinverse) | 63.81 ± 0.22 | 62.11 ± 0.36 | 57.39 ± 0.53 | 52.06 ± 1.43 |
| Off-chip Adam → DE-ΔY (Orthogonal/MZI) | 56.59 ± 0.35 | 55.11 ± 0.29 | 50.87 ± 0.91 | 47.73 ± 1.09 |
| Off-chip Adam → QAT / Noise-aware Adam | 63.90 ± 0.23 | 63.39 ± 0.05 | 59.68 ± 0.63 | 52.71 ± 0.48 |
| Off-chip Adam → In-situ Linear LM-ΔY | 63.81 ± 0.29 | 62.17 ± 0.28 | 57.46 ± 0.42 | 51.94 ± 0.28 |
| Off-chip Adam → In-situ Photonic DFA | 56.22 ± 0.30 | 51.97 ± 0.95 | 45.65 ± 1.84 | 44.12 ± 0.42 |
| Off-chip Adam → In-situ Sliding Window | 63.52 ± 0.31 | 60.67 ± 0.38 | 54.83 ± 0.57 | 50.45 ± 0.93 |

## CIFAR-10: cost in typical regime

| Method | Chip Acc, % | Epoch time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|
| Off-chip Adam (no fine-tuning, 15 ep) | 43.40 ± 2.70 | 1.90 | 0 | 0 |
| Off-chip Adam → DE-ΔY (Pseudoinverse) | 57.39 ± 0.53 | 4.07 | 291 | 2379 |
| Off-chip Adam → DE-ΔY (Orthogonal/MZI) | 50.87 ± 0.91 | 4.03 | 291 | 2379 |
| Off-chip Adam → QAT / Noise-aware Adam | 59.68 ± 0.63 | 2.01 | 291 | 0 |
| Off-chip Adam → In-situ Linear LM-ΔY | 57.46 ± 0.42 | 4.73 | 291 | 0 |
| Off-chip Adam → In-situ Photonic DFA | 45.65 ± 1.84 | 2.97 | 291 | 0 |
| Off-chip Adam → In-situ Sliding Window | 54.83 ± 0.57 | 3.13 | 291 | 0 |

## MNIST: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (no fine-tuning, 15 ep) | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 |
| Off-chip Adam → DE-ΔY (Pseudoinverse) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 |
| Off-chip Adam → DE-ΔY (Orthogonal/MZI) | 97.24 ± 0.24 | 96.81 ± 0.20 | 95.65 ± 0.14 | 92.73 ± 0.52 |
| Off-chip Adam → QAT / Noise-aware Adam | 98.61 ± 0.06 | 98.55 ± 0.02 | 98.29 ± 0.13 | 97.51 ± 0.04 |
| Off-chip Adam → In-situ Linear LM-ΔY | 98.26 ± 0.07 | 98.04 ± 0.10 | 97.04 ± 0.18 | 95.53 ± 0.55 |
| Off-chip Adam → In-situ Photonic DFA | 98.10 ± 0.07 | 97.69 ± 0.10 | 96.30 ± 0.20 | 93.06 ± 2.59 |
| Off-chip Adam → In-situ Sliding Window | 98.20 ± 0.05 | 97.91 ± 0.01 | 96.67 ± 0.22 | 93.96 ± 2.28 |

## MNIST: cost in typical regime

| Method | Chip Acc, % | Epoch time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|
| Off-chip Adam (no fine-tuning, 15 ep) | 94.63 ± 1.38 | 2.01 | 0 | 0 |
| Off-chip Adam → DE-ΔY (Pseudoinverse) | 96.96 ± 0.22 | 4.57 | 351 | 2965 |
| Off-chip Adam → DE-ΔY (Orthogonal/MZI) | 95.65 ± 0.14 | 4.49 | 351 | 2965 |
| Off-chip Adam → QAT / Noise-aware Adam | 98.29 ± 0.13 | 2.06 | 351 | 0 |
| Off-chip Adam → In-situ Linear LM-ΔY | 97.04 ± 0.18 | 5.21 | 351 | 0 |
| Off-chip Adam → In-situ Photonic DFA | 96.30 ± 0.20 | 3.19 | 351 | 0 |
| Off-chip Adam → In-situ Sliding Window | 96.67 ± 0.22 | 3.40 | 351 | 0 |
