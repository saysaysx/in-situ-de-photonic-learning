# Unified In-situ DE-ΔY benchmark tables

Generated from `results/de_benchmark/unified_summary.csv` (3 seeds [42,123,777], 15 epochs, mean ± std).


## CIFAR-10: chip test accuracy (%)

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), pp |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 | -33.57 |
| In-situ Photonic DFA | 45.83 ± 0.66 | 44.59 ± 1.25 | 42.04 ± 0.41 | 42.62 ± 1.37 | -3.20 |
| In-situ Linear LM-ΔY | 52.24 ± 0.39 | 48.70 ± 0.89 | 46.33 ± 0.51 | 42.49 ± 1.62 | -9.75 |
| In-situ DE-ΔY (Pseudoinverse) | 51.47 ± 0.42 | 48.73 ± 1.32 | 46.36 ± 0.97 | 45.01 ± 0.20 | -6.46 |
| In-situ DE-ΔY (Orthogonal / MZI) | 51.39 ± 0.18 | 49.43 ± 0.27 | 47.06 ± 0.50 | 46.69 ± 0.52 | -4.71 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 63.81 ± 0.22 | 62.11 ± 0.36 | 57.39 ± 0.53 | 52.06 ± 1.43 | -11.75 |

## CIFAR-10: cost in typical regime (6-bit, 12% drift, noise 0.10)

| Method | Chip Acc, % | Ideal Acc, % | Epoch time, s | Total time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|---:|---:|
| Off-chip Adam | 43.40 ± 2.70 | 62.35 ± 0.36 | 1.90 ± 0.24 | 29 ± 4 | 0 | 0 |
| In-situ Photonic DFA | 42.04 ± 0.41 | 41.51 ± 1.90 | 2.75 ± 0.07 | 41 ± 1 | 1455 | 0 |
| In-situ Linear LM-ΔY | 46.33 ± 0.51 | 46.05 ± 1.32 | 4.41 ± 0.13 | 66 ± 2 | 1455 | 0 |
| In-situ DE-ΔY (Pseudoinverse) | 46.36 ± 0.97 | 44.15 ± 1.91 | 3.69 ± 0.12 | 55 ± 2 | 1455 | 12069 |
| In-situ DE-ΔY (Orthogonal / MZI) | 47.06 ± 0.50 | 47.03 ± 0.46 | 3.71 ± 0.11 | 56 ± 2 | 1455 | 12069 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 57.39 ± 0.53 | 59.40 ± 0.44 | 4.11 ± 0.55 | 12 ± 2 | 291 | 2379 |

## MNIST: chip test accuracy (%)

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), pp |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 | -31.88 |
| In-situ Photonic DFA | 94.34 ± 0.24 | 91.91 ± 0.76 | 90.79 ± 1.17 | 76.36 ± 15.55 | -17.98 |
| In-situ Linear LM-ΔY | 95.86 ± 0.24 | 93.85 ± 0.07 | 91.87 ± 0.50 | 79.56 ± 7.50 | -16.30 |
| In-situ DE-ΔY (Pseudoinverse) | 95.89 ± 0.11 | 94.44 ± 0.18 | 92.03 ± 0.41 | 78.59 ± 21.20 | -17.30 |
| In-situ DE-ΔY (Orthogonal / MZI) | 95.50 ± 0.03 | 93.94 ± 0.18 | 92.20 ± 0.48 | 90.10 ± 3.43 | -5.40 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 | -2.96 |

## MNIST: cost in typical regime (6-bit, 12% drift, noise 0.10)

| Method | Chip Acc, % | Ideal Acc, % | Epoch time, s | Total time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|---:|---:|
| Off-chip Adam | 94.63 ± 1.38 | 98.50 ± 0.03 | 2.01 ± 0.23 | 30 ± 3 | 0 | 0 |
| In-situ Photonic DFA | 90.79 ± 1.17 | 90.44 ± 0.80 | 3.04 ± 0.06 | 46 ± 1 | 1755 | 0 |
| In-situ Linear LM-ΔY | 91.87 ± 0.50 | 91.75 ± 0.31 | 4.92 ± 0.18 | 74 ± 3 | 1755 | 0 |
| In-situ DE-ΔY (Pseudoinverse) | 92.03 ± 0.41 | 91.12 ± 1.00 | 4.19 ± 0.12 | 63 ± 2 | 1755 | 14867 |
| In-situ DE-ΔY (Orthogonal / MZI) | 92.20 ± 0.48 | 92.51 ± 0.24 | 4.16 ± 0.09 | 62 ± 1 | 1755 | 14867 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 96.96 ± 0.22 | 97.24 ± 0.07 | 4.56 ± 0.57 | 14 ± 2 | 351 | 2965 |

## CIFAR-10: typical-regime learning curves (chip acc %, mean ± std over 3 seeds)

| Method | Ep. 1 | Ep. 5 | Ep. 10 | Ep. 15 | Final train loss |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 37.84 ± 1.55 | 45.36 ± 1.02 | 42.41 ± 3.74 | 43.40 ± 2.70 | 0.8901 ± 0.0045 |
| In-situ Photonic DFA | 37.00 ± 0.84 | 41.48 ± 1.21 | 42.15 ± 0.41 | 42.04 ± 0.41 | 1.3324 ± 0.0730 |
| In-situ Linear LM-ΔY | 44.93 ± 0.42 | 46.35 ± 0.32 | 46.36 ± 1.33 | 46.33 ± 0.51 | 1.1762 ± 0.0129 |
| In-situ DE-ΔY (Pseudoinverse) | 43.07 ± 0.49 | 45.53 ± 0.33 | 45.85 ± 0.49 | 46.36 ± 0.97 | 1.1796 ± 0.0054 |
| In-situ DE-ΔY (Orthogonal / MZI) | 43.54 ± 0.47 | 46.40 ± 0.49 | 46.84 ± 0.37 | 47.06 ± 0.50 | 1.1489 ± 0.0021 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 55.04 ± 1.08 | — | — | — | 1.0017 ± 0.0047 |

## MNIST: typical-regime learning curves (chip acc %, mean ± std over 3 seeds)

| Method | Ep. 1 | Ep. 5 | Ep. 10 | Ep. 15 | Final train loss |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 89.20 ± 1.75 | 94.43 ± 0.81 | 94.36 ± 1.99 | 94.63 ± 1.38 | 0.1272 ± 0.0014 |
| In-situ Photonic DFA | 89.58 ± 0.87 | 90.17 ± 0.23 | 90.89 ± 0.79 | 90.79 ± 1.17 | 0.5536 ± 0.0405 |
| In-situ Linear LM-ΔY | 91.95 ± 0.67 | 91.78 ± 0.49 | 92.03 ± 0.62 | 91.87 ± 0.50 | 0.5030 ± 0.0304 |
| In-situ DE-ΔY (Pseudoinverse) | 92.01 ± 0.33 | 92.17 ± 0.68 | 92.37 ± 0.29 | 92.03 ± 0.41 | 0.5079 ± 0.0336 |
| In-situ DE-ΔY (Orthogonal / MZI) | 91.15 ± 0.56 | 92.31 ± 0.16 | 92.15 ± 0.34 | 92.20 ± 0.48 | 0.4517 ± 0.0076 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 97.13 ± 0.42 | — | — | — | 0.2371 ± 0.0124 |
