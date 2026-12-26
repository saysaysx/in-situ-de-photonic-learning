# Residual-shortcut experiment

Fixed parameter-free shortcuts `y_l = phi(X_l W_l) + repeat(avgpool2x2(y_{l-1}), 2)` in layers 2 and 3. All methods trained 15 epochs from scratch, CIFAR-10/MNIST, seeds 42/123/777, mean ± std.


## CIFAR-10: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| In-situ Linear LM-ΔY | 52.24 ± 0.39 | 48.70 ± 0.89 | 46.33 ± 0.51 | 42.49 ± 1.62 |
| Residual + In-situ Linear LM-ΔY | — | — | — | — |
| In-situ DE-ΔY (Pseudoinverse) | 51.47 ± 0.42 | 48.73 ± 1.32 | 46.36 ± 0.97 | 45.01 ± 0.20 |
| Residual + DE-ΔY (Pseudoinverse) | 52.72 ± 0.52 | 49.76 ± 1.52 | 46.32 ± 0.98 | 45.25 ± 1.09 |
| In-situ DE-ΔY (Orthogonal/MZI) | 51.39 ± 0.18 | 49.43 ± 0.27 | 47.06 ± 0.50 | 46.69 ± 0.52 |
| Residual + DE-ΔY (Orthogonal/MZI) | 51.04 ± 0.79 | 50.52 ± 0.49 | 48.13 ± 1.51 | 39.70 ± 1.24 |

## CIFAR-10: residual minus non-residual (pp)

| Pair | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Residual + In-situ Linear LM-ΔY − In-situ Linear LM-ΔY | — | — | — | — |
| Residual + DE-ΔY (Pseudoinverse) − In-situ DE-ΔY (Pseudoinverse) | +1.25 | +1.03 | -0.05 | +0.24 |
| Residual + DE-ΔY (Orthogonal/MZI) − In-situ DE-ΔY (Orthogonal/MZI) | -0.35 | +1.09 | +1.06 | -6.98 |

## MNIST: chip test accuracy (%)

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| In-situ Linear LM-ΔY | 95.86 ± 0.24 | 93.85 ± 0.07 | 91.87 ± 0.50 | 79.56 ± 7.50 |
| Residual + In-situ Linear LM-ΔY | — | — | — | — |
| In-situ DE-ΔY (Pseudoinverse) | 95.89 ± 0.11 | 94.44 ± 0.18 | 92.03 ± 0.41 | 78.59 ± 21.20 |
| Residual + DE-ΔY (Pseudoinverse) | 95.98 ± 0.15 | 94.34 ± 0.31 | 91.82 ± 0.77 | 90.82 ± 0.87 |
| In-situ DE-ΔY (Orthogonal/MZI) | 95.50 ± 0.03 | 93.94 ± 0.18 | 92.20 ± 0.48 | 90.10 ± 3.43 |
| Residual + DE-ΔY (Orthogonal/MZI) | 94.82 ± 0.20 | 94.05 ± 0.20 | 93.02 ± 0.24 | 86.91 ± 2.19 |

## MNIST: residual minus non-residual (pp)

| Pair | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Residual + In-situ Linear LM-ΔY − In-situ Linear LM-ΔY | — | — | — | — |
| Residual + DE-ΔY (Pseudoinverse) − In-situ DE-ΔY (Pseudoinverse) | +0.09 | -0.10 | -0.21 | +12.23 |
| Residual + DE-ΔY (Orthogonal/MZI) − In-situ DE-ΔY (Orthogonal/MZI) | -0.67 | +0.11 | +0.82 | -3.19 |
