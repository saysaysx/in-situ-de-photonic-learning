# Standard 5-layer MLP (784-500-100-100-10) on MNIST

GIFT-style architecture (Kosmella et al. 2025), leaky-ReLU, photonic hardware model; 3 seeds, 15 epochs (Hybrid: 3 epochs after 15 Off-chip epochs).

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (5-layer MLP) | 97.70 ± 0.02 | 97.62 ± 0.04 | 95.49 ± 0.86 | 70.97 ± 5.60 |
| In-situ DE-ΔY (Pseudoinverse) | 87.65 ± 0.22 | 86.29 ± 0.42 | 79.62 ± 6.05 | 10.99 ± 0.62 |
| In-situ DE-ΔY (Orthogonal/MZI) | 85.63 ± 0.15 | 85.86 ± 0.30 | 83.70 ± 1.40 | 13.81 ± 5.77 |
| Hybrid DE-ΔY (3 ep from Off-chip Adam) | 97.45 ± 0.11 | 97.22 ± 0.10 | 96.35 ± 0.31 | 13.08 ± 1.49 |

## Cost (typical)

| Method | Chip Acc, % | Epoch time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|
| Off-chip Adam (5-layer MLP) | 95.49 ± 0.86 | 0.30 | 0 | 0 |
| In-situ DE-ΔY (Pseudoinverse) | 79.62 ± 6.05 | 0.52 | 1755 | 7208 |
| In-situ DE-ΔY (Orthogonal/MZI) | 83.70 ± 1.40 | 0.62 | 1755 | 7208 |
| Hybrid DE-ΔY (3 ep from Off-chip Adam) | 96.35 ± 0.31 | 0.57 | 351 | 1408 |
