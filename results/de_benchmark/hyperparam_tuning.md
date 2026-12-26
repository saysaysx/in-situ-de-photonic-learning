# GPU hyperparameter tuning (CIFAR-10, seed 42, preliminary)


## DE-ΔY Pseudoinverse: population scale / mode / selection / mixing (3 epochs)

| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |
|---:|---|---|---:|---:|---:|---:|
| 0 | typical | `{}` | 45.54 | 45.55 | 7.30 | 25.7 |
| 1 | typical | `{"eps": 0.3}` | 45.21 | 45.64 | 4.78 | 15.5 |
| 2 | typical | `{"eps": 1.0}` | 46.25 | 45.74 | 4.79 | 15.5 |
| 3 | typical | `{"eps": 1.5}` | 46.18 | 46.80 | 4.80 | 15.6 |
| 4 | typical | `{"pop_mode": "element"}` | 45.05 | 43.56 | 5.07 | 16.3 |
| 5 | typical | `{"use_de_tail": true}` | 46.32 | 43.13 | 4.99 | 16.1 |
| 6 | typical | `{"p_full": 0.25, "p_mid": 0.25, "p_top": 0.5}` | 44.49 | 44.59 | 3.29 | 11.1 |
| 7 | typical | `{"p_full": 0.5, "p_mid": 0.35, "p_top": 0.15}` | 44.79 | 45.71 | 4.08 | 13.4 |
| 8 | typical | `{"eps": 1.0, "eta": 0.5}` | 45.30 | 46.33 | 4.78 | 15.4 |
| 9 | typical | `{"mu": 2.0}` | 45.23 | 44.21 | 3.63 | 12.0 |

## DE-ΔY Pseudoinverse: ε and DE-difference tail (15 epochs)

| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |
|---:|---|---|---:|---:|---:|---:|
| 0 | typical | `{"eps": 1.0}` | 45.40 | 42.41 | 4.29 | 71.5 |
| 1 | typical | `{"eps": 1.5}` | 45.26 | 41.75 | 3.89 | 62.8 |
| 2 | typical | `{"eps": 1.0, "use_de_tail": true}` | 44.74 | 44.82 | 3.85 | 62.4 |
| 3 | typical | `{"eps": 0.6, "use_de_tail": true}` | 44.01 | 41.48 | 3.84 | 62.1 |

## DE-ΔY Pseudoinverse: Ridge step β and mixing (15 epochs)

| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |
|---:|---|---|---:|---:|---:|---:|
| 0 | typical | `{"beta_base": 0.04, "eps": 1.0}` | 47.29 | 45.65 | 4.32 | 71.9 |
| 1 | typical | `{"beta_base": 0.05, "beta_decay": 0.85, "eps": 1.0}` | 47.15 | 45.92 | 3.64 | 58.8 |
| 2 | typical | `{"beta_base": 0.03, "beta_min": 0.01, "eps": 1.0}` | 46.37 | 46.24 | 3.64 | 59.2 |
| 3 | typical | `{"eps": 1.0, "p_full": 0.25, "p_mid": 0.25, "p_top": 0.5}` | 46.20 | 45.60 | 3.35 | 54.8 |
| 4 | typical | `{"beta_base": 0.05, "eps": 0.8}` | 46.42 | 41.07 | 3.86 | 62.5 |

## DE-ΔY Orthogonal/MZI: Procrustes scaling and orth_top (15 epochs)

| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |
|---:|---|---|---:|---:|---:|---:|
| 0 | typical | `{"beta_base": 0.04, "eps": 1.0, "orth_scale": "none"}` | 47.54 | 47.43 | 4.24 | 70.6 |
| 1 | typical | `{"beta_base": 0.04, "eps": 1.0, "orth_scale": "mean_norm"}` | 45.02 | 45.44 | 4.00 | 64.3 |
| 2 | typical | `{"beta_base": 0.04, "eps": 1.0, "orth_scale": "median_sv"}` | 46.43 | 46.61 | 4.11 | 66.4 |
| 3 | typical | `{"beta_base": 0.04, "eps": 1.0, "orth_scale": "mean_norm", "orth_top": true}` | 42.07 | 42.29 | 4.41 | 70.8 |
| 4 | typical | `{"beta_base": 0.02, "eps": 1.0, "orth_scale": "mean_norm"}` | 45.73 | 46.88 | 3.72 | 60.2 |

## Hybrid fine-tuning: β₀ on typical and harsh (3 fine-tuning epochs)

| # | Regime | Config override | Chip acc, % | Ideal acc, % | Epoch time, s | Wall, s |
|---:|---|---|---:|---:|---:|---:|
| 0 | typical | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.02}` | 57.46 | 59.00 | 6.89 | 57.1 |
| 0 | harsh | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.02}` | 53.30 | 54.21 | 4.86 | 43.6 |
| 1 | typical | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.03}` | 57.41 | 58.37 | 3.64 | 38.7 |
| 1 | harsh | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.03}` | 51.03 | 52.79 | 3.67 | 38.9 |
| 2 | typical | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.05}` | 56.75 | 57.38 | 3.61 | 38.5 |
| 2 | harsh | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.05}` | 50.02 | 50.73 | 3.66 | 39.0 |
| 3 | typical | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.04, "pop_mode": "channel"}` | 56.86 | 58.04 | 3.63 | 38.9 |
| 3 | harsh | `{"beta_base": 0.04, "eps": 1.0, "hybrid_beta_base": 0.04, "pop_mode": "channel"}` | 49.98 | 52.16 | 3.66 | 39.6 |
