# Noise-model and MZI phase-domain pilot tables

Generated programmatically from CSV artefacts in `results/noise_mzi_benchmark/`.


## Table A. CNN fine-tuning pilot: legacy Gaussian vs thermal+shot noise (MNIST subset)

| Method | old_typical | new_typical | old_harsh | new_harsh |
|---|---:|---:|---:|---:|
| offchip_adam | 71.97 ± 2.03 | 71.50 ± 1.65 | 63.37 ± 2.12 | 63.53 ± 0.75 |
| ft_qat | 80.20 ± 0.47 | 80.20 ± 1.32 | 75.93 ± 0.57 | 76.47 ± 1.41 |
| ft_lm | 78.67 ± 0.47 | 78.17 ± 1.08 | 72.90 ± 0.33 | 72.87 ± 0.85 |
| hybrid_de | 78.17 ± 0.80 | 77.93 ± 0.47 | 73.07 ± 0.28 | 73.37 ± 0.80 |
| ft_de_orth | 77.87 ± 0.19 | 77.80 ± 0.38 | 72.40 ± 0.75 | 72.50 ± 2.03 |

Cross-noise evaluation (same bit depth/drift, other detector model):

| Method | Regime | Trained chip % | Cross-noise % | Ideal % |
|---|---|---:|---:|---:|
| offchip_adam | old_typical | 71.97 ± 2.03 | 71.50 ± 1.65 | 73.90 |
| offchip_adam | new_typical | 71.50 ± 1.65 | 71.97 ± 2.03 | 73.90 |
| offchip_adam | old_harsh | 63.37 ± 2.12 | 63.53 ± 0.75 | 73.90 |
| offchip_adam | new_harsh | 63.53 ± 0.75 | 63.37 ± 2.12 | 73.90 |
| ft_qat | old_typical | 80.20 ± 0.47 | 80.00 ± 0.75 | 79.80 |
| ft_qat | new_typical | 80.20 ± 1.32 | 80.07 ± 1.32 | 79.20 |
| ft_qat | old_harsh | 75.93 ± 0.57 | 75.57 ± 0.24 | 74.43 |
| ft_qat | new_harsh | 76.47 ± 1.41 | 76.37 ± 0.99 | 74.93 |
| ft_lm | old_typical | 78.67 ± 0.47 | 78.13 ± 0.57 | 78.80 |
| ft_lm | new_typical | 78.17 ± 1.08 | 78.33 ± 1.23 | 78.80 |
| ft_lm | old_harsh | 72.90 ± 0.33 | 72.93 ± 1.23 | 76.37 |
| ft_lm | new_harsh | 72.87 ± 0.85 | 72.70 ± 0.52 | 76.07 |
| hybrid_de | old_typical | 78.17 ± 0.80 | 77.80 ± 0.38 | 78.80 |
| hybrid_de | new_typical | 77.93 ± 0.47 | 77.73 ± 0.57 | 78.87 |
| hybrid_de | old_harsh | 73.07 ± 0.28 | 73.23 ± 0.52 | 76.23 |
| hybrid_de | new_harsh | 73.37 ± 0.80 | 73.57 ± 0.71 | 76.50 |
| ft_de_orth | old_typical | 77.87 ± 0.19 | 77.43 ± 0.71 | 78.40 |
| ft_de_orth | new_typical | 77.80 ± 0.38 | 77.67 ± 0.28 | 78.43 |
| ft_de_orth | old_harsh | 72.40 ± 0.75 | 72.23 ± 0.90 | 75.30 |
| ft_de_orth | new_harsh | 72.50 ± 2.03 | 72.87 ± 2.17 | 75.67 |


## Table B. Heteroscedastic detector noise across CNN layers (typical chip)

| Layer | mean |z| | p50 |z| | p90 |z| | p99 |z| | Legacy σ | New mean σ | New p10–p90 σ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.191 | 1.038 | 2.410 | 3.837 | 0.100 | 0.113 | 0.084–0.145 |
| 2 | 1.127 | 0.887 | 2.318 | 4.443 | 0.100 | 0.111 | 0.082–0.143 |
| 3 | 1.076 | 0.866 | 2.315 | 3.888 | 0.100 | 0.110 | 0.081–0.143 |


## Table C. MZI phase-domain pilot (8×8 MNIST MLP, 2 seeds)

| Method | ideal | typical | harsh |
|---|---:|---:|---:|
| w_adam_ideal | 76.75 ± 1.70 | 69.90 ± 3.96 | 53.70 ± 4.31 |
| w_qat | 76.75 ± 1.70 | 75.35 ± 0.78 | 71.88 ± 0.53 |
| mzi_posthoc | 76.75 ± 1.70 | 60.23 ± 14.46 | 38.45 ± 7.71 |
| mzi_qat | 77.33 ± 0.88 | 68.07 ± 2.02 | 62.07 ± 1.24 |


## Table D. Phase-shifter quantisation and thermal-phase-noise sensitivity


### phase_bits

| Method | Regime | Parameter | Chip accuracy % |
|---|---|---:|---:|
| mzi_qat | typical | 4 | 14.85 |
| mzi_qat | typical | 5 | 44.95 |
| mzi_qat | typical | 6 | 69.50 |
| mzi_qat | typical | 7 | 62.95 |
| mzi_qat | typical | 8 | 70.85 |
| mzi_qat | typical | 10 | 70.60 |
| mzi_qat | typical | 32 | 71.05 |
| mzi_posthoc | typical | 4 | 41.75 |
| mzi_posthoc | typical | 5 | 37.25 |
| mzi_posthoc | typical | 6 | 70.45 |
| mzi_posthoc | typical | 7 | 64.55 |
| mzi_posthoc | typical | 8 | 67.60 |
| mzi_posthoc | typical | 10 | 68.55 |
| mzi_posthoc | typical | 32 | 68.15 |
| mzi_qat | harsh | 4 | 11.40 |
| mzi_qat | harsh | 5 | 61.20 |
| mzi_qat | harsh | 6 | 47.25 |
| mzi_qat | harsh | 7 | 48.40 |
| mzi_qat | harsh | 8 | 51.90 |
| mzi_qat | harsh | 10 | 52.10 |
| mzi_qat | harsh | 32 | 52.10 |
| mzi_posthoc | harsh | 4 | 14.75 |
| mzi_posthoc | harsh | 5 | 33.00 |
| mzi_posthoc | harsh | 6 | 44.25 |
| mzi_posthoc | harsh | 7 | 44.80 |
| mzi_posthoc | harsh | 8 | 41.35 |
| mzi_posthoc | harsh | 10 | 45.25 |
| mzi_posthoc | harsh | 32 | 45.00 |

### phase_noise

| Method | Regime | Parameter | Chip accuracy % |
|---|---|---:|---:|
| mzi_qat | typical | 0.0 | 57.70 |
| mzi_qat | typical | 0.01 | 66.90 |
| mzi_qat | typical | 0.02 | 69.50 |
| mzi_qat | typical | 0.05 | 45.50 |
| mzi_qat | typical | 0.1 | 30.95 |
| mzi_posthoc | typical | 0.0 | 59.60 |
| mzi_posthoc | typical | 0.01 | 66.70 |
| mzi_posthoc | typical | 0.02 | 70.45 |
| mzi_posthoc | typical | 0.05 | 50.75 |
| mzi_posthoc | typical | 0.1 | 32.25 |
| mzi_qat | harsh | 0.0 | 12.75 |
| mzi_qat | harsh | 0.01 | 13.80 |
| mzi_qat | harsh | 0.02 | 34.55 |
| mzi_qat | harsh | 0.05 | 61.20 |
| mzi_qat | harsh | 0.1 | 42.05 |
| mzi_posthoc | harsh | 0.0 | 26.05 |
| mzi_posthoc | harsh | 0.01 | 37.15 |
| mzi_posthoc | harsh | 0.02 | 38.65 |
| mzi_posthoc | harsh | 0.05 | 33.00 |
| mzi_posthoc | harsh | 0.1 | 30.50 |


## Table E. Phase-parameter budgets for Reck embedding vs rectangular CG mesh

| Layer | Shape (D×C) | Dense weights DC | Reck phases (M4) | Reck/DC | Rectangular CG phases |
|---|---|---:|---:|---:|---:|
| CNN W1 | 32×28 | 896 | 902 | 1.01× | 896 |
| CNN W2 | 289×64 | 18496 | 43696 | 2.36× | 18496 |
| CNN W3 | 577×128 | 73856 | 174432 | 2.36× | 73856 |
| CNN readout | 2049×10 | 20490 | 2098231 | 102.40× | 20490 |
| MLP L1 | 64×32 | 2048 | 2544 | 1.24× | 2048 |
| MLP L2 | 32×16 | 512 | 632 | 1.23× | 512 |


## Table F. Reck mesh matrix error vs phase quantisation and thermal noise

| n modes | phase bits | thermal σφ (rad) | rel. matrix error | orthogonality error |
|---:|---:|---:|---:|---:|
| 16 | 4 | 0.000 | 0.4208 | 8.10e-07 |
| 16 | 4 | 0.010 | 0.4060 | 7.48e-07 |
| 16 | 4 | 0.020 | 0.4060 | 7.48e-07 |
| 16 | 4 | 0.050 | 0.4763 | 9.63e-07 |
| 16 | 5 | 0.000 | 0.2180 | 8.49e-07 |
| 16 | 5 | 0.010 | 0.2028 | 9.35e-07 |
| 16 | 5 | 0.020 | 0.2171 | 9.24e-07 |
| 16 | 5 | 0.050 | 0.3138 | 9.38e-07 |
| 16 | 6 | 0.000 | 0.0963 | 1.19e-06 |
| 16 | 6 | 0.010 | 0.1036 | 1.20e-06 |
| 16 | 6 | 0.020 | 0.1486 | 1.37e-06 |
| 16 | 6 | 0.050 | 0.2107 | 1.18e-06 |
| 16 | 8 | 0.000 | 0.0264 | 8.12e-07 |
| 16 | 8 | 0.010 | 0.0500 | 8.37e-07 |
| 16 | 8 | 0.020 | 0.0764 | 1.07e-06 |
| 16 | 8 | 0.050 | 0.1951 | 9.61e-07 |
| 16 | 10 | 0.000 | 0.0067 | 1.02e-06 |
| 16 | 10 | 0.010 | 0.0387 | 8.28e-07 |
| 16 | 10 | 0.020 | 0.0767 | 9.34e-07 |
| 16 | 10 | 0.050 | 0.1903 | 8.08e-07 |
| 32 | 4 | 0.000 | 0.6073 | 1.96e-06 |
| 32 | 4 | 0.010 | 0.6037 | 1.85e-06 |
| 32 | 4 | 0.020 | 0.6016 | 1.94e-06 |
| 32 | 4 | 0.050 | 0.6513 | 1.82e-06 |
| 32 | 5 | 0.000 | 0.2971 | 1.85e-06 |
| 32 | 5 | 0.010 | 0.3036 | 1.85e-06 |
| 32 | 5 | 0.020 | 0.3406 | 1.89e-06 |
| 32 | 5 | 0.050 | 0.4324 | 1.75e-06 |
| 32 | 6 | 0.000 | 0.1501 | 2.67e-06 |
| 32 | 6 | 0.010 | 0.1604 | 2.56e-06 |
| 32 | 6 | 0.020 | 0.1938 | 2.68e-06 |
| 32 | 6 | 0.050 | 0.3003 | 2.56e-06 |
| 32 | 8 | 0.000 | 0.0365 | 2.00e-06 |
| 32 | 8 | 0.010 | 0.0706 | 1.86e-06 |
| 32 | 8 | 0.020 | 0.1149 | 1.72e-06 |
| 32 | 8 | 0.050 | 0.2813 | 1.72e-06 |
| 32 | 10 | 0.000 | 0.0100 | 1.81e-06 |
| 32 | 10 | 0.010 | 0.0565 | 2.27e-06 |
| 32 | 10 | 0.020 | 0.1127 | 1.95e-06 |
| 32 | 10 | 0.050 | 0.2768 | 1.81e-06 |
| 64 | 4 | 0.000 | 0.8123 | 4.67e-06 |
| 64 | 4 | 0.010 | 0.8144 | 4.66e-06 |
| 64 | 4 | 0.020 | 0.8146 | 4.68e-06 |
| 64 | 4 | 0.050 | 0.8362 | 4.68e-06 |
| 64 | 5 | 0.000 | 0.4138 | 3.98e-06 |
| 64 | 5 | 0.010 | 0.4264 | 4.01e-06 |
| 64 | 5 | 0.020 | 0.4565 | 3.93e-06 |
| 64 | 5 | 0.050 | 0.5637 | 3.96e-06 |
| 64 | 6 | 0.000 | 0.2255 | 5.82e-06 |
| 64 | 6 | 0.010 | 0.2395 | 5.88e-06 |
| 64 | 6 | 0.020 | 0.2790 | 6.05e-06 |
| 64 | 6 | 0.050 | 0.4571 | 6.30e-06 |
| 64 | 8 | 0.000 | 0.0548 | 3.96e-06 |
| 64 | 8 | 0.010 | 0.0981 | 4.04e-06 |
| 64 | 8 | 0.020 | 0.1712 | 3.57e-06 |
| 64 | 8 | 0.050 | 0.3941 | 3.82e-06 |
| 64 | 10 | 0.000 | 0.0143 | 3.88e-06 |
| 64 | 10 | 0.010 | 0.0825 | 3.91e-06 |
| 64 | 10 | 0.020 | 0.1606 | 3.80e-06 |
| 64 | 10 | 0.050 | 0.3935 | 3.69e-06 |
