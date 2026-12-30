# Noise-model and MZI phase-domain tables

Generated programmatically from CSV artefacts in `results/noise_mzi_benchmark/` (GPU runs; reduced CPU pilot is archived in `results/noise_mzi_benchmark_cpu_pilot/`).


## Table A1. CNN fine-tuning: legacy Gaussian vs thermal+shot noise — mnist (3 seeds, full train/test)

| Method | old_typical | new_typical | old_harsh | new_harsh |
|---|---:|---:|---:|---:|
| offchip_adam | 94.51 ± 1.45 | 94.55 ± 1.25 | 66.76 ± 11.64 | 66.29 ± 11.68 |
| ft_qat | 98.30 ± 0.16 | 98.17 ± 0.06 | 97.46 ± 0.09 | 97.35 ± 0.07 |
| ft_lm | 97.06 ± 0.17 | 97.01 ± 0.22 | 95.53 ± 0.48 | 94.72 ± 1.47 |
| hybrid_de | 96.98 ± 0.18 | 96.84 ± 0.14 | 95.39 ± 0.24 | 95.06 ± 0.50 |
| ft_de_orth | 95.60 ± 0.11 | 95.50 ± 0.20 | 92.89 ± 0.49 | 92.86 ± 1.40 |


## Table A2. CNN fine-tuning: legacy Gaussian vs thermal+shot noise — cifar10 (3 seeds, full train/test)

| Method | old_typical | new_typical | old_harsh | new_harsh |
|---|---:|---:|---:|---:|
| offchip_adam | 43.44 ± 2.62 | 43.87 ± 2.76 | 28.85 ± 0.20 | 28.99 ± 0.23 |
| ft_qat | 59.55 ± 0.67 | 59.33 ± 0.37 | 53.28 ± 0.16 | 53.24 ± 0.25 |
| ft_lm | 57.45 ± 0.33 | 57.67 ± 0.41 | 52.36 ± 0.73 | 52.63 ± 0.53 |
| hybrid_de | 57.26 ± 0.55 | 57.78 ± 0.35 | 52.17 ± 1.33 | 52.10 ± 2.07 |
| ft_de_orth | 50.91 ± 0.76 | 50.85 ± 0.81 | 47.49 ± 1.10 | 47.80 ± 1.10 |


### Cross-noise evaluation (trained on one detector model, evaluated on the other)

| Dataset | Method | Regime | Trained chip % | Cross-noise % | |Δ|, п.п. | Ideal % |
|---|---|---|---:|---:|---:|---:|
| mnist | offchip_adam | old_typical | 94.51 ± 1.45 | 94.55 ± 1.25 | 0.04 | 98.50 |
| mnist | offchip_adam | new_typical | 94.55 ± 1.25 | 94.51 ± 1.45 | 0.04 | 98.50 |
| mnist | offchip_adam | old_harsh | 66.76 ± 11.64 | 66.29 ± 11.68 | 0.48 | 98.50 |
| mnist | offchip_adam | new_harsh | 66.29 ± 11.68 | 66.76 ± 11.64 | 0.48 | 98.50 |
| mnist | ft_qat | old_typical | 98.30 ± 0.16 | 98.25 ± 0.06 | 0.05 | 97.30 |
| mnist | ft_qat | new_typical | 98.17 ± 0.06 | 98.16 ± 0.05 | 0.01 | 97.23 |
| mnist | ft_qat | old_harsh | 97.46 ± 0.09 | 97.37 ± 0.17 | 0.09 | 94.14 |
| mnist | ft_qat | new_harsh | 97.35 ± 0.07 | 97.44 ± 0.06 | 0.09 | 94.10 |
| mnist | ft_lm | old_typical | 97.06 ± 0.17 | 97.06 ± 0.22 | 0.00 | 97.23 |
| mnist | ft_lm | new_typical | 97.01 ± 0.22 | 97.02 ± 0.17 | 0.01 | 97.24 |
| mnist | ft_lm | old_harsh | 95.53 ± 0.48 | 95.48 ± 0.42 | 0.05 | 95.87 |
| mnist | ft_lm | new_harsh | 94.72 ± 1.47 | 94.84 ± 1.39 | 0.12 | 95.77 |
| mnist | hybrid_de | old_typical | 96.98 ± 0.18 | 96.90 ± 0.16 | 0.08 | 97.24 |
| mnist | hybrid_de | new_typical | 96.84 ± 0.14 | 96.91 ± 0.13 | 0.07 | 97.20 |
| mnist | hybrid_de | old_harsh | 95.39 ± 0.24 | 95.38 ± 0.17 | 0.01 | 95.42 |
| mnist | hybrid_de | new_harsh | 95.06 ± 0.50 | 95.00 ± 0.49 | 0.06 | 95.25 |
| mnist | ft_de_orth | old_typical | 95.60 ± 0.11 | 95.63 ± 0.06 | 0.02 | 94.78 |
| mnist | ft_de_orth | new_typical | 95.50 ± 0.20 | 95.56 ± 0.16 | 0.06 | 95.03 |
| mnist | ft_de_orth | old_harsh | 92.89 ± 0.49 | 92.73 ± 0.39 | 0.16 | 90.72 |
| mnist | ft_de_orth | new_harsh | 92.86 ± 1.40 | 93.00 ± 1.43 | 0.14 | 90.55 |
| cifar10 | offchip_adam | old_typical | 43.44 ± 2.62 | 43.87 ± 2.76 | 0.43 | 62.35 |
| cifar10 | offchip_adam | new_typical | 43.87 ± 2.76 | 43.44 ± 2.62 | 0.43 | 62.35 |
| cifar10 | offchip_adam | old_harsh | 28.85 ± 0.20 | 28.99 ± 0.23 | 0.14 | 62.35 |
| cifar10 | offchip_adam | new_harsh | 28.99 ± 0.23 | 28.85 ± 0.20 | 0.14 | 62.35 |
| cifar10 | ft_qat | old_typical | 59.55 ± 0.67 | 59.59 ± 0.38 | 0.04 | 52.79 |
| cifar10 | ft_qat | new_typical | 59.33 ± 0.37 | 59.20 ± 0.59 | 0.13 | 52.46 |
| cifar10 | ft_qat | old_harsh | 53.28 ± 0.16 | 53.44 ± 0.10 | 0.16 | 42.96 |
| cifar10 | ft_qat | new_harsh | 53.24 ± 0.25 | 53.18 ± 0.06 | 0.06 | 43.20 |
| cifar10 | ft_lm | old_typical | 57.45 ± 0.33 | 57.81 ± 0.21 | 0.36 | 59.69 |
| cifar10 | ft_lm | new_typical | 57.67 ± 0.41 | 57.28 ± 0.58 | 0.39 | 59.69 |
| cifar10 | ft_lm | old_harsh | 52.36 ± 0.73 | 52.19 ± 0.50 | 0.17 | 54.41 |
| cifar10 | ft_lm | new_harsh | 52.63 ± 0.53 | 52.54 ± 0.66 | 0.10 | 54.69 |
| cifar10 | hybrid_de | old_typical | 57.26 ± 0.55 | 57.55 ± 0.50 | 0.29 | 59.40 |
| cifar10 | hybrid_de | new_typical | 57.78 ± 0.35 | 57.48 ± 0.44 | 0.29 | 59.25 |
| cifar10 | hybrid_de | old_harsh | 52.17 ± 1.33 | 52.31 ± 1.70 | 0.14 | 53.72 |
| cifar10 | hybrid_de | new_harsh | 52.10 ± 2.07 | 52.00 ± 1.68 | 0.11 | 53.82 |
| cifar10 | ft_de_orth | old_typical | 50.91 ± 0.76 | 50.94 ± 0.85 | 0.03 | 51.79 |
| cifar10 | ft_de_orth | new_typical | 50.85 ± 0.81 | 50.51 ± 0.89 | 0.34 | 52.03 |
| cifar10 | ft_de_orth | old_harsh | 47.49 ± 1.10 | 47.86 ± 0.92 | 0.37 | 46.10 |
| cifar10 | ft_de_orth | new_harsh | 47.80 ± 1.10 | 47.29 ± 1.36 | 0.51 | 46.22 |


## Table B. Heteroscedastic detector noise across CNN layers (typical chip)

| Dataset | Layer | mean |z| | p50 |z| | p90 |z| | p99 |z| | Legacy σ | New mean σ | New p10–p90 σ | New p99 σ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | 1 | 1.140 | 1.042 | 2.411 | 3.365 | 0.100 | 0.111 | 0.081–0.145 | 0.165 |
| mnist | 2 | 1.152 | 0.890 | 2.403 | 4.823 | 0.100 | 0.111 | 0.081–0.145 | 0.191 |
| mnist | 3 | 1.589 | 1.140 | 3.645 | 7.222 | 0.100 | 0.121 | 0.083–0.170 | 0.228 |
| cifar10 | 1 | 0.439 | 0.332 | 0.969 | 1.800 | 0.100 | 0.091 | 0.078–0.109 | 0.131 |
| cifar10 | 2 | 0.508 | 0.386 | 1.094 | 2.163 | 0.100 | 0.094 | 0.078–0.113 | 0.140 |
| cifar10 | 3 | 0.753 | 0.583 | 1.612 | 3.018 | 0.100 | 0.101 | 0.080–0.127 | 0.158 |


## Table C. MZI phase-domain training (8×8 MNIST MLP, run_mode=gpu_extended, epochs=15)

| Method | ideal | typical | harsh |
|---|---:|---:|---:|
| w_adam_ideal | 85.73 ± 1.11 | 79.79 ± 2.46 | 66.89 ± 2.26 |
| w_qat | 85.73 ± 1.11 | 83.50 ± 0.58 | 80.80 ± 1.42 |
| mzi_posthoc | 85.73 ± 1.11 | 58.49 ± 14.80 | 37.65 ± 10.61 |
| mzi_qat | 84.41 ± 1.22 | 76.23 ± 1.96 | 73.01 ± 2.44 |

Epoch time (s):

| Method | ideal | typical | harsh |
|---|---:|---:|---:|
| w_adam_ideal | 0.23 | 1.30 | 1.34 |
| w_qat | 0.21 | 1.37 | 1.43 |
| mzi_posthoc | 0.00 | 0.00 | 0.00 |
| mzi_qat | 5.92 | 7.10 | 7.21 |


## Table D. Phase-shifter quantisation and thermal-phase-noise sensitivity


### phase_bits

| Method | Regime | Parameter | Chip accuracy % |
|---|---|---:|---:|
| mzi_qat | typical | 4 | 29.95 |
| mzi_qat | typical | 5 | 64.53 |
| mzi_qat | typical | 6 | 74.70 |
| mzi_qat | typical | 7 | 77.00 |
| mzi_qat | typical | 8 | 78.41 |
| mzi_qat | typical | 10 | 79.31 |
| mzi_qat | typical | 32 | 79.42 |
| mzi_posthoc | typical | 4 | 26.74 |
| mzi_posthoc | typical | 5 | 52.63 |
| mzi_posthoc | typical | 6 | 42.16 |
| mzi_posthoc | typical | 7 | 69.59 |
| mzi_posthoc | typical | 8 | 73.13 |
| mzi_posthoc | typical | 10 | 72.49 |
| mzi_posthoc | typical | 32 | 72.65 |
| mzi_qat | harsh | 4 | 30.44 |
| mzi_qat | harsh | 5 | 73.43 |
| mzi_qat | harsh | 6 | 57.97 |
| mzi_qat | harsh | 7 | 60.84 |
| mzi_qat | harsh | 8 | 62.51 |
| mzi_qat | harsh | 10 | 63.60 |
| mzi_qat | harsh | 32 | 63.52 |
| mzi_posthoc | harsh | 4 | 26.13 |
| mzi_posthoc | harsh | 5 | 27.91 |
| mzi_posthoc | harsh | 6 | 55.01 |
| mzi_posthoc | harsh | 7 | 47.30 |
| mzi_posthoc | harsh | 8 | 57.79 |
| mzi_posthoc | harsh | 10 | 56.18 |
| mzi_posthoc | harsh | 32 | 56.00 |

### phase_noise

| Method | Regime | Parameter | Chip accuracy % |
|---|---|---:|---:|
| mzi_qat | typical | 0.0 | 73.37 |
| mzi_qat | typical | 0.01 | 76.44 |
| mzi_qat | typical | 0.02 | 74.70 |
| mzi_qat | typical | 0.05 | 58.10 |
| mzi_qat | typical | 0.1 | 44.67 |
| mzi_posthoc | typical | 0.0 | 75.38 |
| mzi_posthoc | typical | 0.01 | 69.18 |
| mzi_posthoc | typical | 0.02 | 42.16 |
| mzi_posthoc | typical | 0.05 | 44.31 |
| mzi_posthoc | typical | 0.1 | 18.39 |
| mzi_qat | harsh | 0.0 | 35.90 |
| mzi_qat | harsh | 0.01 | 44.22 |
| mzi_qat | harsh | 0.02 | 55.69 |
| mzi_qat | harsh | 0.05 | 73.43 |
| mzi_qat | harsh | 0.1 | 33.88 |
| mzi_posthoc | harsh | 0.0 | 62.81 |
| mzi_posthoc | harsh | 0.01 | 58.88 |
| mzi_posthoc | harsh | 0.02 | 58.76 |
| mzi_posthoc | harsh | 0.05 | 27.91 |
| mzi_posthoc | harsh | 0.1 | 28.69 |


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
| 16 | 4 | 0.000 | 0.4208 | 1.01e-06 |
| 16 | 4 | 0.010 | 0.4060 | 9.26e-07 |
| 16 | 4 | 0.020 | 0.4060 | 9.26e-07 |
| 16 | 4 | 0.050 | 0.4763 | 1.03e-06 |
| 16 | 5 | 0.000 | 0.2180 | 1.62e-06 |
| 16 | 5 | 0.010 | 0.2028 | 1.29e-06 |
| 16 | 5 | 0.020 | 0.2171 | 1.31e-06 |
| 16 | 5 | 0.050 | 0.3138 | 1.28e-06 |
| 16 | 6 | 0.000 | 0.0963 | 1.69e-06 |
| 16 | 6 | 0.010 | 0.1036 | 1.75e-06 |
| 16 | 6 | 0.020 | 0.1486 | 1.66e-06 |
| 16 | 6 | 0.050 | 0.2107 | 1.57e-06 |
| 16 | 8 | 0.000 | 0.0264 | 1.38e-06 |
| 16 | 8 | 0.010 | 0.0500 | 1.38e-06 |
| 16 | 8 | 0.020 | 0.0764 | 1.57e-06 |
| 16 | 8 | 0.050 | 0.1951 | 1.34e-06 |
| 16 | 10 | 0.000 | 0.0067 | 1.55e-06 |
| 16 | 10 | 0.010 | 0.0387 | 1.74e-06 |
| 16 | 10 | 0.020 | 0.0767 | 1.57e-06 |
| 16 | 10 | 0.050 | 0.1903 | 1.69e-06 |
| 32 | 4 | 0.000 | 0.6073 | 2.26e-06 |
| 32 | 4 | 0.010 | 0.6037 | 2.69e-06 |
| 32 | 4 | 0.020 | 0.6016 | 2.84e-06 |
| 32 | 4 | 0.050 | 0.6513 | 2.85e-06 |
| 32 | 5 | 0.000 | 0.2971 | 3.17e-06 |
| 32 | 5 | 0.010 | 0.3036 | 3.50e-06 |
| 32 | 5 | 0.020 | 0.3406 | 3.32e-06 |
| 32 | 5 | 0.050 | 0.4324 | 3.25e-06 |
| 32 | 6 | 0.000 | 0.1501 | 4.19e-06 |
| 32 | 6 | 0.010 | 0.1604 | 4.41e-06 |
| 32 | 6 | 0.020 | 0.1938 | 4.14e-06 |
| 32 | 6 | 0.050 | 0.3003 | 4.28e-06 |
| 32 | 8 | 0.000 | 0.0365 | 3.38e-06 |
| 32 | 8 | 0.010 | 0.0706 | 3.70e-06 |
| 32 | 8 | 0.020 | 0.1149 | 3.41e-06 |
| 32 | 8 | 0.050 | 0.2813 | 3.71e-06 |
| 32 | 10 | 0.000 | 0.0100 | 3.69e-06 |
| 32 | 10 | 0.010 | 0.0565 | 4.03e-06 |
| 32 | 10 | 0.020 | 0.1127 | 3.93e-06 |
| 32 | 10 | 0.050 | 0.2768 | 4.20e-06 |
| 64 | 4 | 0.000 | 0.8123 | 7.21e-06 |
| 64 | 4 | 0.010 | 0.8144 | 7.34e-06 |
| 64 | 4 | 0.020 | 0.8146 | 7.17e-06 |
| 64 | 4 | 0.050 | 0.8362 | 7.49e-06 |
| 64 | 5 | 0.000 | 0.4138 | 8.35e-06 |
| 64 | 5 | 0.010 | 0.4264 | 8.60e-06 |
| 64 | 5 | 0.020 | 0.4565 | 8.33e-06 |
| 64 | 5 | 0.050 | 0.5637 | 8.44e-06 |
| 64 | 6 | 0.000 | 0.2255 | 1.12e-05 |
| 64 | 6 | 0.010 | 0.2395 | 1.11e-05 |
| 64 | 6 | 0.020 | 0.2790 | 1.06e-05 |
| 64 | 6 | 0.050 | 0.4571 | 1.12e-05 |
| 64 | 8 | 0.000 | 0.0548 | 9.37e-06 |
| 64 | 8 | 0.010 | 0.0981 | 9.49e-06 |
| 64 | 8 | 0.020 | 0.1712 | 9.92e-06 |
| 64 | 8 | 0.050 | 0.3941 | 9.56e-06 |
| 64 | 10 | 0.000 | 0.0143 | 1.05e-05 |
| 64 | 10 | 0.010 | 0.0825 | 1.12e-05 |
| 64 | 10 | 0.020 | 0.1606 | 1.12e-05 |
| 64 | 10 | 0.050 | 0.3935 | 1.10e-05 |
