# Release v1.2.0 — GPU rerun of v6 noise/MZI study and Obsidian PDF

Release date: 2026-12-30

This release extends v1.1.0 with full/extended GPU experiments on NVIDIA RTX 2070
(JAX 0.6.2/CUDA), updates article v6, and adds its Obsidian PDF export.

## Highlights

- **Full GPU CNN noise-model experiment** (CIFAR-10 and MNIST, full 50k/60k
  train and 10k test, 3 seeds, 15 epochs Off-chip Adam + 3 epochs fine-tuning,
  batch 512, 5 methods, old Gaussian vs thermal+shot, cross-noise evaluation).
  New thermal+shot model shifts accuracy by mean |Δ| 0.23 pp (range −0.81…+0.52 pp),
  preserves method ordering; cross-noise mismatch mean 0.17 pp, max 0.51 pp;
  legacy-Gaussian control reproduces v5 within ≤0.6 pp.
- **Extended GPU MZI phase-domain experiment** (8×8 MNIST MLP, 12 000 train /
  10 000 test, 3 seeds, 15 epochs): `typical`/`harsh` dense QAT 83.50/80.80%,
  Phase-QAT 76.23/73.01%, post-hoc SVD MZI 58.49/37.65%, dense ideal 79.79/66.89%.
  Phase-QAT recovers +17.74/+35.36 pp over post-hoc SVD, beats dense ideal on
  harsh (+6.12 pp), trails dense QAT by 7.27/7.79 pp, ≈5× epoch time.
- **Updated v6 article** `paper/manuscript_de_v6.md` (+ version history v1→v6,
  GPU results in abstract/sections/appendices) and **Obsidian PDF**
  `paper/manuscript_de_v6.pdf`.
- **New artefacts**: `results/noise_mzi_benchmark/` (GPU consolidated),
  `results/noise_mzi_benchmark_cpu_pilot/` (archived v1.1.0 CPU pilot),
  `results/gpu_noise_cnn_{mnist,cifar}/`, `results/gpu_noise_mzi/`, updated
  figures and scripts.

## Backward compatibility

- v5 full GPU benchmark results and v5 manuscript are unchanged.
- All tests pass: `test_noise_mzi.py` (6), `test_de_solvers.py` (5),
  `test_residual.py` (3); legacy equivalence 59/59 PASS.
