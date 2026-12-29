# Release v1.1.0 — Realistic thermal+shot detector noise and direct MZI phase-angle training

Release date: 2026-12-30

This release extends the v1.0.0 photonic in-situ learning study (DE-ΔY) with a
physically more accurate photodetector noise model and a direct phase-angle
parameterisation of MZI meshes, together with new CPU pilot benchmarks, tests,
figures and article `paper/manuscript_de_v6.md`.

## Highlights

- **Thermal + shot noise model** (`src/photonic_noise.py`, `src/photonic_hw.py`):
  `σ²(z) = σ_th² + σ_shot² (P_ref + p_scale |z|)`.
  Calibrated `ideal/light/typical/harsh` regimes, exact Poisson option,
  realistic evaluation/prediction, and optional `noise_cfg` integration into
  DE-ΔY, LM-ΔY, QAT, DFA, Sliding Window and the benchmark runner (legacy
  behaviour is preserved when `noise_cfg=None`).
- **MZI phase-domain layers** (`src/mzi.py`): Reck/Givens mesh angles,
  exact `SO(n)` decomposition, SVD factorisation into MZI phases, phase-DAC
  quantisation with STE, thermal phase offsets, and phase-error diagnostics.
- **New article** `paper/manuscript_de_v6.md` (Russian text, English
  title/abstract) with new appendices and references.
- **New tests** `tests/test_noise_mzi.py`.
- **New results** in `results/noise_mzi_benchmark/` and figures
  `results/figures/fig_noise*.png`, `fig_mzi*.png`.

## Pilot results (CPU, reduced budget)

- Realistic thermal+shot noise gives heteroscedastic `σ(z)` (typical p10–p90
  0.081–0.145, p99 up to 0.185 vs legacy constant 0.10); on the CNN fine-tuning
  pilot QAT reaches 80.20/76.47% (`typical`/`harsh`), Off-chip Adam 71.50/63.53%,
  with ≤0.54 pp shift vs legacy Gaussian and 0.25 pp mean cross-noise mismatch.
- Direct MZI Phase-QAT reaches 68.07/62.07% (`typical`/`harsh`) vs post-hoc SVD
  MZI mapping 60.23/38.45% and dense QAT 75.35/71.88%; Reck mesh phase errors
  preserve orthogonality to ~1e-6 while rotating the matrix; see
  `results/noise_mzi_benchmark/noise_mzi_tables.md` and
  `paper/manuscript_de_v6.md` for the full tables and caveats.

## Backward compatibility

- Legacy v5 results in `results/de_benchmark/` etc. are unchanged.
- All existing tests pass; new `noise_cfg` defaults to `None`, reproducing the
  previous homoscedastic Gaussian simulator.

## Reproduction

See Appendix A of `paper/manuscript_de_v6.md` and the Quick start section of
`README.md`.
