# Changelog

## v1.2.4 — 2026-12-30

### Added
- Two Zenodo preprints (Publication → Preprint, bilingual EN+RU PDFs):
  - v5: DOI 10.5281/zenodo.25782065 (https://doi.org/10.5281/zenodo.25782065)
  - v6: DOI 10.5281/zenodo.25782162 (https://doi.org/10.5281/zenodo.25782162)
- Explicit author block (Alexander Sukhanov, Independent Researcher), date,
  GitHub repository link, software concept DOI, licence line and "How to cite"
  added to all four article editions (v5/v6, RU/EN); all four PDFs regenerated
  via Obsidian with `1.css`.
- `.zenodo.json` and `README.md` updated with preprint DOI links.

### Changed
- `CITATION.cff` version 1.2.4; `RELEASE_NOTES_v1.2.4.md`.

### Unchanged
- Code, experiments and numerical results are unchanged from v1.2.3.

## v1.2.3 — 2026-12-30

### Added
- Direct clickable links to all four article PDFs and Markdown sources in
  `.zenodo.json` description and GitHub release body (v6 EN/RU, v5 EN/RU).
- Russian summary of the method and key results in Zenodo description.
- `related_identifiers` entries linking the software record to each article PDF
  (`isDocumentedBy`).
- `RELEASE_NOTES_v1.2.3.md`.

### Unchanged
- Code, data and article files are identical to v1.2.1/v1.2.2.

## v1.2.2 — 2026-12-30

### Added
- Rich Zenodo/release metadata: `.zenodo.json` with full scientific abstract,
  version history results, keywords, creators, related identifiers and links;
  `RELEASE_NOTES_v1.2.2.md` with the complete bilingual research summary.
- GitHub release description rewritten as a scientific abstract and results
  summary across v5 and v6 (instead of a change-log announcement).

### Unchanged
- Code, data and article files are identical to v1.2.1.

## v1.2.1 — 2026-12-30

### Added
- **English editions** of articles v5 and v6: `paper/manuscript_de_v5_en.md`,
  `paper/manuscript_de_v6_en.md`.
- **Obsidian PDFs** for all four editions, generated with snippet `1.css`
  (justified text, first-line indent, compact tables):
  `paper/manuscript_de_v5.pdf`, `paper/manuscript_de_v5_en.pdf`,
  `paper/manuscript_de_v6.pdf`, `paper/manuscript_de_v6_en.pdf`.
- `paper/obsidian_snippet_1.css` documenting the PDF layout.
- `RELEASE_NOTES_v1.2.1.md`.

### Changed
- `README.md`, `CITATION.cff`: links to bilingual md/PDF editions and version 1.2.1.

## v1.2.0 — 2026-12-30

### Added
- **Full GPU CNN noise-model experiment** (CIFAR-10 and MNIST, full train/test,
  3 seeds, 15+3 epochs, batch 512, 5 methods, old Gaussian vs new thermal+shot,
  cross-noise evaluation): `results/gpu_noise_cnn_{mnist,cifar}/`,
  consolidated in `results/noise_mzi_benchmark/realistic_cnn_gpu_*.csv`.
- **Extended GPU MZI phase-domain experiment** (8×8 MNIST MLP, 12 000 train /
  10 000 test, 3 seeds, 15 epochs): `results/gpu_noise_mzi/`,
  consolidated in `results/noise_mzi_benchmark/mzi_pilot_*.csv`.
- **v6 article PDF export** via Obsidian: `paper/manuscript_de_v6.pdf`.
- **Version history v1→v6** and GPU-updated abstract/results/discussion/
  limitations/conclusion/appendices in `paper/manuscript_de_v6.md`.
- Archived original reduced-budget CPU pilot in
  `results/noise_mzi_benchmark_cpu_pilot/`.
- `RELEASE_NOTES_v1.2.0.md`.

### Changed
- `run_realistic_cnn_pilot.py`: `--dataset mnist|cifar10`, full-dataset mode
  (`--train-size 0 --test-size 0`), dynamic dataset labels.
- `run_noise_mzi_pilot.py`: JAX 0.6.x compatibility, full-test/full-train
  options (`--train-size 0 --test-size 0`), `--run-mode`.
- `scripts/build_noise_mzi_tables.py`, `plot_noise_mzi_figures.py`: support
  GPU dual-dataset results and archived CPU pilot paths.
- Updated figures `fig_noise*.png`, `fig_mzi*.png`; README/CITATION for v1.2.0.

### Unchanged
- All v5 full GPU benchmark results and v5 manuscript.

## v1.1.0 — 2026-12-30

### Added
- **Realistic photodetector noise model** (`src/photonic_noise.py`,
  `detector_noise` / `forward_photonic_custom(..., noise_cfg=...)`):
  thermal (Johnson–Nyquist / TIA) noise floor plus signal-dependent shot noise
  with variance `σ²(z) = σ_th² + σ_shot² (P_ref + p_scale |z|)`, calibrated
  realistic regimes (`ideal`, `light`, `typical`, `harsh`), an optional exact
  Poisson branch sampler, realistic prediction/evaluation helpers, and
  backward-compatible integration with DE-ΔY, LM-ΔY, QAT, DFA, Sliding Window.
- **Direct MZI phase-angle parameterisation** (`src/mzi.py`): Reck/Givens
  mesh `θ -> U(θ)`, exact `SO(n)` decomposition, SVD factorisation
  `W = U(θ_U)[:, :C] diag(σ) V(θ_V)^T`, phase-DAC quantisation with STE,
  static thermal phase offsets/jitter, and phase-error diagnostics.
- **Pilot experiments** (`run_noise_mzi_pilot.py`, `run_realistic_cnn_pilot.py`)
  and results in `results/noise_mzi_benchmark/`:
  - CNN 3-epoch fine-tuning pilot comparing legacy Gaussian noise vs
    thermal+shot noise with cross-noise evaluation;
  - 8×8 MNIST MZI MLP pilot comparing dense ideal/QAT, post-hoc SVD MZI
    mapping and direct Phase-QAT;
  - phase-bit / thermal-phase-noise sensitivity sweep and Reck mesh
    diagnostics.
- **New article** `paper/manuscript_de_v6.md` (Russian, English title/abstract)
  extending `paper/manuscript_de_v5.md`; new figures `fig_noise1_model.png`,
  `fig_noise2_cnn_pilot.png`, `fig_mzi1_pilot.png`,
  `fig_mzi2_sensitivity.png`, `fig_mzi3_mesh_error.png`.
- **Tests** `tests/test_noise_mzi.py` (noise variance/heteroscedasticity,
  legacy compatibility, Reck round-trip, SVD factorisation, phase STE and
  unitarity preservation).
- **Tooling**: `scripts/build_noise_mzi_tables.py`,
  `plot_noise_mzi_figures.py`.

### Changed
- `src/photonic_hw.py`: optional realistic noise path; legacy path unchanged.
- `src/solvers.py`, `src/de_solvers.py`, `src/baselines.py`: optional
  `noise_cfg` argument threaded through step factories.
- `run_de_benchmark.py`: optional per-regime `noise_cfg` support in training
  and evaluation (legacy regimes behave exactly as before).
- `README.md`, `CITATION.cff`: updated for v1.1.0.

### Unchanged
- All v5 full GPU benchmark results in `results/de_benchmark/`,
  `results/finetune_benchmark/`, `results/residual_benchmark/`,
  `results/ema_benchmark/`, `results/mlp_benchmark/`, and the v5 manuscript.
