# Breaking the Linearisation Barrier in In-Situ Photonic Learning

**Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates for In-Situ Training of Photonic Neural Networks**

**Author:** Alexander Sukhanov (Independent Researcher)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![JAX 0.6.2+](https://img.shields.io/badge/JAX-0.6.2%2B-orange.svg)](https://jax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/github/1512632832.svg)](https://doi.org/10.5281/zenodo.25661276)

## Preprints on Zenodo (bilingual: English + Russian PDFs)

- **Article v6 preprint:** Sukhanov, A. (2026). *Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training* (v6 preprint). Zenodo. [https://doi.org/10.5281/zenodo.25782162](https://doi.org/10.5281/zenodo.25782162)
- **Article v5 preprint:** Sukhanov, A. (2026). *Breaking the Linearisation Barrier in In-Situ Photonic Learning: Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates* (v5 preprint). Zenodo. [https://doi.org/10.5281/zenodo.25782065](https://doi.org/10.5281/zenodo.25782065)
- Earlier GitHub release preprint record: [10.5281/zenodo.25661277](https://doi.org/10.5281/zenodo.25661277).

---

## Research initiative and scope

This repository was initiated as a **pilot example of an end-to-end scientific study carried out in tandem with an AI assistant**. The aim of the initiative is to test and demonstrate how a complete research workflow — problem formulation, algorithm design, JAX implementation, GPU experiment orchestration, ablation/tuning, statistical aggregation, plotting, manuscript writing, and AI-use disclosure — can be executed in a hybrid human + AI mode, while keeping every numerical claim traceable to reproducible code and CSV artefacts.

The **human author** defined the research question, scientific protocol, validation criteria and final interpretation (see the article's *AI Assistance Disclosure*), and also proposed the Random Sub-chains idea that improved the earlier LM-ΔY ablation (+2.63 pp and 1.79× faster epochs). An earlier part of the baseline code (the LM-ΔY pipeline) was written with the **Gemini** language model based on the author's ideas; the subsequent DE-ΔY implementation, GPU experiment orchestration, hyperparameter sweeps, aggregation/plotting scripts and manuscript drafts were produced with **OpenCode (DeepSeek V4.1 Flash)**. All numbers in this README and in the article were generated programmatically from full GPU runs; the human author remains responsible for the final content.

---

## Overview

Training photonic/analog neural networks on physical hardware is difficult because of the **Sim-to-Real gap**: weights trained in ideal digital arithmetic (Off-chip Adam) are distorted by limited DAC/phase-shifter bit resolution, static fabrication drift and photodetector noise. The previous in-situ **LM-ΔY** method avoided backpropagation through physical weights but still linearised the upper layers with `jax.vjp`/`jax.jvp` and solved normal equations with conjugate gradients (`cg`).

This repository introduces **In-situ DE-ΔY** (Differential Evolution in Activation Space):

1. For a selected hidden layer, generate a population of **K = 8 antithetic perturbations** `+v_k, -v_k` in activation space (normalised RMS, scale ε).
2. Score every candidate by a **direct forward pass through the real noisy photonic upper layers** (5–6-bit quantisation, 12–18% drift, detector noise). No `jax.vjp`, `jax.jvp`, `jax.grad` or `cg` is used by the DE solver.
3. Select survivors with positive loss gain `ΔL_k > 0` and combine them proportionally to their gain to form a nonlinear target `Y_i^opt`.
4. Update weights analytically with either:
   - **Ridge pseudoinverse** `(X^T X + λI)^-1 X^T Z_target`, or
   - **Orthogonal Procrustes / MZI projection** `W_orth = U V^T` from `SVD(X^T Z_target)` (smooth projection onto the semi-orthogonal manifold, compatible with MZI meshes).
5. Mix updated layer sub-chains stochastically per batch (`top 0.30`, `mid 0.35`, `full 0.35`) to avoid greedy over-training of the top block.

The repository also contains a full comparison of **alternative 3-epoch fine-tuning methods** from the same Off-chip Adam checkpoint, a **residual-shortcut forward-only experiment**, an **EMA transfer/fine-tuning study**, a **standard 5-layer MLP (GIFT 784–500–100–100–10) experiment**, a literature review, and the complete manuscript ([`paper/manuscript_de_v5.md`](paper/manuscript_de_v5.md), PDF: [`paper/manuscript_de_v5.pdf`](paper/manuscript_de_v5.pdf)).

---

## v1.2.0 update: GPU rerun of the v6 noise/MZI study and article PDF

This release extends the v1.1.0 thermal+shot noise and MZI phase-domain study with **full/extended GPU experiments** on an NVIDIA RTX 2070 (JAX 0.6.2/CUDA), updates the **v6 article** ([`paper/manuscript_de_v6.md`](paper/manuscript_de_v6.md)) and adds its Obsidian PDF export ([`paper/manuscript_de_v6.pdf`](paper/manuscript_de_v6.pdf)). The v6 manuscript includes a version history v1→v6 and supersedes the reduced-budget CPU pilot numbers while archiving them in `results/noise_mzi_benchmark_cpu_pilot/`.

1. **Physically motivated photodetector noise** (`src/photonic_noise.py`, `src/photonic_hw.py`):
   thermal Johnson–Nyquist/TIA floor plus signal-dependent shot noise
   `σ²(z) = σ_th² + σ_shot² (P_ref + p_scale |z|)`, calibrated `ideal/light/typical/harsh`
   regimes, optional exact Poisson sampling, and backward-compatible `noise_cfg`
   plumbing through all solvers/evaluation.
   - **Full GPU CNN protocol**: CIFAR-10 (50 000/10 000) and MNIST (60 000/10 000),
     3 seeds `[42,123,777]`, 15 epochs Off-chip Adam + 3 epochs fine-tuning,
     batch 512, all batches, 5 methods, `old_typical/new_typical/old_harsh/new_harsh`
     and cross-noise evaluation.
   - New thermal+shot vs legacy Gaussian: 20 dataset×method×regime pairs give
     mean −0.03 pp, mean |Δ| 0.23 pp, range −0.81…+0.52 pp; method ordering is preserved.
     Cross-noise mismatch: mean 0.17 pp, max 0.51 pp (MNIST 0.10, CIFAR-10 0.23).
     Old-Gaussian controls reproduce v5 within ≤0.6 pp (eval_chunks=8 vs 20).
2. **Direct MZI phase-angle parameterisation** (`src/mzi.py`,
   `run_noise_mzi_pilot.py`): Reck/Givens mesh `θ -> U(θ)`, exact `SO(n)`
   decomposition, SVD factorisation `W = U(θ_U)[:, :C] diag(σ) V(θ_V)^T`,
   phase-DAC quantisation with STE, static thermal phase offsets, diagnostics.
   - **Extended GPU 8×8 MNIST MLP protocol**: 12 000 train / full 10 000 test,
     3 seeds, 15 epochs, batch 256, Adam lr 5e-3.
   - `typical`/`harsh` chip accuracy: dense QAT **83.50/80.80%**, Phase-QAT
     **76.23/73.01%**, post-hoc SVD MZI **58.49/37.65%**, dense ideal **79.79/66.89%**.
     Phase-QAT recovers **+17.74/+35.36 pp** over post-hoc SVD, beats dense ideal
     on `harsh` (+6.12 pp), trails dense QAT by 7.27/7.79 pp and costs ≈5× epoch time.

New artefacts: `results/noise_mzi_benchmark/` (GPU CSVs + tables),
`results/noise_mzi_benchmark_cpu_pilot/` (original CPU pilot),
`results/gpu_noise_cnn_{mnist,cifar}/`, `results/gpu_noise_mzi/`,
`results/figures/fig_noise*.png`, `results/figures/fig_mzi*.png`,
`tests/test_noise_mzi.py` (6 PASS). GPU wall time: 737 s (MNIST) and 671 s
(CIFAR-10) for the full noise CNN run; 1323 s for the extended MZI run.

## v1.2.1 update: bilingual v5/v6 editions and Obsidian PDFs (1.css)

This documentation release adds English editions of articles v5 and v6,
regenerates all four article PDFs with the Obsidian `1.css` typographic snippet
(justified paragraphs, 1.5em first-line indent, compact tables), and publishes
them on GitHub.

- Russian v5: [`paper/manuscript_de_v5.md`](paper/manuscript_de_v5.md) · [`paper/manuscript_de_v5.pdf`](paper/manuscript_de_v5.pdf)
- English v5: [`paper/manuscript_de_v5_en.md`](paper/manuscript_de_v5_en.md) · [`paper/manuscript_de_v5_en.pdf`](paper/manuscript_de_v5_en.pdf)
- Russian v6: [`paper/manuscript_de_v6.md`](paper/manuscript_de_v6.md) · [`paper/manuscript_de_v6.pdf`](paper/manuscript_de_v6.pdf)
- English v6: [`paper/manuscript_de_v6_en.md`](paper/manuscript_de_v6_en.md) · [`paper/manuscript_de_v6_en.pdf`](paper/manuscript_de_v6_en.pdf)
- Obsidian snippet used for the PDF layout: [`paper/obsidian_snippet_1.css`](paper/obsidian_snippet_1.css)

---

---

## Key results (CIFAR-10 and MNIST, 3 seeds, 15 epochs, GPU)

All main experiments were executed on an NVIDIA GeForce RTX 2070 (JAX 0.6.2/CUDA) with seeds `[42, 123, 777]`; values are `mean ± std` test accuracy on the physical chip simulator.

![Robustness to chip degradation](results/figures/fig_de1_robustness.png)

**Headline findings**

- **Breaking the linearisation barrier on degraded chips.** On the harsh chip (5-bit, 18% drift, noise 0.15), In-situ DE-ΔY (Orthogonal/MZI) reaches **46.69 ± 0.52%** on CIFAR-10 vs **42.49 ± 1.62%** for Linear LM-ΔY (**+4.20 pp**), and **90.10 ± 3.43%** on MNIST vs **79.56 ± 7.50%** (**+10.54 pp**). On the ideal chip LM-ΔY is slightly more accurate, delineating the regime where nonlinear forward search pays off.
- **Orthogonal/MZI M-step stabilises hard analog regimes.** On MNIST `harsh`, DE-ΔY Pseudoinverse is unstable (78.59 ± 21.20% due to one seed collapsing), whereas Orthogonal/MZI gives 90.10 ± 3.43%; `light`/`typical` are also improved on CIFAR-10.
- **Hybrid fine-tuning (3 epochs DE-ΔY from Off-chip Adam)** recovers most of the Sim-to-Real gap: CIFAR-10 `typical` 43.40% → **57.39 ± 0.53%**, `harsh` 28.78% → **52.06 ± 1.43%**; MNIST `typical` 94.63% → **96.96 ± 0.22%**, `harsh` 66.62% → **95.31 ± 0.16%**.
- **DE-ΔY is faster per epoch than LM-ΔY on GPU** (3.69–3.71 s vs 4.41 s on CIFAR-10 `typical`; 4.16–4.19 s vs 4.92 s on MNIST) despite performing ≈8.3–8.5× more candidate forward passes through the upper layers (12 069 vs 1455 base passes on CIFAR-10; 14 867 vs 1755 on MNIST), because the population is vectorised with `jax.vmap` and no host CG solver is needed.
- **Alternative fine-tuning methods from the same Off-chip Adam checkpoint (3 epochs):** QAT/Noise-aware Adam is the most accurate (CIFAR-10 `typical`/`harsh` 59.68/52.71%; MNIST 98.29/97.51%) but uses backprop/STE; Hybrid DE-ΔY (Pseudoinverse) and LM-ΔY are statistically tied (CIFAR-10 57.39/52.06% vs 57.46/51.94%; MNIST 96.96/95.31% vs 97.04/95.53%), with DE-ΔY being strictly forward-only and faster per epoch. DE-ΔY Orthogonal/MZI, DFA and Sliding Window are worse for short fine-tuning (Orthogonal helps when training from scratch on hard chips, not when re-projecting pretrained weights for 3 epochs).
- **Forward-Forward (Hinton) baseline** is reported for completeness: 33.82 ± 1.58% (`ideal`) / 30.18 ± 2.54% (`typical`) on CIFAR-10 and 81.34 ± 2.44% / 79.31 ± 1.08% on MNIST, with 0 chip passes and 8.52–9.88 s/epoch. It is trained offline with local goodness and spatial label modulation; this local objective does not optimise classification and transfers poorly to the compact 3-layer CNN and noisy chip (see Section 5.9 of the manuscript).
- **EMA smoothing is not a substitute for in-situ adaptation.** EMA weights of Off-chip Adam slightly improve transfer on CIFAR-10 (`typical` 43.40→44.12%, `harsh` 28.78→29.49%) but remain far below Hybrid DE-ΔY; EMA initialisation and EMA fine-tuning of DE-ΔY are statistically tied with the standard Hybrid (≤0.1–0.2 pp differences). See Section 5.10 of `paper/manuscript_de_v5.md` and `results/ema_benchmark/ema_tables.md`.
- **Standard 5-layer MLP (784–500–100–100–10, GIFT) on MNIST:** Hybrid DE-ΔY reaches 97.45% (`ideal`), 97.22% (`light`) and 96.35 ± 0.31% (`typical`), comparable to the 3-layer CNN Hybrid (96.96%) and literature photonic CNN references, but on 5-bit `harsh` dense MLP collapses (13.08% chip vs 92.14% ideal) because small Xavier weights are destroyed by 5-bit quantisation; per-layer scaling/QAT is required. See Section 5.11 and `results/mlp_benchmark/mlp_tables.md`.
- **Literature context:** the article's Section 2.1 and `paper/literature_review_photonic_insitu.md` survey standard architectures and best reported accuracies: PCNN 94.49% on photonic MNIST (97.45% digital twin), L2ight ResNet-18 93.91% on CIFAR-10 (simulation), GIFT 5-layer MLP, G-MFO, FICONN, spectral-shaper CNN, VCSEL and others.
- **Residual shortcuts are not a universal win in forward-only learning.** Residual + Pseudoinverse improves CIFAR-10 `ideal`/`light` (+1.25/+1.03 pp) and stabilises MNIST `harsh` (+12.23 pp, std 21.20 → 0.87 pp); Residual + Orthogonal improves `light`/`typical` but degrades `harsh` (−6.98 pp CIFAR-10, −3.19 pp MNIST); residual + LM-ΔY (CG) was unstable in the 3-epoch pilot.

### Table 2. CIFAR-10: test accuracy on chip (%), 15 epochs, seeds 42/123/777 (`mean ± std`)

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), pp |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 | −33.57 |
| In-situ Photonic DFA | 45.83 ± 0.66 | 44.59 ± 1.25 | 42.04 ± 0.41 | 42.62 ± 1.37 | −3.20 |
| Forward-Forward (Hinton, Spatial + Readout) | 33.82 ± 1.58 | 33.85 ± 1.98 | 30.18 ± 2.54 | 30.98 ± 3.25 | −2.84 |
| In-situ Linear LM-ΔY | 52.24 ± 0.39 | 48.70 ± 0.89 | 46.33 ± 0.51 | 42.49 ± 1.62 | −9.75 |
| In-situ DE-ΔY (Pseudoinverse) | 51.47 ± 0.42 | 48.73 ± 1.32 | 46.36 ± 0.97 | 45.01 ± 0.20 | −6.46 |
| **In-situ DE-ΔY (Orthogonal / MZI)** | 51.39 ± 0.18 | **49.43 ± 0.27** | **47.06 ± 0.50** | **46.69 ± 0.52** | **−4.71** |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | **63.81 ± 0.22** | **62.11 ± 0.36** | **57.39 ± 0.53** | **52.06 ± 1.43** | −11.75 |

### Table 3. MNIST: test accuracy on chip (%), 15 epochs, seeds 42/123/777 (`mean ± std`)

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), pp |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 | −31.88 |
| In-situ Photonic DFA | 94.34 ± 0.24 | 91.91 ± 0.76 | 90.79 ± 1.17 | 76.36 ± 15.55 | −17.98 |
| Forward-Forward (Hinton, Spatial + Readout) | 81.34 ± 2.44 | 81.05 ± 2.63 | 79.31 ± 1.08 | 78.06 ± 2.68 | −3.28 |
| In-situ Linear LM-ΔY | 95.86 ± 0.24 | 93.85 ± 0.07 | 91.87 ± 0.50 | 79.56 ± 7.50 | −16.30 |
| In-situ DE-ΔY (Pseudoinverse) | **95.89 ± 0.11** | **94.44 ± 0.18** | 92.03 ± 0.41 | 78.59 ± 21.20 | −17.30 |
| **In-situ DE-ΔY (Orthogonal / MZI)** | 95.50 ± 0.03 | 93.94 ± 0.18 | **92.20 ± 0.48** | **90.10 ± 3.43** | **−5.40** |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 | −2.96 |

> Hybrid Fine-tuning starts from the 15-epoch Off-chip Adam checkpoint and runs 3 epochs of DE-ΔY (Pseudoinverse). Its cost in the included CSV/table counts only the 3 fine-tuning epochs (291 base + 2379 candidate passes on CIFAR-10; 351 + 2965 on MNIST); the 15-epoch Off-chip Adam pretraining (~29–30 s on GPU, 0 chip passes) is additional.
>
> QAT/Noise-aware Adam is not part of the main six-method comparison but is reported in the fine-tuning experiment (see [`results/finetune_benchmark/ft_tables.md`](results/finetune_benchmark/ft_tables.md)): 59.68/52.71% (CIFAR-10 typical/harsh) and 98.29/97.51% (MNIST typical/harsh); it requires backprop/STE.

Full tables, learning curves, fine-tuning comparison and residual experiment are in [`results/de_benchmark/unified_tables.md`](results/de_benchmark/unified_tables.md), [`results/finetune_benchmark/ft_tables.md`](results/finetune_benchmark/ft_tables.md) and [`results/residual_benchmark/residual_tables.md`](results/residual_benchmark/residual_tables.md). The manuscript `paper/manuscript_de_v5.md` contains the full methodology, discussion, limitations, AI disclosure, acknowledgements and data availability statement.

---

## Repository structure

```text
.
├── README.md
├── LICENSE                     # MIT (code); article/tables/figures are CC-BY-4.0
├── CITATION.cff
├── requirements.txt
├── src/
│   ├── data.py                 # CIFAR-10 / MNIST loaders (Keras cache inside repo .cache/keras)
│   ├── model.py                # 3-layer photonic CNN, im2col, leaky ReLU, Ridge updates
│   ├── photonic_hw.py          # quantisation, static drift, detector noise, evaluation
│   ├── photonic_noise.py       # realistic thermal+shot regimes and helpers (v1.2.0)
│   ├── mzi.py                  # Reck mesh / MZI phase-angle parameterisation (v1.2.0)
│   ├── solvers.py              # LM-ΔY (vjp/jvp/cg) + Random Sub-chains
│   ├── de_solvers.py           # In-situ DE-ΔY (forward-only), Pseudoinverse, Procrustes/MZI
│   ├── residual_solvers.py     # residual-shortcut forward-only experiment
│   ├── mlp_solvers.py          # standard 5-layer MLP (784-500-100-100-10) DE-DeltaY
│   ├── baselines.py            # Off-chip Adam, QAT, DFA, Sliding Window, Forward-Forward
│   └── logging_utils.py
├── tests/
│   ├── test_de_solvers.py      # 5 assert tests (antithetic, orthogonality, selection, forward-only)
│   └── test_residual.py        # 3 assert tests (residual shapes, forward equivalence, finite steps)
├── scripts/
│   ├── build_de_tables.py
│   ├── build_de_ablation.py
│   ├── build_ft_tables.py
│   ├── build_residual_tables.py
│   ├── build_ema_tables.py
│   └── build_mlp_tables.py
├── run_de_benchmark.py         # unified CNN benchmark + EMA + hyperparameter-tuning mode
├── run_mlp_benchmark.py        # standard 5-layer MLP benchmark
├── run_noise_mzi_pilot.py      # MZI phase-domain experiment (GPU extended / CPU pilot)
├── run_realistic_cnn_pilot.py  # CNN old Gaussian vs thermal+shot (full GPU / CPU pilot)
├── plot_de_figures.py          # 300-DPI figures
├── plot_noise_mzi_figures.py   # v1.2.0 noise/MZI figures
├── CHANGELOG.md
├── results/
│   ├── de_benchmark/           # unified_*.csv, unified_tables.md, hyperparam_tuning.md
│   ├── finetune_benchmark/     # ft_tables.md, ft_unified_summary.csv
│   ├── residual_benchmark/     # residual_tables.md, residual_unified_summary.csv
│   ├── ema_benchmark/          # ema_tables.md, ema_unified_summary.csv
│   ├── mlp_benchmark/          # mlp_tables.md, mlp_unified_summary.csv
│   ├── noise_mzi_benchmark/    # GPU noise/MZI CSVs + noise_mzi_tables.md
│   ├── noise_mzi_benchmark_cpu_pilot/ # archived v1.1.0 CPU pilot
│   ├── gpu_noise_cnn_{mnist,cifar}/   # full GPU old-vs-new noise CSVs
│   ├── gpu_noise_mzi/          # extended GPU MZI CSVs
│   └── figures/                # DE-ΔY, noise, and MZI figures (300 DPI)
├── paper/
│   ├── manuscript_de_v6.md     # v1.2.0 article (RU): thermal+shot noise & MZI phase training
│   ├── manuscript_de_v6.pdf    # Obsidian PDF export of v6 (RU, 1.css)
│   ├── manuscript_de_v6_en.md  # English edition of v6
│   ├── manuscript_de_v6_en.pdf # Obsidian PDF export of v6 (EN, 1.css)
│   ├── manuscript_de_v5_en.md  # English edition of v5
│   ├── manuscript_de_v5_en.pdf # Obsidian PDF export of v5 (EN, 1.css)
│   ├── obsidian_snippet_1.css  # Obsidian print/layout snippet (1.css)
│   ├── manuscript_de_v5.md     # previous article (Russian text, English title/captions)
│   ├── manuscript_de_v5.pdf    # PDF export of the article (Obsidian/MathJax export)
│   ├── literature_review_photonic_insitu.md
│   └── archive/                # earlier manuscripts: LM-ΔY (CIFAR-10/MNIST), lookahead, v1–v4
└── .gitignore
```

Earlier research versions are preserved in `paper/archive/`: `manuscript.md` (LM-ΔY on CIFAR-10 with Forward-Forward baseline), `manuscript_mnist.md`, `manuscript_combined.md`, `manuscript_lookahead.md` (exp_001/exp_002), and `manuscript_de.md`, `manuscript_de_v2.md`, `manuscript_de_v3.md`, `manuscript_de_v4.md` (earlier DE-ΔY versions). Raw worker logs and heavy tune directories are intentionally not committed; they are archived separately. The article's references to `results/de_final_*`, `results/ft_final_*` and `results/residual_final_*` point to those raw archives; the aggregated CSVs/tables needed to reproduce all numbers are included here.

---

## Quick start

### Requirements

```bash
python3 -m pip install -r requirements.txt
# For CUDA JAX install the matching jaxlib/CUDA wheel, e.g.:
# pip install "jax[cuda12]>=0.6.2"
```

Python 3.10+ is recommended. `tensorflow` (or `tensorflow-cpu`) is used only to download/load CIFAR-10 and MNIST; the photonic simulation and training use JAX.

### Tests (no GPU required)

```bash
PYTHONPATH=. python3 tests/test_de_solvers.py
PYTHONPATH=. python3 tests/test_residual.py
PYTHONPATH=. python3 tests/test_noise_mzi.py
# or, if pytest is installed:
PYTHONPATH=. pytest -q
```

Expected: 5 PASS for `test_de_solvers.py`, 3 PASS for `test_residual.py` and 6 PASS for `test_noise_mzi.py`. The tests verify antithetic population normalisation, semi-orthogonality of the Procrustes/MZI target, DE selection rules, the forward-only source constraint of the DE solver, and residual-shortcut forward/step consistency.

### Reproduce the benchmarks

All commands below can be executed directly on a machine with JAX (GPU strongly recommended). The included results were produced on an NVIDIA RTX 2070 with JAX 0.6.2/CUDA, batch size 512, 15 epochs, seeds `42,123,777`.

```bash
# Main six-method benchmark, CIFAR-10
PYTHONPATH=. python3 run_de_benchmark.py \
  --dataset cifar10 --seeds 42,123,777 --epochs 15 --batch-size 512 \
  --methods offchip_adam,insitu_photonic_dfa,insitu_lm_subchains,de_pinv,de_orth,hybrid_de \
  --regimes ideal,light,typical,harsh --output-dir results/de_benchmark_local

# Main six-method benchmark, MNIST
PYTHONPATH=. python3 run_de_benchmark.py \
  --dataset mnist --seeds 42,123,777 --epochs 15 --batch-size 512 \
  --methods offchip_adam,insitu_photonic_dfa,insitu_lm_subchains,de_pinv,de_orth,hybrid_de \
  --regimes ideal,light,typical,harsh --output-dir results/de_benchmark_local_mnist

# Alternative 3-epoch fine-tuning methods from the same Off-chip Adam checkpoint
PYTHONPATH=. python3 run_de_benchmark.py \
  --dataset cifar10 --seeds 42,123,777 --epochs 15 --batch-size 512 \
  --methods hybrid_de,ft_qat,ft_lm,ft_dfa,ft_de_orth,ft_sliding \
  --regimes ideal,light,typical,harsh --output-dir results/finetune_local

# Residual-shortcut experiment (CIFAR-10; use --dataset mnist for MNIST)
PYTHONPATH=. python3 run_de_benchmark.py \
  --dataset cifar10 --seeds 42,123,777 --epochs 15 --batch-size 512 \
  --methods res_de_pinv,res_de_orth --regimes ideal,light,typical,harsh \
  --output-dir results/residual_local

# Standard 5-layer MLP 784-500-100-100-10 on MNIST (stable schedule for dense layers)
PYTHONPATH=. python3 run_mlp_benchmark.py \
  --seeds 42,123,777 --epochs 15 --batch-size 512 \
  --methods offchip_adam,de_pinv,de_orth,hybrid_de \
  --regimes ideal,light,typical,harsh --p-top 0.5 --p-mid 0.5 --p-full 0.0 --eps 0.2 \
  --output-dir results/mlp_local
```

The first run downloads CIFAR-10/MNIST into `.cache/keras` (ignored by git). `run_de_benchmark.py` writes `de_benchmark_summary.csv`, `de_learning_curves.csv` and `de_benchmark_raw.csv` in `--output-dir`; aggregation scripts (`scripts/build_de_tables.py`, etc.) and `plot_de_figures.py` rebuild the Markdown tables and figures from the included `results/` CSVs.

# v1.2.0 GPU experiments (see Appendix A of paper/manuscript_de_v6.md)
PYTHONPATH=. python3 run_noise_mzi_pilot.py \
  --seeds 42,123,777 --epochs 15 --batch-size 256 --max-batches 0 \
  --train-size 12000 --test-size 0 --lr 0.005 --regimes ideal,typical,harsh \
  --methods w_adam_ideal,w_qat,mzi_posthoc,mzi_qat --run-mode gpu_extended \
  --output-dir results/noise_mzi_benchmark

PYTHONPATH=. python3 run_realistic_cnn_pilot.py \
  --dataset mnist --seeds 42,123,777 --pretrain-epochs 15 --ft-epochs 3 \
  --batch-size 512 --max-batches 0 --train-size 0 --test-size 0 \
  --methods offchip_adam,ft_qat,ft_lm,hybrid_de,ft_de_orth \
  --regimes old_typical,new_typical,old_harsh,new_harsh \
  --output-dir results/noise_mzi_benchmark
# (use --dataset cifar10 for CIFAR-10)

# CPU-pilot reproduction from v1.1.0 (archived in results/noise_mzi_benchmark_cpu_pilot/)
PYTHONPATH=. python3 run_noise_mzi_pilot.py \
  --seeds 42,123 --epochs 10 --max-batches 40 --train-size 5120 --test-size 2000 \
  --lr 0.005 --regimes ideal,typical,harsh \
  --methods w_adam_ideal,w_qat,mzi_posthoc,mzi_qat \
  --output-dir results/noise_mzi_benchmark_cpu_pilot

PYTHONPATH=. python3 scripts/build_noise_mzi_tables.py
PYTHONPATH=. python3 plot_noise_mzi_figures.py

---

## AI Assistance Disclosure (summary of Section 10 of the article)

This work was performed in a hybrid **human + AI** mode:

- **Human author (scientific responsibility):** formulated the research problem and core idea (replacing linear LM-ΔY target propagation with forward-only evolutionary DE-ΔY), specified the strict GPU-only/backprop-free protocol, chose the comparison methods, residual and fine-tuning checks, interpreted the results, and is responsible for the final manuscript.
- **AI assistance:** an earlier part of the baseline LM-ΔY code was written with the **Gemini** language model based on the author's ideas. The modular JAX implementation of DE-ΔY and residual variants (`src/de_solvers.py`, `src/residual_solvers.py`), tests, benchmark and aggregation/plotting scripts, GPU experiment orchestration, preliminary hyperparameter sweeps, and manuscript drafts/edits were produced with **OpenCode (DeepSeek V4.1 Flash)**. The v1.2.0 additions (realistic thermal+shot noise model, MZI phase-domain module, CPU pilots and full/extended GPU reruns, tests, new figures, `paper/manuscript_de_v6.md` and its PDF export) were also produced with OpenCode (DeepSeek V4.1 Flash) under the author's research direction; the v1.2.1 release adds the English editions of v5/v6 and Obsidian PDFs using the `1.css` snippet.
- **Data integrity:** every number in the tables and text was produced programmatically from CSV files of full GPU runs. The AI did not fabricate or substitute numerical results. The human author verified code, tests, logs and interpretation. Responsibility for the final scientific content rests with the human author.

---

## Citation

If you use this software, data or results, please cite:

```bibtex
@software{sukhanov2026insitu_de,
  author       = {Sukhanov, Alexander},
  title        = {Breaking the Linearisation Barrier in In-Situ Photonic Learning:
                  Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates},
  year         = {2026},
  version      = {1.2.4},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/saysaysx/in-situ-de-photonic-learning}},
  doi          = {10.5281/zenodo.25661276},
  note         = {Software repository}
}
```

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff). The v1.0.0 article is available in [`paper/manuscript_de_v5.md`](paper/manuscript_de_v5.md) and [`paper/manuscript_de_v5.pdf`](paper/manuscript_de_v5.pdf); the v6 article is available in Russian ([`paper/manuscript_de_v6.md`](paper/manuscript_de_v6.md), [`paper/manuscript_de_v6.pdf`](paper/manuscript_de_v6.pdf)) and English ([`paper/manuscript_de_v6_en.md`](paper/manuscript_de_v6_en.md), [`paper/manuscript_de_v6_en.pdf`](paper/manuscript_de_v6_en.pdf)); v5 is available in Russian ([`paper/manuscript_de_v5.md`](paper/manuscript_de_v5.md), [`paper/manuscript_de_v5.pdf`](paper/manuscript_de_v5.pdf)) and English ([`paper/manuscript_de_v5_en.md`](paper/manuscript_de_v5_en.md), [`paper/manuscript_de_v5_en.pdf`](paper/manuscript_de_v5_en.pdf)).

---

## License

- **Code** (`src/`, `scripts/`, `tests/`, `run_de_benchmark.py`, `plot_de_figures.py`): MIT License — see [`LICENSE`](LICENSE).
- **Article, tables and figures** (`paper/`, `results/`): CC-BY-4.0 (attribution: Alexander Sukhanov, 2026).

---

## Notes and limitations

- All experiments use a **simulated photonic chip** (quantisation, static multiplicative drift, and either legacy Gaussian or realistic thermal+shot detector noise); no physical photonic hardware was used.
- The model is a compact 3-layer CNN (~113.7k parameters) evaluated on CIFAR-10 and MNIST with three seeds; statistical power for sub-0.5–1 pp differences is limited.
- DE-ΔY requires ≈8.3–8.5× more candidate forward passes through upper chip layers than LM-ΔY (though it is faster on GPU per epoch); on real hardware the energy budget of candidate passes is the main open question.
- QAT/Noise-aware Adam remains more accurate on degraded chips when a digital twin/STE is available; DE-ΔY is a strictly forward-only in-situ alternative.
- The v1.2.0 noise CNN experiment is a **full GPU protocol** (full CIFAR-10/MNIST, 3 seeds, 15+3 epochs). The MZI phase experiment is an **extended GPU protocol** on 8×8 MNIST MLP (12 000 train / 10 000 test, 3 seeds, 15 epochs), not a full 60 000-train rerun because Reck-mesh construction is O(n²); original reduced-budget CPU pilots are archived in `results/noise_mzi_benchmark_cpu_pilot/`.
- The MZI phase experiment keeps biases and the output layer digital; the direct Reck mesh has `D(D-1)/2 + C(C-1)/2 + C` phases, which is over-parameterized for tall narrow CNN layers (use a rectangular Clebsch–Gordan mesh, low-rank or channel MZI blocks for scaling). Thermal crosstalk, insertion loss/MZI imbalance and time-dependent phase drift are not modeled (independent static Gaussian thermal phase offsets and phase-DAC quantisation are).
- See Section 8.2 of `paper/manuscript_de_v5.md` and Section 5.3 of `paper/manuscript_de_v6.md` for the full list of limitations and open questions.
