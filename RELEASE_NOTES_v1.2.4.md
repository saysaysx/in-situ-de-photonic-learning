# In-Situ DE-ΔY for Photonic Neural Networks

**Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training**

**Author:** Alexander Sukhanov (Independent Researcher) · **Date:** 30 December 2026 · **Version:** v1.2.4

## Zenodo preprints (bilingual English + Russian PDFs)

- **v6 preprint:** https://doi.org/10.5281/zenodo.25782162
- **v5 preprint:** https://doi.org/10.5281/zenodo.25782065
- Earlier release preprint record: https://doi.org/10.5281/zenodo.25661277

## Articles and preprints (bilingual, PDF + Markdown)

- **v6 — English (latest article):** [PDF](https://github.com/saysaysx/in-situ-de-photonic-learning/releases/download/v1.2.3/manuscript_de_v6_en.pdf) · [Markdown](https://github.com/saysaysx/in-situ-de-photonic-learning/blob/main/paper/manuscript_de_v6_en.md)
- **v6 — Russian:** [PDF](https://github.com/saysaysx/in-situ-de-photonic-learning/releases/download/v1.2.3/manuscript_de_v6.pdf) · [Markdown](https://github.com/saysaysx/in-situ-de-photonic-learning/blob/main/paper/manuscript_de_v6.md)
- **v5 — English:** [PDF](https://github.com/saysaysx/in-situ-de-photonic-learning/releases/download/v1.2.3/manuscript_de_v5_en.pdf) · [Markdown](https://github.com/saysaysx/in-situ-de-photonic-learning/blob/main/paper/manuscript_de_v5_en.md)
- **v5 — Russian:** [PDF](https://github.com/saysaysx/in-situ-de-photonic-learning/releases/download/v1.2.3/manuscript_de_v5.pdf) · [Markdown](https://github.com/saysaysx/in-situ-de-photonic-learning/blob/main/paper/manuscript_de_v5.md)

This release contains the complete bilingual research package (articles v5 and v6 in Russian and English, PDF and Markdown), JAX simulation code, GPU benchmarks, CSV tables, 300-DPI figures, tests and reproducibility commands.

## Abstract

In-situ training of photonic neural networks uses forward passes through a physical chip to account for weight quantisation, static fabrication drift and photodetector noise. The earlier **LM-ΔY** method searched hidden-layer activation targets by linear backpropagation: it linearised the upper layers at the current point and solved normal equations with conjugate gradients (CG). This linearisation ignores non-linearities of the upper layers at large shifts and accumulates error as targets are propagated from layer to layer.

This work proposes **In-situ DE-ΔY** (Differential Evolution in Activation Space): for a selected hidden layer, a population of K=8 antithetic candidate perturbations is generated in activation space; every candidate is scored by a direct forward pass through the remaining upper layers of the noisy photonic chip (quantisation, drift, detector noise); surviving candidates with positive loss gain are blended proportionally to their gain to form a non-linear target. Weights are updated analytically by a Ridge pseudoinverse or an orthogonal Procrustes/MZI projection W_orth=U V^T from the SVD of X^T Z_target. Stochastic sub-chain mixing prevents greedy overfitting of the upper block. The DE solver is strictly forward-only: no jax.vjp, jax.jvp, jax.grad or CG is used.

The v6 edition extends the model with a physically motivated **thermal + shot photodetector noise** model, Var[xi(z)] = sigma_th^2 + sigma_shot^2 (P_ref + p_scale |z|), and with **direct MZI phase-angle training**: a layer is factorised as W = U(theta_U)[:, :C] diag(sigma) V(theta_V)^T through a Reck/Givens mesh, with phase-DAC quantisation, straight-through estimation and thermal phase offsets acting directly on the phase angles.

## Main results across versions

### v5 — DE-ΔY on CIFAR-10 and MNIST (full GPU benchmark, 3 seeds, 15 epochs)

- **Breaking the linearisation barrier on harsh chips.** On CIFAR-10 harsh (5-bit, 18% drift, noise 0.15), In-situ DE-ΔY (Orthogonal/MZI) reaches **46.69 ± 0.52%** versus **42.49 ± 1.62%** for Linear LM-ΔY (+4.20 p.p.). On MNIST harsh, it reaches **90.10 ± 3.43%** versus **79.56 ± 7.50%** (+10.54 p.p.). On typical chips the gains are +0.73 p.p. (CIFAR-10) and +0.33 p.p. (MNIST). On an ideal chip LM-ΔY remains slightly more accurate (−0.36…−0.85 p.p. for DE-ΔY).
- **Orthogonal/MZI M-step as spectral regularisation.** On MNIST harsh, Pseudoinverse is unstable (78.59 ± 21.20%), while Orthogonal/MZI gives 90.10 ± 3.43%; the Harsh−Ideal degradation slope drops from −9.75 to −4.71 p.p. (CIFAR-10) and from −16.30 to −5.40 p.p. (MNIST).
- **Hybrid 3-epoch fine-tuning** from the Off-chip Adam checkpoint raises CIFAR-10 accuracy from 43.40% to **57.39 ± 0.53%** (typical) and from 28.78% to **52.06 ± 1.43%** (harsh); on MNIST from 94.63% to **96.96 ± 0.22%** and from 66.62% to **95.31 ± 0.16%**.
- **Alternative fine-tuning methods** from the same checkpoint: QAT/Noise-aware Adam is best (CIFAR-10 59.68/52.71%; MNIST 98.29/97.51%) but uses backprop/STE; Hybrid DE-ΔY and LM-ΔY are statistically tied (57.39/52.06% vs 57.46/51.94%; 96.96/95.31% vs 97.04/95.53%), while DE-ΔY is faster per epoch (0.84–0.85×) and requires no Jacobian/CG.
- **Additional studies:** residual shortcuts are not a universal win; Hinton's Forward-Forward is inferior in this compact CNN setting (33.82% CIFAR-10, 81.34% MNIST ideal); EMA smoothing does not replace in-situ adaptation; a standard 5-layer MLP 784–500–100–100–10 from GIFT confirms transferability on ideal/light/typical (Hybrid 96.35% MNIST typical) but requires scaling/QAT on 5-bit harsh.

### v6 — Thermal/shot noise and MZI phase-domain training (extended GPU experiments)

- **Thermal+shot noise vs legacy Gaussian** (full GPU protocol: full CIFAR-10 and MNIST, 3 seeds, 15+3 epochs, 5 methods, cross-noise evaluation). Across 20 dataset×method×regime pairs the switch changes accuracy by mean −0.03 p.p. (mean |Δ| 0.23 p.p., range −0.81…+0.52 p.p.) and preserves method ordering. Cross-noise mismatch averages 0.17 p.p. (max 0.51 p.p.). The old Gaussian control reproduces v5 within ≤0.6 p.p. Heteroscedasticity is pronounced: p90 activations are 1.4–1.8× and p99 activations 1.7–2.8× noisier than p10.
- **Direct MZI Phase-QAT** (8×8 MNIST MLP, 3 seeds, 15 epochs, 12 000 train / 10 000 test). On typical/harsh, dense QAT gives **83.50/80.80%**, Phase-QAT **76.23/73.01%**, post-hoc SVD MZI mapping **58.49/37.65%**, dense ideal **79.79/66.89%**. Phase-QAT recovers +17.74/+35.36 p.p. over post-hoc SVD and beats dense ideal on harsh (+6.12 p.p.), but trails dense QAT by 7.27/7.79 p.p. and costs ≈5× epoch time. Phase errors preserve Reck-mesh orthogonality to ≤1.2×10⁻⁵ while rotating the transformation.
- **Scaling:** square Reck embedding overhead is 1.24× for the MLP layers but 2.36× for CNN W3 and 102× for the readout, motivating rectangular Clebsch–Gordan, low-rank/channel MZI blocks or a hybrid with DE-ΔY.

## What is in this release

- **Articles (bilingual, Markdown + Obsidian PDF):** links at the top; original files in `paper/`.
- **Code:** `src/` (photonic hardware and noise simulator, MZI mesh module, DE/LM/residual/MLP solvers, baselines), benchmark scripts, tests (`tests/test_*`), table/figure builders.
- **Results:** `results/de_benchmark/`, `finetune_benchmark/`, `residual_benchmark/`, `ema_benchmark/`, `mlp_benchmark/`, `noise_mzi_benchmark/`, `noise_mzi_benchmark_cpu_pilot/`, `gpu_noise_cnn_{mnist,cifar}/`, `gpu_noise_mzi/`, and figures in `results/figures/`.
- **Reproducibility:** test command and GPU commands are given in Appendix A of `paper/manuscript_de_v6.md`; tests pass without GPU (6/6 noise-MZI, 5/5 DE, 3/3 residual; legacy equivalence 59/59).

## Links and licence

- Repository: https://github.com/saysaysx/in-situ-de-photonic-learning
- Software concept DOI: https://doi.org/10.5281/zenodo.25661276
- Code is MIT-licensed; articles, tables and figures are CC-BY-4.0 (Alexander Sukhanov, 2026).
