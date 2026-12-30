# Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training

**Author:** Alexander Sukhanov · *Independent Researcher* · 30 December 2026  
**Repository:** https://github.com/saysaysx/in-situ-de-photonic-learning  
**Software / concept DOI:** https://doi.org/10.5281/zenodo.25661276  
**License:** article, tables and figures — CC BY 4.0; code — MIT · © 2026 Alexander Sukhanov

**How to cite:** Sukhanov, A. (2026). *Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training* (v6). Preprint / technical report, GitHub / Zenodo. https://github.com/saysaysx/in-situ-de-photonic-learning

> **Article v6** — a development of `paper/manuscript_de_v5.md` (*Breaking the Linearisation Barrier in In-Situ Photonic Learning: Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates*, v1.0.0, 26.12.2026). Previous results and full GPU benchmarks are preserved unchanged; this work adds (i) a physically more accurate photodetector noise model — thermal (Johnson–Nyquist/TIA) plus optical-power-dependent shot noise, (ii) a model for training directly in the phase angles of MZI meshes, and (iii) new GPU experiments and an analysis of what phase-angle parameterisation yields.

---

## History of the Study Versions (v1 → v6)

| Version | File / artefact | Main content and contribution |
|---|---|---|
| v1 (baseline) | `paper/manuscript.md`, `run_benchmark.py`, `results/benchmark_*.csv` | In-situ LM-ΔY + Random Sub-chains on CIFAR-10, 4 chip-degradation regimes, 6 methods, 3 seeds, 15 epochs; offline/online logging and first ablation experiments. |
| MNIST / lookahead | `paper/manuscript_mnist.md`, `paper/manuscript_lookahead.md`, `paper/manuscript_combined.md`, `experiments/ideas/exp_001_*.py`, `exp_002_*.py` | Transfer of the protocol to MNIST; tests of out-of-fold lookahead/mixing and rank-weighted mixture (both rejected), literature review of photonic architectures. |
| v2 (DE-ΔY) | `paper/manuscript_de.md`, `src/de_solvers.py`, `run_de_benchmark.py` | Replacement of linear LM-ΔY with forward-only population search, In-situ DE-ΔY (Pseudoinverse and Orthogonal/MZI M-step), full GPU runs on CIFAR-10 and MNIST. |
| v3 (fine-tuning / residual) | `paper/manuscript_de_v3.md`, `src/residual_solvers.py`, `results/ft_final_*`, `results/residual_final_*` | Comparison of 3-epoch fine-tuning methods from Off-chip Adam (QAT, LM, DE, DFA, Sliding Window), residual-shortcut check, first recommendations. |
| v4 (extended comparison) | `paper/manuscript_de_v4.md`, `paper/manuscript_de_v4.pdf` | Refinement of v3 tables/conclusions, updated literature review and limitations; preserved full GPU protocol (3 seeds × 15 epochs). |
| v5 (final DE-ΔY version) | `paper/manuscript_de_v5.md`, `paper/manuscript_de_v5_en.md`, `results/ema_benchmark`, `results/mlp_benchmark` | Full GPU benchmark of DE-ΔY, EMA transfer/fine-tuning, 5-layer MLP 784–500–100–100–10 from GIFT, extended literature review and AI disclosure; release v1.0.0. |
| **v6 (this article)** | `paper/manuscript_de_v6.md`, `src/photonic_noise.py`, `src/mzi.py`, `run_realistic_cnn_pilot.py`, `run_noise_mzi_pilot.py`, `results/noise_mzi_benchmark*` | Thermal + shot heteroscedastic detector noise, direct MZI phase-angle parameterisation (Reck/Givens, Phase-QAT), GPU rerun of the noise and phase experiments, cross-noise evaluation and sensitivity analysis. |

---

## Title & Abstract

**Title (EN):** *Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training*

**Abstract.** In the previous version of this study (v5), the photonic chip simulator used homoscedastic Gaussian photodetector noise with a constant variance $\sigma_{\text{noise}}^2$ independent of the optical power level. Here the model is refined to a physically motivated sum of **thermal noise** (Johnson–Nyquist and input-referred transimpedance-amplifier noise, signal-independent) and **shot noise** (variance proportional to the photon number, i.e. optical power $P\propto |z|$ plus local-oscillator/dark reference power $P_{\text{ref}}$):
$$
\operatorname{Var}[\xi(z)]=\sigma_{\text{th}}^2+\sigma_{\text{shot}}^2\left(P_{\text{ref}}+p_{\text{scale}}|z|\right).
$$
This model is heteroscedastic: bright pre-activations are noisier, while the thermal floor dominates in dark regions. In the full GPU experiment on CIFAR-10 and MNIST (3 seeds, 15+3 epochs, full datasets), replacing homoscedastic Gaussian noise with thermal+shot noise shifts absolute accuracy moderately (mean absolute shift 0.23 p.p., range −0.81…+0.52 p.p., method ordering preserved; the old Gaussian control reproduces v5 within ≤0.6 p.p.), while heteroscedasticity is pronounced (p90 activations are 1.4–1.8× noisier and p99 activations 1.7–2.8× noisier than p10), and the cross-noise check quantifies the cost of noise-model misspecification (mean 0.17 p.p., maximum 0.51 p.p.). The second direction is modelling in which **direct MZI phase angles** $\theta$ are the trainable parameters: an arbitrary real layer is factorised as $W=U(\theta_U)_{:,:C}\operatorname{diag}(\sigma)V(\theta_V)^{\top}$ through a Reck/Givens mesh, where $U,V$ are built from Mach–Zehnder rotations and phase-DAC quantisation and thermal phase noise act directly on the angles. An extended GPU experiment on a compact photonic MLP (MNIST $8\times 8$, 64–32–16–10, 3 seeds, 15 epochs, 12 000 train / 10 000 test) compares ideal dense training, dense-weight QAT, post-hoc SVD mapping of weights to an MZI mesh, and direct phase training (Phase-QAT). The analysis shows that phase errors preserve mesh unitarity exactly (any rotation angle yields an orthogonal matrix) but rotate the target transformation; direct phase training eliminates the post-hoc decomposition error (Phase-QAT 76.23/73.01% on `typical`/`harsh` versus 58.49/37.65% for post-hoc SVD) and lets the optimiser account for phase quantisation and thermal phase drift, yet it still trails dense QAT (83.50/80.80%), at the cost of a periodic non-convex parameterisation, parameter-count growth when embedding rectangular layers into a square Reck mesh ($D(D-1)/2+C(C-1)/2+C$ instead of $DC$), and the need to calibrate/compensate thermal crosstalk. For the large convolutional layers of the main CNN, the square embedding gives $2.36\times$ redundancy for $W_3$ ($577\times128$) and $102\times$ for the readout ($2049\times10$), so the scalable path is a rectangular Clebsch–Gordan mesh with $DC$ phases, low-rank/channel MZI blocks, and a combination with forward-only DE-ΔY (DE weight update → exact SVD decomposition into phases or phase-population search for calibration blocks). All new numerical results were obtained in the GPU protocol (3 seeds; full CIFAR-10/MNIST for the noise experiment and 12 000/10 000 for MZI); the full v5 GPU results remain the main basis for the DE-ΔY claims.

**Keywords:** photonic neural networks, in-situ training, thermal noise, shot noise, photodetector, MZI mesh, Reck/Clements, phase angles, QAT, DE-ΔY, Sim-to-Real gap.

---

## 1. Introduction

In v5 [v5], the strictly forward-only in-situ method **DE-ΔY** was proposed. It replaces linear backpropagation of hidden-layer activation targets by population-based search for a non-linear target using direct forward passes through the noisy photonic chip, with two analytical M-steps: a Ridge pseudoinverse and an orthogonal Procrustes projection $W_{\text{orth}}=UV^{\top}$, natural for Mach–Zehnder interferometer (MZI) meshes. In the full GPU benchmark (CIFAR-10 and MNIST, 3 seeds, 15 epochs), DE-ΔY (Orthogonal/MZI) improved on linear LM-ΔY on the harsh chip by +4.20 p.p. (CIFAR-10) and +10.54 p.p. (MNIST), and 3-epoch hybrid fine-tuning raised Off-chip Adam from 43.40% to 57.39% (`typical`) and from 28.78% to 52.06% (`harsh`) on CIFAR-10.

However, v5 retained two fundamental simplifications that this work questions.

1. **Photodetector noise was modelled as constant Gaussian noise** $\xi\sim\mathcal{N}(0,\sigma_{\text{noise}}^2)$, identical for dark and bright image regions and for small and large pre-activations. A real photodetector (p-i-n photodiode + transimpedance amplifier, or a balanced heterodyne receiver) has at least two independent noise components: signal-independent thermal (Johnson–Nyquist) noise of the electronics, and shot noise whose variance is proportional to current/optical power. The noise model should therefore be **heteroscedastic**, with parameters tied to optical-power levels rather than specified by a single number $\sigma_{\text{det}}$.

2. **Weights were treated as continuous parameters**, subsequently quantised by the DAC and multiplied by static drift, while the orthogonal M-step only projected them onto the semi-orthogonal manifold. On a real photonic chip the natural trainable parameters are **the phase angles of MZI meshes** (thermo-optic or electro-optic phase shifters). The question is: what changes if one trains the phase angles $\theta$ directly (with phase-DAC quantisation and thermal phase noise) rather than the weights $W$? Does this improve accuracy/robustness, hardware implementability, and what is the parameter and cost scaling for large layers?

This work answers both questions by providing mathematical models, a software implementation (`src/photonic_noise.py`, `src/mzi.py`, `run_noise_mzi_pilot.py`, `run_realistic_cnn_pilot.py`, tests `tests/test_noise_mzi.py`), GPU experiments (full CIFAR-10/MNIST for the noise model and extended MNIST 8×8 for MZI), and practical recommendations.

**v5 context (full GPU benchmark, 3 seeds, 15 epochs; chip test accuracy, %):**

| Method | CIFAR-10 `typical`/`harsh` | MNIST `typical`/`harsh` |
|---|---:|---:|
| Off-chip Adam | 43.40 / 28.78 | 94.63 / 66.62 |
| In-situ LM-ΔY | 46.33 / 42.49 | 91.87 / 79.56 |
| In-situ DE-ΔY (Orthogonal/MZI) | 47.06 / 46.69 | 92.20 / 90.10 |
| Hybrid DE-ΔY (3 ep.) | 57.39 / 52.06 | 96.96 / 95.31 |
| QAT/Noise-aware Adam (3 ep.) | 59.68 / 52.71 | 98.29 / 97.51 |

These results were obtained with homoscedastic Gaussian noise and weight parameterisation; they serve as the comparison baseline and are not recomputed here.

---

## 2. Related Work (brief)

**Photodetector noise.** Classical receiver-noise theory [30–33] separates thermal noise of conductors/resistors (Johnson–Nyquist: spectral density $4k_BT/R$, noise current $i_{\text{th}}^2=4k_BTB/R_L$) from shot current noise (Schottky formula: $i_{\text{sh}}^2=2qI_{\text{ph}}B$), where $I_{\text{ph}}$ is proportional to the incident optical power. For a balanced detector with a strong local oscillator (LO), the shot noise is set by the LO and becomes nearly constant, whereas for direct detection without an LO it grows with signal power. In photonic neural networks, energy and noise limits of optical computing were discussed in [35]; however, most in-situ training simulators (including v5) use a single additive Gaussian noise. Here we introduce a heteroscedastic model covering both limiting cases through $P_{\text{ref}}$ and test its effect on training.

**MZI meshes and phase-domain training.** Universal linear optical transformations are implemented by triangular Reck meshes [24,28] and more compact rectangular Clements meshes [29]. In coherent photonic neural networks [7,24] weights are set by MZI phase shifters; in practice phases are quantised by DACs, have thermal drift and crosstalk. In v5 the orthogonal M-step $W_{\text{orth}}=UV^{\top}$ already provided a hardware-friendly projection but did not train phases directly. This work closes that gap: a layer is parameterised as $U(\theta_U)\operatorname{diag}(\sigma)V(\theta_V)^{\top}$ and direct training of $\theta$ is studied in a simulator with phase quantisation and thermal phase noise.

**Backpropagation-free in-situ training.** Previous v5 results (DE-ΔY, LM-ΔY, DFA, Forward-Forward, QAT) and the literature review [7–20,26,27] remain valid. The new experiments show how the physical noise model changes fine-tuning conclusions and how phase-angle parameterisation can be combined with forward-only DE-ΔY.

---

## 3. A Physically More Accurate Photonic Chip Noise Model

### 3.1. What the previous Gaussian model simplified

In v5 (and in the inherited code `src/photonic_hw.py`), the chip layer was described by
$$
\widetilde{W}_\ell=(1+\delta_\ell)\odot Q_b(W_\ell),\qquad
z_\ell=X_\ell\widetilde{W}_\ell,\qquad
y_\ell=\phi_\alpha(z_\ell+\xi_\ell),
$$
where $\xi_\ell\sim\mathcal{N}(0,\sigma_{\text{noise}}^2)$ is the same white Gaussian noise for all spatial positions and channels, and $Q_b$ is uniform quantisation of weights on $[-3,3]$ with $2^b$ levels. This model is simple and reproducible but has two physical defects:

* **No scaling with optical power.** Photodiode shot noise grows with the number of detected photons, i.e. with optical power (in a coherent balanced detector, with $P_{\text{LO}}+P_{\text{signal}}$), whereas amplifier thermal noise forms a signal-independent floor. A single $\sigma_{\text{noise}}$ cannot describe dark and bright regions simultaneously.
* **No separation of sources.** One cannot test how much degradation comes from the thermal floor and how much from signal-dependent shot noise, nor how training responds to changes in temperature/LO power.

### 3.2. Thermal + shot detector noise

For each detector (spatial-channel position), let $z$ be the pre-activation (normalised photocurrent after balanced subtraction). The optical power reaching the detector, in dimensionless units, is
$$
P(z)=P_{\text{ref}}+p_{\text{scale}}|z|,
$$
where $P_{\text{ref}}$ is the background/heterodyne power (at $z=0$) and $p_{\text{scale}}$ converts pre-activation amplitude into power units. The noise variance is then
$$
\sigma_\xi^2(z)=\sigma_{\text{th}}^2+\sigma_{\text{shot}}^2\left(P_{\text{ref}}+p_{\text{scale}}|z|\right),
\tag{N1}
$$
and the noise itself is modelled as the sum of independent Gaussian contributions:
$$
\xi(z)=\sigma_{\text{th}}\,n_{\text{th}}+\sigma_{\text{shot}}\sqrt{P_{\text{ref}}+p_{\text{scale}}|z|}\;n_{\text{sh}},
\qquad n_{\text{th}},n_{\text{sh}}\stackrel{\text{i.i.d.}}{\sim}\mathcal{N}(0,1).
\tag{N2}
$$
Here $\sigma_{\text{th}}^2$ is the input-referred thermal-noise variance (Johnson–Nyquist + TIA/ADC noise current), and $\sigma_{\text{shot}}^2$ is the shot-noise coefficient per unit power. $P_{\text{ref}}$ interpolates between direct detection ($P_{\text{ref}}\to 0$: noise vanishes in the dark) and a balanced heterodyne receiver ($P_{\text{ref}}\gg p_{\text{scale}}|z|$: nearly constant shot background, as in v5). The previous model is recovered at $\sigma_{\text{shot}}\to 0,\ \sigma_{\text{th}}=\sigma_{\text{noise}}$.

To test the non-linear regime, an optional exact Poisson sampler is also implemented: the difference of two branches $\mathrm{Poisson}(\lambda_+),\mathrm{Poisson}(\lambda_-)$ with $\lambda_\pm=A+\max(\pm s,0)$ (`detector_noise(..., exact_poisson=True)` in the code). The main experiments use the Gaussian approximation (N2), valid when the photon number per mode/bandwidth is $\gtrsim 10$ and convenient for JAX compilation.

Noise normalisation before activation is preserved: $Z_\ell=X_\ell\widetilde{W}_\ell+\xi(z_\ell)$, $y_\ell=\phi_\alpha(Z_\ell)$. In the ideal regime ($b=32,\delta=0,\sigma_{\text{th}}=\sigma_{\text{shot}}=0$) the fast noiseless path is retained; with `noise_cfg=None` the old code reproduces v5 bit-for-bit.

### 3.3. Realistic regimes and calibration

To compare with v5, parameters were chosen so that the RMS noise at a typical amplitude $|z|=1$ is close to the old $\sigma_{\text{noise}}$ (`light` ≈0.04, `typical` ≈0.10, `harsh` ≈0.15–0.16) while preserving heteroscedasticity.

| Regime | $b$ | $\sigma_{\text{drift}}$ | $\sigma_{\text{th}}$ | $\sigma_{\text{shot}}$ | $P_{\text{ref}}$ | $p_{\text{scale}}$ | Effective σ at $|z|=1$ | Old $\sigma_{\text{noise}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ideal` | 32 | 0.00 | 0.00 | 0.00 | 0.0 | 1 | 0.000 | 0.00 |
| `light` | 8 | 0.05 | 0.02 | 0.03 | 0.5 | 1 | 0.041 | 0.04 |
| `typical` | 6 | 0.12 | 0.05 | 0.08 | 0.5 | 1 | 0.106 | 0.10 |
| `harsh` | 5 | 0.18 | 0.05 | 0.11 | 1.0 | 1 | 0.164 | 0.15 |

In `src/photonic_noise.py` these regimes are defined in `REALISTIC_REGIMES`; the tuple `noise_cfg = (σ_th, σ_shot, P_ref, p_scale, exact_poisson)` is passed to `forward_photonic_custom(..., noise_cfg=...)` and to all solvers (`make_de_insitu_step`, `make_lm_insitu_step`, `make_qat_adam_step`, `make_dfa_insitu_step`, `make_sliding_insitu_steps`), as well as to evaluation (`predict_photonic_realistic`). With `noise_cfg=None` the v5 behaviour is unchanged.

### 3.4. Heteroscedasticity on real activations

To understand how the new model differs from the old one on a trained network, we measured the distributions of $|z|$ at the three convolutional layers of a trained Off-chip Adam model (15 epochs in ideal arithmetic; full MNIST and CIFAR-10, `typical`, 6 bits, 12% drift, 512 test images) and the corresponding effective $\sigma_\xi(z)$ from (N1). The results (Table B) show that the mean noise is close to the old $\sigma_{\text{noise}}=0.10$, but the spread across a layer is large: in dark regions noise falls to the thermal floor $\sqrt{\sigma_{\text{th}}^2+\sigma_{\text{shot}}^2P_{\text{ref}}}\approx0.075$, while at bright pre-activations ($p_{99}$) it exceeds 0.15–0.23. This means that training tuned to a constant $\sigma=0.10$ systematically underestimates noise on bright patches and overestimates it in dark ones.

**Table B. Distribution of $|z|$ and effective noise $\sigma_\xi(z)$ across CNN layers (`typical`, 6 bits, 12% drift, full datasets).**

| Dataset | Layer | mean \|z\| | p50 \|z\| | p90 \|z\| | p99 \|z\| | Old σ | New mean σ | New p10–p90 σ | New p99 σ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 1 | 1.140 | 1.042 | 2.411 | 3.365 | 0.100 | 0.111 | 0.081–0.145 | 0.165 |
| MNIST | 2 | 1.152 | 0.890 | 2.403 | 4.823 | 0.100 | 0.111 | 0.081–0.145 | 0.191 |
| MNIST | 3 | 1.589 | 1.140 | 3.645 | 7.222 | 0.100 | 0.121 | 0.083–0.170 | 0.228 |
| CIFAR-10 | 1 | 0.439 | 0.332 | 0.969 | 1.800 | 0.100 | 0.091 | 0.078–0.109 | 0.131 |
| CIFAR-10 | 2 | 0.508 | 0.386 | 1.094 | 2.163 | 0.100 | 0.094 | 0.078–0.113 | 0.140 |
| CIFAR-10 | 3 | 0.753 | 0.583 | 1.612 | 3.018 | 0.100 | 0.101 | 0.080–0.127 | 0.158 |

![Thermal and shot detector noise: σ(z) and layer-wise distribution across the CNN](../results/figures/fig_noise1_model.png)

### 3.5. Effect on CNN fine-tuning: full GPU experiment old vs new

After synchronising with the new v1.1.0 version, noise modelling was repeated **on GPU with the full protocol** (NVIDIA GeForce RTX 2070, JAX 0.6.2/CUDA). We used the v5 3-layer CNN, full CIFAR-10 (50 000/10 000) and MNIST (60 000/10 000), 3 seeds `[42, 123, 777]`, 15 epochs of Off-chip Adam → 3 fine-tuning epochs, batch size 512, all 97 (CIFAR-10) / 117 (MNIST) batches per epoch. Two pairs of regimes were compared:

* `old_typical` (6 bits, 12% drift, Gaussian noise 0.10) vs `new_typical` (6 bits, 12% drift, thermal+shot from the table above);
* `old_harsh` (5 bits, 18% drift, Gaussian noise 0.15) vs `new_harsh` (5 bits, 18% drift, thermal+shot).

Methods: Off-chip Adam (no fine-tuning), QAT/Noise-aware Adam, LM-ΔY, Hybrid DE-ΔY (Pseudoinverse), DE-ΔY (Orthogonal/MZI); all start from the same Off-chip Adam checkpoint. In addition, every trained checkpoint was evaluated on the other noise model at the same bit depth and drift (cross-noise evaluation) to measure the cost of noise-model misspecification. GPU runtime: 737 s (MNIST) and 671 s (CIFAR-10) for the full cycle of 3 seeds × 4 regimes × 5 methods. The earlier CPU pilot (2 seeds, MNIST subsets) is preserved in `results/noise_mzi_benchmark_cpu_pilot/` and is qualitatively consistent with the full GPU run.

The old Gaussian control reproduces the full v5 results (differences ≤0.6 p.p., mainly due to `eval_chunks=8` instead of 20 in v5 and noise-key rounding; e.g., MNIST QAT 98.30/97.46% versus 98.29/97.51% in v5, Hybrid DE-ΔY 96.98/95.39% versus 96.96/95.31%, LM 97.06/95.53% versus 97.04/95.53%; CIFAR-10 QAT 59.55/53.28% versus 59.68/52.71%, Hybrid 57.26/52.17% versus 57.39/52.06%). In the calibration where the RMS noise at $|z|=1$ matches the old σ, switching from homoscedastic to thermal+shot noise shifts accuracy moderately: across the 20 dataset×method×regime pairs the mean new−old shift is −0.03 p.p., the mean absolute shift is 0.23 p.p., and the range is −0.81…+0.52 p.p. Only LM-ΔY on MNIST `harsh` (−0.81 p.p.) slightly exceeds the between-seed spread; in the remaining cases the shift is within 1–2 std. On MNIST `typical`/`harsh`: QAT 98.17/97.35% (shift −0.13/−0.11 p.p.), Hybrid DE-ΔY 96.84/95.06% (−0.14/−0.33), LM 97.01/94.72% (−0.06/−0.81), DE-Orth 95.50/92.86% (−0.10/−0.02). On CIFAR-10 `typical`/`harsh`: QAT 59.33/53.24% (−0.23/−0.04), Hybrid 57.78/52.10% (+0.52/−0.07), LM 57.67/52.63% (+0.22/+0.28), DE-Orth 50.85/47.80% (−0.06/+0.31). Method ordering is preserved: on MNIST QAT leads everywhere; on CIFAR-10 `typical` QAT > Hybrid ≈ LM > DE-Orth > Off-chip Adam, on `harsh` QAT > LM > Hybrid > DE-Orth > Off-chip Adam; in-situ methods still outperform Off-chip Adam on `harsh` by 19–28 p.p. (MNIST) and 19–24 p.p. (CIFAR-10).

Cross-noise evaluation (training on one noise model, testing on the other at the same $b$ and drift) gives a mean absolute difference of 0.17 p.p. and a maximum of 0.51 p.p. (for the 4 in-situ/QAT methods, 0.14 p.p. mean and 0.51 p.p. max; the maximum for Off-chip Adam on MNIST `harsh` is 0.48 p.p. due to large between-seed spread). By dataset: MNIST 0.10 p.p. mean (max 0.48), CIFAR-10 0.23 p.p. (max 0.51). Noise-specification error is small for the calibrated old/new pair, yet systematically measurable and several times larger than the within-seed spread for CIFAR-10 DE-Orth/Hybrid; therefore a fair comparison should state the triple $(\sigma_{\text{th}},\sigma_{\text{shot}},P_{\text{ref}})$ and report cross-noise transfer. The main effect of the new model is not a mean shift but the amplitude-dependent noise distribution (Table B): on MNIST `typical`, with mean σ≈0.11–0.12, noise varies from 0.081–0.083 (p10) to 0.145–0.170 (p90) and 0.165–0.228 (p99); on CIFAR-10, from 0.078–0.080 to 0.109–0.127 (p90) and 0.131–0.158 (p99); bright activations are 1.4–1.8× noisier than dark ones. This effect will grow with higher LO power/dynamic range.

**Table A1. MNIST, full GPU run: chip accuracy (%) for old Gaussian and new thermal+shot noise (3 seeds, 15+3 epochs, mean ± std).**

| Method | old_typical | new_typical | old_harsh | new_harsh |
|---|---:|---:|---:|---:|
| offchip_adam | 94.51 ± 1.45 | 94.55 ± 1.25 | 66.76 ± 11.64 | 66.29 ± 11.68 |
| ft_qat | 98.30 ± 0.16 | 98.17 ± 0.06 | 97.46 ± 0.09 | 97.35 ± 0.07 |
| ft_lm | 97.06 ± 0.17 | 97.01 ± 0.22 | 95.53 ± 0.48 | 94.72 ± 1.47 |
| hybrid_de | 96.98 ± 0.18 | 96.84 ± 0.14 | 95.39 ± 0.24 | 95.06 ± 0.50 |
| ft_de_orth | 95.60 ± 0.11 | 95.50 ± 0.20 | 92.89 ± 0.49 | 92.86 ± 1.40 |

**Table A2. CIFAR-10, full GPU run: chip accuracy (%) for old Gaussian and new thermal+shot noise (3 seeds, 15+3 epochs, mean ± std).**

| Method | old_typical | new_typical | old_harsh | new_harsh |
|---|---:|---:|---:|---:|
| offchip_adam | 43.44 ± 2.62 | 43.87 ± 2.76 | 28.85 ± 0.20 | 28.99 ± 0.23 |
| ft_qat | 59.55 ± 0.67 | 59.33 ± 0.37 | 53.28 ± 0.16 | 53.24 ± 0.25 |
| ft_lm | 57.45 ± 0.33 | 57.67 ± 0.41 | 52.36 ± 0.73 | 52.63 ± 0.53 |
| hybrid_de | 57.26 ± 0.55 | 57.78 ± 0.35 | 52.17 ± 1.33 | 52.10 ± 2.07 |
| ft_de_orth | 50.91 ± 0.76 | 50.85 ± 0.81 | 47.49 ± 1.10 | 47.80 ± 1.10 |

The full cross-noise table (training/testing on different noise models, both directions) and raw CSVs: `results/noise_mzi_benchmark/realistic_cnn_gpu_{summary,raw,curves}.csv` and `results/noise_mzi_benchmark/noise_mzi_tables.md`.

![Full GPU CNN run: old Gaussian noise vs thermal+shot noise (MNIST and CIFAR-10)](../results/figures/fig_noise2_cnn_pilot.png)

---

## 4. Training in MZI Phase-Angle Space

### 4.1. Reck/Givens mesh as a parameterisation of orthogonal matrices

A single MZI implements a real rotation of two modes by an angle $\theta$:
$$
R(\theta)=\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix},
\qquad
\begin{pmatrix}v_i'\\v_j'\end{pmatrix}=R(\theta)\begin{pmatrix}v_i\\v_j\end{pmatrix}.
\tag{M1}
$$
(In the general complex case, external phase shifters $e^{i\varphi}$ are added; for real photonic CNNs real rotations suffice, and the sign of singular values is realised by a phase of $\pi$.) A cascade of $m=n(n-1)/2$ rotations following a QR schedule (column-wise Givens elimination, `mesh_indices` in `src/mzi.py`) parameterises any matrix $U\in SO(n)$:
$$
U(\theta)=R_{m-1}(\theta_{m-1})\cdots R_1(\theta_1)R_0(\theta_0).
\tag{M2}
$$
In the code, `build_orthogonal(theta, n)` evaluates (M2) via `jax.lax.scan`, and `decompose_orthogonal_np(Q)` solves the inverse problem (recovering angles from an orthogonal matrix) with accuracy $\sim10^{-7}$; the test `test_mzi_mesh_roundtrip_orthogonal` checks this for $n=4,8,16$.

An arbitrary real layer $W\in\mathbb{R}^{D\times C}$ ($D\ge C$) is factorised via SVD:
$$
W=U(\theta_U)_{:,:C}\,\operatorname{diag}(\sigma)\,V(\theta_V)^{\top},
\tag{M3}
$$
where $U\in SO(D)$, $V\in SO(C)$, and $\sigma\in\mathbb{R}^C$ are signed singular values (gain/attenuation; the sign is realised by a phase of $\pi$). If $D<C$, $W^{\top}$ is factorised. `factorized_layer_from_matrix_np` performs the SVD and converts $U,V$ to angles; `mzi_layer_matrix` reconstructs $W$ from angles. The reconstruction test gives a maximum error $<10^{-4}$ for layers $16\times8,\ 12\times12,\ 32\times10$.

**Parameter count.** An embedded square Reck mesh requires
$$
m_{\text{Reck}}(D,C)=\frac{D(D-1)}{2}+\frac{C(C-1)}{2}+C
\tag{M4}
$$
phases (plus biases, which remain digital in the experiment). For rectangular layers this is redundant relative to $DC$ weights: at $D\gg C$ the ratio is $\approx D/(2C)$. A rectangular Clebsch–Gordan mesh for semi-orthogonal $U\in\mathbb{R}^{D\times C}$ requires $DC-C(C+1)/2$ rotations, which together with $C(C-1)/2$ rotations of $V$ and $C$ gains gives exactly $DC$ phases. In the experiment (layers $64\to32$ and $32\to16$), $m_{\text{Reck}}/DC$ is moderate: $2544/2048=1.24$ and $632/512=1.23$. For the large layers of the main CNN the picture is different (Table E): $W_3$ ($577\times128$) needs $174\,432$ phases instead of $73\,856$ weights ($2.36\times$), and the readout ($2049\times10$) needs $2\,098\,231$ phases instead of $20\,490$ weights ($102\times$). This is an important practical conclusion: **direct phase-angle training of a layer is advantageous for square/moderately elongated layers (MZI meshes, attention blocks, channel mixers); tall narrow layers require a rectangular CG mesh, 1×1-convolution/low-rank blocks, or a hybrid "phases for the orthogonal part + digital/attenuator scaling".**

### 4.2. Phase quantisation and thermal phase noise

The phase DAC quantises the angle uniformly on $[-\pi,\pi)$:
$$
Q_b^{\phi}(\theta)=\operatorname{wrap}\!\left(\operatorname{round}\!\left(\frac{\operatorname{wrap}(\theta)}{\Delta_b^\phi}\right)\Delta_b^\phi\right),\qquad
\Delta_b^\phi=\frac{2\pi}{2^b}.
\tag{M5}
$$
Training uses a straight-through estimator (STE): $\tilde\theta=\theta+\operatorname{sg}(Q_b^\phi(\theta)-\theta)$. Thermal phase noise/drift is modelled by independent Gaussian offsets for each MZI:
$$
\theta_{\text{hw}}=Q_b^\phi(\theta)+\delta_\theta,\qquad
\delta_\theta\sim\mathcal{N}(0,\sigma_\phi^2),
\tag{M6}
$$
which in the main experiment are fixed for a particular chip (static calibration/thermal shift, analogous to $\delta_\ell$ in the weight model) and can be resampled to test robustness. The model admits an extension to linear thermal crosstalk $\delta_i=\sum_j C_{ij}\theta_j$, but crosstalk is not included in the experiment and is discussed as a limitation/future work.

An important property: **phase errors do not break mesh unitarity**. For any angles $\theta\in\mathbb{R}$, matrix (M2) remains strictly orthogonal ($\|U^{\top}U-I\|_F\sim10^{-6}$–$10^{-5}$ machine precision — Table F), but the implemented transformation rotates relative to the intended one. Hence the "orthogonality error" metric is useless; the right metric is the relative matrix error $\|U(\tilde\theta)-U(\theta)\|_F/\|U(\theta)\|_F$, which grows as $O(\sigma_\phi)$ or $O(\Delta_b^\phi)$ (figure `fig_mzi3_mesh_error.png`). For a non-orthogonal $W=U\Sigma V^{\top}$, phase errors also leave the singular values $\sigma$ unchanged but rotate the left/right bases: the error in $W$ is proportional to singular-value differences and angular errors. This distinguishes MZI parameterisation from a weight DAC: weight quantisation introduces an additive error in every weight (and can zero out small weights), whereas phase quantisation preserves norm/spectrum but accumulates rotation-angle error.

### 4.3. What direct phase-angle training offers: hypotheses and analysis

Let us formulate what a transition from $W$ to $\theta$ as trainable parameters can offer in theory and practice.

**Pros.**
1. **Hardware naturalness and no post-hoc decomposition error.** The trainable parameters are directly the voltages/phases of the MZI-mesh DACs. There is no need to perform SVD after training and hope that phase quantisation and thermal shifts do not spoil the matrix: the optimiser sees quantisation (M5), noise (M6), and can choose angles robust to these perturbations (including avoiding regions where a small phase perturbation strongly changes the matrix when singular values are close).
2. **Orthogonality/spectrum preservation by construction.** Any realisable MZI-mesh matrix is orthogonal (or has prescribed $\sigma$); this is related to the orthogonal M-step of DE-ΔY v5, which empirically stabilised training on a harsh chip. In phase parameterisation this property holds exactly rather than approximately after projection.
3. **Removal of weight drift as a separate error source.** In the weight model $\widetilde W=(1+\delta)\odot Q_b(W)$ the error is multiplicative and nonuniform; in the phase model thermal drift is an additive angle shift, common to all mesh elements and well described by (M6). For thermo-optic MZIs phase drift is often dominant and can be calibrated/compensated; when training phases directly, a thermal-crosstalk matrix can be included in the model and compensation can be learned.
4. **Compatibility with DE-ΔY and the in-situ loop.** DE-ΔY updates weights analytically (Ridge/Procrustes) and remains strictly forward-only. There are three ways to combine it: (a) DE-ΔY updates $W$, then exact SVD factorisation (M3) converts $W$ into phases $(\theta_U,\sigma,\theta_V)$ — "DE→MZI" without changing the search logic; (b) optimisation in phase space by a gradient/analogue method with STE/digital twin (Phase-QAT, as in the experiment); (c) forward-only population search over phases (candidates are perturbations of phase blocks, scored by direct chip forward passes) — strictly forward-only, but the phase-space dimension $\sim3$ thousand for the small MLP and $\sim10^5$–$10^6$ for the CNN makes full coordinate/evolutionary search expensive; practically it is applicable to calibration blocks/last layers or low-dimensional phase subspaces.
5. **Periodicity and 2π symmetry.** Phase space is compact; quantisation is uniform on a circle, which suits DACs and removes the "dead zone" near zero characteristic of linear quantisation of small weights (the dense-MLP problem in v5, where Xavier weights ~0.05 were rounded to zero by a 5–6-bit DAC on $[-3,3]$). This can be especially useful for dense/low-power layers where the weight grid is too coarse.

**Cons and limitations.**
1. **Non-convexity and periodicity.** The map $\theta\mapsto W(\theta)$ is non-linear (sin/cos), has $\pi$/2π symmetries and local minima; optimising phases from scratch is more sensitive to initialisation than linear weights. In the experiment this is seen in slightly higher variance, slower convergence (≈5× epoch time), and −1.32 p.p. for Phase-QAT even on an ideal chip.
2. **Parameterisation redundancy.** A square Reck mesh has more parameters than $DC$ (M4) and a deep rotation sequence; for tall narrow layers (CNN readout) it is unacceptable without a rectangular CG mesh/low-rank blocks.
3. **Biases, scales and non-linearities.** An MZI mesh implements only a linear orthogonal transformation; biases $b$ and singular gains $\sigma$ require separate attenuators/phase shifters or digital/electronic elements. In the experiment biases and the output layer remain digital; this must be remembered when interpreting results.
4. **Additional MZI noises.** Insertion loss, splitter imbalance, thermal crosstalk, thermo-optic inertia and operating-point drift are not modelled; these effects can dominate on a real chip and require calibration/training that accounts for them.
5. **Forward/backward cost.** Building an orthogonal matrix from $O(n^2)$ rotations via `scan` and backpropagating through it is more expensive than one matrix multiplication; on GPU with `jit`/`vmap` this may be acceptable for small $n$, but large layers need optimised mesh simulators/analytic phase gradients.

### 4.4. GPU experiment: Phase-QAT vs Weight-QAT vs Post-hoc SVD

To test these considerations empirically in a controlled setting, we use a compact photonic MLP on MNIST $8\times8$ (after zero-padding 28→32 and 4×4 average pooling; input 64). Architecture: $64\to32\to16\to10$, leaky ReLU ($\alpha=0.4$), MSE regression to logits $\pm2$ (as in v5). The two hidden layers in the phase model are parameterised by MZI meshes (M3) with phases $\theta_U,\theta_V$ and signed $\sigma$; the output layer $16\to10$ and biases are digital (identical for all methods). For the weight model the same two hidden layers have dense weights $W$, quantised by a DAC at the same bit depth and with static multiplicative drift.

Regimes (table): `ideal` (32 bits, no noise/phase errors); `typical` (weight/phase 6 bits, 12% drift for weights, $\sigma_\phi=0.02$ rad for phases, thermal+shot detector `typical`); `harsh` (5 bits, 18% drift, $\sigma_\phi=0.05$ rad, detector `harsh`). **GPU protocol (extended relative to the CPU pilot):** 12 000 train, full test 10 000, batch 256, all 46 batches/epoch, 15 epochs, Adam lr $5\cdot10^{-3}$, 3 seeds `[42, 123, 777]`, NVIDIA RTX 2070 / JAX 0.6.2-CUDA; full run time 1323 s (~22 min). The previous CPU pilot (5120 train / 2000 test, 10 epochs, 2 seeds) is preserved in `results/noise_mzi_benchmark_cpu_pilot/` and is qualitatively consistent with the GPU results. We compare:

1. `w_adam_ideal` — dense weights, ideal Adam training; at chip evaluation weight quantisation, drift and detector noise are applied (analogous to Off-chip Adam).
2. `w_qat` — dense weights, QAT/STE through weight quantisation + drift + detector noise (noise-aware training).
3. `mzi_posthoc` — trained `w_qat` weights are converted to MZI phases via SVD (M3), then evaluated with phase quantisation (M5) and thermal phase offsets (M6) + detector noise. Shows the cost of post-hoc decomposition.
4. `mzi_qat` — direct training of phases $\theta_U,\theta_V,\sigma$ by Phase-QAT with STE through (M5) and static thermal offsets (M6) + detector noise.

| Regime | bits (weight/phase) | Weight drift | Detector: σ_th, σ_shot, P_ref | phase_bits | σφ, rad |
|---|---|---|---|---|---|
| `ideal` | 32 / 32 | 0.00 | 0.00, 0.00, 0.0 | 32 | 0.00 |
| `typical` | 6 / 6 | 0.12 | 0.05, 0.08, 0.5 | 6 | 0.02 |
| `harsh` | 5 / 5 | 0.18 | 0.05, 0.11, 1.0 | 5 | 0.05 |

### 4.5. GPU MZI results and phase-error sensitivity

Results are given in Table C and figure `fig_mzi1_pilot.png` (3 seeds, mean ± std). On an ideal chip, dense methods give 85.73 ± 1.11%, Phase-QAT 84.41 ± 1.22% (−1.32 p.p.): this confirms the accuracy of SVD factorisation (M3) and shows the moderate cost of a non-convex phase parameterisation even without noise. On `typical`: dense ideal — 79.79 ± 2.46%, dense QAT — 83.50 ± 0.58%, post-hoc MZI — 58.49 ± 14.80%, Phase-QAT — 76.23 ± 1.96%. On `harsh`: dense ideal — 66.89 ± 2.26%, dense QAT — 80.80 ± 1.42%, post-hoc MZI — 37.65 ± 10.61%, Phase-QAT — 73.01 ± 2.44%. Key observations: (i) post-hoc conversion of weights to phases is extremely sensitive to phase quantisation and thermal offsets: on `harsh` it loses 43.15 p.p. relative to dense QAT (80.80→37.65) and 29.24 p.p. relative to dense ideal (66.89→37.65), while on `typical` the between-seed spread reaches 14.80 p.p.; (ii) direct phase training (Phase-QAT) recovers +17.74 p.p. on `typical` and +35.36 p.p. on `harsh` relative to post-hoc MZI, reduces the spread to 1.96 and 2.44 p.p., and even outperforms dense ideal on `harsh` (73.01 versus 66.89%, +6.12 p.p.), i.e. STE phase training successfully co-adapts to phase errors; (iii) however dense QAT remains better by 7.27 p.p. (`typical`) and 7.79 p.p. (`harsh`), explained by periodic non-convex optimisation, phase noise/quantisation, Reck-mesh redundancy (1.24× in parameter count), and better conditioning of direct weight optimisation. Per-epoch time (including test evaluation) is 7.10–7.21 s for Phase-QAT versus 1.37–1.43 s for dense QAT (≈5× slower) because of $O(n^2)$ Reck-mesh construction and the backward pass through `scan`.

**Table C. MZI phase-domain GPU experiment (8×8 MNIST MLP, 3 seeds, 15 epochs, 12 000 train / 10 000 test, mean ± std, chip accuracy %).**

| Method | ideal | typical | harsh |
|---|---:|---:|---:|
| w_adam_ideal | 85.73 ± 1.11 | 79.79 ± 2.46 | 66.89 ± 2.26 |
| w_qat | 85.73 ± 1.11 | 83.50 ± 0.58 | 80.80 ± 1.42 |
| mzi_posthoc | 85.73 ± 1.11 | 58.49 ± 14.80 | 37.65 ± 10.61 |
| mzi_qat | 84.41 ± 1.22 | 76.23 ± 1.96 | 73.01 ± 2.44 |

![GPU MZI: dense weights vs post-hoc SVD vs direct phase training](../results/figures/fig_mzi1_pilot.png)

In addition, for the trained `mzi_qat` and `mzi_posthoc` models we performed sweeps over phase-DAC bit depth $b_\phi\in\{4,5,6,7,8,10,32\}$ and thermal phase-noise level $\sigma_\phi\in\{0,0.01,0.02,0.05,0.1\}$ rad with fixed weights (seed 42, Table D, figure `fig_mzi2_sensitivity.png`). The `phase_noise` sweep redraws the static realisation of thermal offsets for each $\sigma_\phi$ (except the value matching training), so curves need not be monotonic on a single seed; they show a general growth of degradation at $\sigma_\phi\ge0.05$–0.1 rad.

#### Phase-DAC quantisation (fixed weights; σφ as in training)

| phase_bits | mzi_qat typical | mzi_posthoc typical | mzi_qat harsh | mzi_posthoc harsh |
|---:|---:|---:|---:|---:|
| 4 | 29.95 | 26.74 | 30.44 | 26.13 |
| 5 | 64.53 | 52.63 | 73.43 | 27.91 |
| 6 | 74.70 | 42.16 | 57.97 | 55.01 |
| 7 | 77.00 | 69.59 | 60.84 | 47.30 |
| 8 | 78.41 | 73.13 | 62.51 | 57.79 |
| 10 | 79.31 | 72.49 | 63.60 | 56.18 |
| 32 | 79.42 | 72.65 | 63.52 | 56.00 |

#### Thermal phase noise (fixed bit depth 6 bits typical / 5 bits harsh; δθ is redrawn)

| σφ, rad | mzi_qat typical | mzi_posthoc typical | mzi_qat harsh | mzi_posthoc harsh |
|---:|---:|---:|---:|---:|
| 0.0 | 73.37 | 75.38 | 35.90 | 62.81 |
| 0.01 | 76.44 | 69.18 | 44.22 | 58.88 |
| 0.02 | 74.70 | 42.16 | 55.69 | 58.76 |
| 0.05 | 58.10 | 44.31 | 73.43 | 27.91 |
| 0.1 | 44.67 | 18.39 | 33.88 | 28.69 |

![Sensitivity to phase-DAC bit depth and thermal phase noise](../results/figures/fig_mzi2_sensitivity.png)

### 4.6. Scaling to the main CNN layers and relation to DE-ΔY

To assess transfer to the v5 architecture, we computed MZI-mesh parameter budgets for its layers (Table E). A square Reck mesh is acceptable for compact layers with $D\approx C$, but for elongated layers of the main CNN ($D\gg C$) it gives $2.36\times$–$102\times$ phase overhead. Practical options: (i) a rectangular Clebsch–Gordan mesh with exactly $DC$ phases; (ii) low-rank factorisation $W\approx U_{D\times r}\Sigma_r V_{r\times C}^{\top}$ with $r\ll C$ (phases for two narrow meshes, attenuators for $\sigma_r$); (iii) MZI parameterisation of only the $C\times C$ channel mixers inside convolutional blocks (convolution uses fixed/digital kernels, while the MZI mesh mixes channels); (iv) hybrid: DE-ΔY updates weights forward-only, then SVD factorisation converts them to phases for chip programming, with phase fine-tuning (Phase-QAT or phase DE) to compensate quantisation/thermal shifts. In the GPU experiment Phase-QAT gives 76.23% on `typical` versus 58.49% for post-hoc SVD and 83.50% for dense QAT, and on `harsh` 73.01% versus 37.65% and 80.80% respectively; this motivates further experiments on rectangular meshes and real calibration data.

**Table E. Phase-parameter budgets for CNN/MLP layers.**

| Layer | Shape (D×C) | Weights DC | Reck phases (M4) | Reck/DC | Rectangular CG mesh |
|---|---|---:|---:|---:|---:|
| CNN W1 | 32×28 | 896 | 902 | 1.01× | 896 |
| CNN W2 | 289×64 | 18496 | 43696 | 2.36× | 18496 |
| CNN W3 | 577×128 | 73856 | 174432 | 2.36× | 73856 |
| CNN readout | 2049×10 | 20490 | 2098231 | 102.40× | 20490 |
| MLP L1 | 64×32 | 2048 | 2544 | 1.24× | 2048 |
| MLP L2 | 32×16 | 512 | 632 | 1.23× | 512 |

**Table F. Relative matrix error of the Reck mesh (n=64) and orthogonality error.**

| phase_bits | σφ=0.00 | σφ=0.01 | σφ=0.02 | σφ=0.05 | orthogonality error (max) |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.8123 | 0.8144 | 0.8146 | 0.8362 | 7.5e-06 |
| 5 | 0.4138 | 0.4264 | 0.4565 | 0.5637 | 8.6e-06 |
| 6 | 0.2255 | 0.2395 | 0.2790 | 0.4571 | 1.1e-05 |
| 8 | 0.0548 | 0.0981 | 0.1712 | 0.3941 | 9.9e-06 |
| 10 | 0.0143 | 0.0825 | 0.1606 | 0.3935 | 1.1e-05 |

The Reck-mesh metrics (Table F, figure `fig_mzi3_mesh_error.png`) confirm that the relative matrix error falls approximately as $2^{-b}$ with phase bit depth (for n=64: 0.812 at 4 bits, 0.414 at 5, 0.226 at 6, 0.055 at 8, 0.014 at 10 without thermal noise) and grows with σφ (at 6 bits and σφ=0.02 it is 0.279, at 0.05 it is 0.457; at 8 bits and σφ=0.02 it is 0.171); the error increases with n because it accumulates over more MZIs (for n=16 at 6 bits it is ~0.096). The orthogonality error remains ≤1.2·10⁻⁵ for all regimes (GPU calculation; the CPU pilot gave ≤6.3·10⁻⁶). This quantitatively illustrates the key difference between phase and weight parameterisation: phase errors do not break unitarity but rotate the transformation, so the quality metric should be matrix deviation/chip accuracy rather than orthogonality violation.

![Relative Reck-mesh matrix error and preservation of orthogonality](../results/figures/fig_mzi3_mesh_error.png)

---

## 5. Discussion: What This Gives for In-Situ Photonic Training

### 5.1. Refining the noise model

1. **Heteroscedasticity matters for an honest Sim-to-Real.** Constant $\sigma_{\text{noise}}$ underestimates shot noise at bright activations and overestimates the thermal floor in the dark; switching to the physical model (N1)–(N2) can change absolute accuracies and relative fine-tuning results (in the full GPU experiment the ordering was preserved, mean absolute shift 0.23 p.p., maximum 0.81 p.p.; see Tables A1–A2). When comparing in-situ methods one should state not a single "noise 0.10" but the triple $(\sigma_{\text{th}},\sigma_{\text{shot}},P_{\text{ref}})$ (plus $p_{\text{scale}}$), as well as temperature/detection mode (direct vs heterodyne).
2. **Cross-noise mismatch is a measurable cost of a wrong model.** If the training noise model does not match chip physics, fine-tuned weights lose accuracy on transfer; in the full GPU experiment this difference averages 0.17 p.p. (maximum 0.51 p.p.; MNIST 0.10, CIFAR-10 0.23 p.p.; the full cross-noise table is in `results/noise_mzi_benchmark/noise_mzi_tables.md`). This motivates noise-aware training (QAT/Phase-QAT) and calibration of noise parameters from dark-current/LO-power measurements.
3. **Model limitations.** We do not model photodetector saturation, dark current as a separate Poisson process, frequency/bandwidth dependence, inter-channel correlations, laser/LO thermal noise, or the quantum limit; all can be added to (N1)–(N2) without changing the `noise_cfg` interface.

### 5.2. MZI phase-angle training

1. **Direct phase training is not "another way to encode weights" but a change of parameter space and noise model.** It removes the post-hoc SVD error, guarantees implementability and orthogonality by construction, enables training of angles robust to phase quantisation/thermal drift, and naturally connects to the orthogonal M-step of DE-ΔY. In the extended GPU experiment Phase-QAT recovers most of the post-hoc SVD loss (+17.74 p.p. on `typical` and +35.36 p.p. on `harsh`), reduces between-seed spread (to 1.96/2.44 p.p.), and outperforms the ideally trained network on `harsh` (+6.12 p.p.), but trails dense QAT by 7.27–7.79 p.p.; maximum accuracy needs either a hybrid scheme (phases for the orthogonal part + direct optimisation of scales/biases) or better conditioning of phase training (better initialisation, phase-error randomisation, rectangular meshes).
2. **Where it gives the most.** For square/near-square MZI meshes (small photonic layers, channel mixers, interferometric blocks), for low-bit DACs and harsh thermal phase noise, and for layers with small weights that suffer from linear weight quantisation. For tall narrow layers (CNN readout, large linear projections), direct square embedding is inefficient in phase count/latency; rectangular CG meshes or hybrid schemes are needed.
3. **Relation to forward-only DE-ΔY.** DE-ΔY remains preferable for strictly forward-only training on a noisy chip, where non-linear adaptation matters and gradients are unavailable. Phase parameterisation complements it: (a) as a hardware backend (after a DE weight update, weights are decomposed into phases); (b) as a way to account for phase noise in the problem formulation (angle constraints, thermal crosstalk); (c) as a low-dimensional calibration layer trained by direct phase search after DE-ΔY. Fully phase-domain DE-ΔY is possible but requires a breakthrough in search dimension/pass cost; it is an open problem.

### 5.3. Limitations of this work

* **Budget of the new experiments.** The noise experiment uses the full GPU protocol (3 seeds, full CIFAR-10/MNIST, 15+3 epochs); the MZI experiment uses an extended but not full MNIST-8×8 protocol (12 000 train out of 60 000, full test 10 000, 3 seeds, 15 epochs), because $O(n^2)$ Reck-mesh construction makes a full 60 000 pass substantially more expensive. Earlier reduced-budget CPU pilots are preserved in `results/noise_mzi_benchmark_cpu_pilot/`; absolute MZI-experiment values should not be mixed with the v5 CNN tables.
* **One architecture for the phase experiment.** The MZI experiment uses a compact MLP with two hidden layers; the output layer and biases are digital. Transfer to convolutional CNN/ResNet layers, rectangular CG meshes, complex (with external phases) MZI and hardware measurements is future work.
* **Phase-error model.** Independent static Gaussian phase offsets and uniform quantisation are included; thermal crosstalk, insertion loss, MZI imbalance, time drift and calibration procedures are not. On a real chip these effects may quantitatively change the conclusions.
* **Noise model.** The Gaussian shot-noise approximation is valid for a sufficient photon number; the exact Poisson mode is implemented but not used in the main runs. Regime parameters are calibrated to the old $\sigma_{\text{noise}}$ at $|z|=1$; other calibrations/LO powers/temperatures will give different absolute numbers.

---

## 6. Conclusion

1. **Photonic chip noise was refined to the sum of thermal and shot noise** with heteroscedastic variance $\sigma_\xi^2(z)=\sigma_{\text{th}}^2+\sigma_{\text{shot}}^2(P_{\text{ref}}+p_{\text{scale}}|z|)$; regimes, an optional exact Poisson sampler, and integration with existing solvers and evaluation were implemented without changing v5 behaviour when the new model is disabled. The full GPU experiment on CIFAR-10 and MNIST (3 seeds, 15+3 epochs, full datasets) shows that the new model changes absolute accuracy moderately (mean |shift| 0.23 p.p., max 0.81 p.p., method ordering preserved), while cross-noise mismatch averages 0.17 p.p. (max 0.51 p.p.); the old Gaussian control reproduces v5 within ≤0.6 p.p.
2. **Direct MZI phase-angle training** was implemented through a Reck/Givens mesh and SVD factorisation $W=U(\theta_U)_{:,:C}\operatorname{diag}(\sigma)V(\theta_V)^{\top}$ with phase quantisation (STE) and thermal phase noise. It is shown that phase errors preserve mesh unitarity exactly but rotate the transformation; in the extended GPU experiment Phase-QAT (76.23/73.01% on `typical`/`harsh`) substantially outperforms post-hoc SVD conversion (58.49/37.65%), but trails dense QAT (83.50/80.80%), and on an ideal chip trails dense methods by 1.32 p.p. We identified limitations (periodic non-convex parameterisation, Reck-mesh redundancy for elongated layers, need for crosstalk calibration, ≈5× epoch time) and practical scaling paths (rectangular CG mesh, low-rank/channel MZI blocks, hybrid with DE-ΔY).
3. **Practical recommendations.** For chip simulation, use thermal+shot noise with explicit $(\sigma_{\text{th}},\sigma_{\text{shot}},P_{\text{ref}})$ and report a cross-noise check; for in-situ training on a degraded chip, retain DE-ΔY/hybrid DE-ΔY as the forward-only method, and when programming MZI meshes, apply SVD decomposition of weights into phases followed by phase calibration/Phase-QAT where mesh dimensionality is acceptable. For elongated CNN layers, use rectangular/low-rank meshes or hybrid parameterisation rather than a square embedding.

---

## 7. AI Assistance Disclosure

This work was performed in a hybrid "human + AI assistant" mode, continuing the v5 study. The **human author** posed the questions about a physically more accurate noise model (thermal+shot) and about moving to direct MZI phase angles as trainable parameters, and defined the requirements for fair comparison and interpretation. The **AI assistant (OpenCode, DeepSeek V4.1 Flash)** implemented the modules `src/photonic_noise.py`, `src/mzi.py`, the experimental scripts `run_noise_mzi_pilot.py`, `run_realistic_cnn_pilot.py`, the tests `tests/test_noise_mzi.py`, conducted the full/extended GPU experiments (as well as the preceding CPU pilots), built the tables/figures and drafted article v6. All numerical values were obtained programmatically from CSV artefacts; the AI did not substitute results. Responsibility for the scientific content and final conclusions rests with the human author.

---

## 8. Data and Code Availability

Code, aggregated CSVs, tables and figures are available in the repository https://github.com/saysaysx/in-situ-de-photonic-learning and in the `photo_neuro` project (version v6). New artefacts: `src/photonic_noise.py`, `src/mzi.py`, `run_noise_mzi_pilot.py`, `run_realistic_cnn_pilot.py`, `tests/test_noise_mzi.py`, `results/noise_mzi_benchmark/*` (GPU results), `results/noise_mzi_benchmark_cpu_pilot/*` (original CPU pilot), `results/gpu_noise_cnn_{mnist,cifar}`, `results/gpu_noise_mzi`, `results/figures/fig_noise*.png`, `fig_mzi*.png`. Full v5 results and previous manuscripts are preserved in `results/de_benchmark/`, `paper/manuscript_de_v5.md` and `paper/archive/`. Tests run without GPU (`PYTHONPATH=. python3 tests/test_noise_mzi.py`).

---

## Appendix A. Reproduction Commands

```bash
# Tests for the new noise model and MZI parameterisation (no GPU)
PYTHONPATH=. python3 tests/test_noise_mzi.py

# Full GPU CNN experiment: old Gaussian vs new thermal+shot, cross-noise evaluation
# (run on NVIDIA RTX 2070 / JAX 0.6.2-CUDA via experiments/run_gpu_experiment.py)
PYTHONPATH=. python3 run_realistic_cnn_pilot.py \
  --dataset mnist --seeds 42,123,777 --pretrain-epochs 15 --ft-epochs 3 \
  --batch-size 512 --max-batches 0 --train-size 0 --test-size 0 \
  --methods offchip_adam,ft_qat,ft_lm,hybrid_de,ft_de_orth \
  --regimes old_typical,new_typical,old_harsh,new_harsh \
  --output-dir results/noise_mzi_benchmark
# for CIFAR-10: replace --dataset mnist with --dataset cifar10

# Extended GPU MZI phase-domain experiment (3 seeds, 15 epochs, 12000 train / 10000 test)
PYTHONPATH=. python3 run_noise_mzi_pilot.py \
  --seeds 42,123,777 --epochs 15 --batch-size 256 --max-batches 0 \
  --train-size 12000 --test-size 0 --lr 0.005 --regimes ideal,typical,harsh \
  --methods w_adam_ideal,w_qat,mzi_posthoc,mzi_qat --run-mode gpu_extended \
  --output-dir results/noise_mzi_benchmark

# Reproduction of the original v1.1.0 CPU pilot (reduced budget)
PYTHONPATH=. python3 run_noise_mzi_pilot.py \
  --seeds 42,123 --epochs 10 --max-batches 40 --train-size 5120 --test-size 2000 \
  --lr 0.005 --regimes ideal,typical,harsh \
  --methods w_adam_ideal,w_qat,mzi_posthoc,mzi_qat \
  --output-dir results/noise_mzi_benchmark_cpu_pilot
PYTHONPATH=. python3 run_realistic_cnn_pilot.py \
  --seeds 42,123 --pretrain-epochs 3 --ft-epochs 3 --batch-size 256 --max-batches 10 \
  --train-size 2560 --test-size 1500 \
  --methods offchip_adam,ft_qat,ft_lm,hybrid_de,ft_de_orth \
  --regimes old_typical,new_typical,old_harsh,new_harsh \
  --output-dir results/noise_mzi_benchmark_cpu_pilot

# Tables and figures
PYTHONPATH=. python3 scripts/build_noise_mzi_tables.py
PYTHONPATH=. python3 plot_noise_mzi_figures.py
```

## Appendix B. Sources of Tables and Figures

| Table / figure | Data source |
|---|---|
| Tables A1–A2 (CNN old vs new, cross-noise) | `results/noise_mzi_benchmark/realistic_cnn_gpu_{mnist,cifar}_summary.csv`, `realistic_cnn_gpu_summary.csv`, `noise_mzi_tables.md` |
| Table B (activation statistics and σ(z)) | `results/noise_mzi_benchmark/noise_activation_stats_{mnist,cifar}.csv` |
| Table C (MZI GPU) | `results/noise_mzi_benchmark/mzi_pilot_summary.csv` |
| Table D (phase sensitivity) | `results/noise_mzi_benchmark/phase_sensitivity.csv` |
| Table E (layer parameter budgets) | calculation from formulas (M4) / `src/mzi.py` |
| Table F (Reck-mesh matrix error) | `results/noise_mzi_benchmark/mzi_mesh_diagnostics.csv` |
| Fig. 1 (`fig_noise1_model.png`) | `plot_noise_mzi_figures.py`, `noise_activation_stats_{mnist,cifar}.csv` |
| Fig. 2 (`fig_noise2_cnn_pilot.png`) | `realistic_cnn_gpu_summary.csv` |
| Fig. 3 (`fig_mzi1_pilot.png`) | `mzi_pilot_summary.csv` |
| Fig. 4 (`fig_mzi2_sensitivity.png`) | `phase_sensitivity.csv` |
| Fig. 5 (`fig_mzi3_mesh_error.png`) | `mzi_mesh_diagnostics.csv` |

---

## References

References [1]–[27] are taken from v5; new sources are [28]–[35].

[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11):2278–2324, 1998. DOI: 10.1109/5.726791.

[2] K. Levenberg. A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics*, 2(2):164–168, 1944. DOI: 10.1090/qam/10666.

[3] D. W. Marquardt. An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics*, 11(2):431–441, 1963. DOI: 10.1137/0111030.

[4] D.-H. Lee, S. Zhang, A. Fischer, and Y. Bengio. Difference Target Propagation. arXiv:1412.7525, 2015 (ECML PKDD 2015).

[5] A. Nøkland. Direct Feedback Alignment Provides Learning in Deep Neural Networks. arXiv:1609.01596, 2016 (NeurIPS 2016).

[6] G. Hinton. The Forward-Forward Algorithm: Some Preliminary Investigations. arXiv:2212.13345, 2022.

[7] Y. Shen, N. C. Harris, S. Skirlo, et al. Deep learning with coherent nanophotonic circuits. *Nature Photonics*, 11(7):441–446, 2017. DOI: 10.1038/nphoton.2017.93.

[8] T. W. Hughes, M. Minkov, I. A. D. Williamson, and S. Fan. Training of photonic neural networks through in situ backpropagation and gradient measurement. *Optica*, 5(7):864–871, 2018. DOI: 10.1364/OPTICA.5.000864.

[9] L. G. Wright, T. Onodera, M. M. Stein, T. Wang, D. T. Schachter, Z. Hu, and P. L. McMahon. Deep physical neural networks trained with backpropagation. *Nature*, 601(7894):549–555, 2022. DOI: 10.1038/s41586-021-04223-6.

[10] S. Pai, Z. Sun, T. W. Hughes, et al. Experimentally realized in situ backpropagation for deep learning in photonic neural networks. *Science*, 380(6643):398–404, 2023. DOI: 10.1126/science.ade8450.

[11] G. Zhao, X. Shu, and R. Zhou. High-performance real-world optical computing trained by in situ gradient-based model-free optimization. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2024. DOI: 10.1109/TPAMI.2024.3466853 (arXiv:2307.11957).

[12] S. Bandyopadhyay, A. Sludds, S. Krastanov, et al. Single chip photonic deep neural network with accelerated training. *Nature Photonics*, 18:1335–1343, 2024. DOI: 10.1038/s41566-024-01567-z.

[13] Z. Wang, K. Müller, M. Filipovich, J. Launay, R. Ohana, G. Pariente, S. Mokaadi, C. Brossollet, et al. Streamlined optical training of large-scale modern deep learning architectures with direct feedback alignment. *Proceedings of the National Academy of Sciences*, 123(20):e2532022123, 2026. DOI: 10.1073/pnas.2532022123 (arXiv:2409.12965, 2024).

[14] G. Kosmella, R. Stabile, and J. Sanders. In situ fine-tuning of in silico trained Optical Neural Networks. arXiv:2506.22122, 2025.

[15] A. Skalli, S. Sunada, M. Goldmann, M. Gebski, S. Reitzenstein, J. A. Lott, T. Czyszanowski, and D. Brunner. Model-free front-to-end training of a large high performance laser neural network. arXiv:2503.16943, 2025.

[16] Z. Guo, A. Aadhi, A. N. McCaughan, A. N. Tait, N. Youngblood, S. M. Buckley, and B. J. Shastri. Fully analog end-to-end online training with real-time adaptibility on integrated photonic platform. arXiv:2506.18041, 2025.

[17] G. Moustakas, A. Bogris, and C. Mesaritakis. Programmable Optical Spectrum Shapers as Computing Primitives for Accelerating Convolutional Neural Networks. arXiv:2512.20580, 2025.

[18] Y. Ren, Y. Zheng, R. Liu, M. Wang, and Y. Cheng. A native signed incoherent photonic matrix core on thin-film lithium niobate supporting in situ backpropagation. arXiv:2609.27709, 2026.

[19] Y. Guo, F. Braun, B. Ketelaar, S. Tan, R. Norte, and S. Kumar. Local learning for stable backpropagation-free neural network training towards physical learning. arXiv:2603.24790, 2026.

[20] S. Ranjan, S. Thakral, and A. Sehgal. Photonic convolutional neural network with pre-trained in situ training. arXiv:2604.02429, 2026.

[21] R. Storn and K. Price. Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces. *Journal of Global Optimization*, 11:341–359, 1997. DOI: 10.1023/A:1008202821328.

[22] T. Salimans, J. Ho, X. Chen, S. Sidor, and I. Sutskever. Evolution Strategies as a Scalable Alternative to Reinforcement Learning. arXiv:1703.03864, 2017.

[23] D. Brockhoff, A. Auger, N. Hansen, D. V. Arnold, and T. Hohm. Mirrored Sampling and Sequential Selection for Evolution Strategies. In *Parallel Problem Solving from Nature (PPSN XI)*, LNCS 6238, pp. 11–21, 2010.

[24] J. Carolan, C. Harrold, C. Sparrow, et al. Universal linear optics. *Science*, 349(6249):711–716, 2015. DOI: 10.1126/science.aab3642.

[25] J. C. Gower and G. B. Dijksterhuis. *Procrustes Problems*. Oxford University Press, 2004. DOI: 10.1093/acprof:oso/9780198510581.001.0001.

[26] J. Gu, H. Zhu, C. Feng, Z. Jiang, R. T. Chen, and D. Z. Pan. L2ight: Enabling On-Chip Learning for Optical Neural Networks via Efficient in-situ Subspace Optimization. arXiv:2110.14807, 2023.

[27] Z. Zheng, Z. Duan, H. Chen, R. Yang, S. Gao, H. Zhang, H. Xiong, and X. Lin. Dual adaptive training of photonic neural networks. arXiv:2212.06141, 2023.

[28] M. Reck, A. Zeilinger, H. J. Bernstein, and P. Bertani. Experimental realization of any discrete unitary operator. *Physical Review Letters*, 73(1):58–61, 1994. DOI: 10.1103/PhysRevLett.73.58.

[29] W. R. Clements, P. C. Humphreys, B. J. Metcalf, W. S. Kolthammer, and I. A. Walmsley. Optimal design for universal multiport interferometers. *Optica*, 3(12):1460–1465, 2016. DOI: 10.1364/OPTICA.3.001460.

[30] J. B. Johnson. Thermal agitation of electricity in conductors. *Physical Review*, 32(1):97–109, 1928. DOI: 10.1103/PhysRev.32.97.

[31] H. Nyquist. Thermal agitation of electric charge in conductors. *Physical Review*, 32(1):110–113, 1928. DOI: 10.1103/PhysRev.32.110.

[32] W. Schottky. Über spontane Stromschwankungen in verschiedenen Elektrizitätsleitern. *Annalen der Physik*, 362(23):541–567, 1918. DOI: 10.1002/andp.19183622304.

[33] G. P. Agrawal. *Fiber-Optic Communication Systems*, 4th ed. Wiley, 2010 (receiver shot/thermal noise).

[34] T. Burgwal, W. R. Clements, D. H. Smith, J. C. Gates, and I. A. Walmsley. Using an imperfect photonic network to implement random unitaries. *Optics Express*, 25(23):28236–28245, 2017. DOI: 10.1364/OE.25.028236.

[35] R. Hamerly, L. Bernstein, A. Sludds, M. Soljačić, and D. Englund. Large-scale optical neural networks based on photoelectric multiplication. *Physical Review X*, 9(2):021032, 2019. DOI: 10.1103/PhysRevX.9.021032.
