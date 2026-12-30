# Breaking the Linearisation Barrier in In-Situ Photonic Learning: Forward-Only Evolutionary $\Delta Y$ Search and Orthogonal MZI Weight Updates

**Author:** Alexander Sukhanov · *Independent Researcher* · 26 December 2026  
**Repository:** https://github.com/saysaysx/in-situ-de-photonic-learning  
**Software / concept DOI:** https://doi.org/10.5281/zenodo.25661276  
**License:** article, tables and figures — CC BY 4.0; code — MIT · © 2026 Alexander Sukhanov

**How to cite:** Sukhanov, A. (2026). *Breaking the Linearisation Barrier in In-Situ Photonic Learning: Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates* (v5). Preprint / technical report, GitHub / Zenodo. https://github.com/saysaysx/in-situ-de-photonic-learning

---

## Abstract

In-situ training of photonic neural networks uses forward passes through a physical chip to account for weight quantisation, static variation (drift), and detector noise. However, the previous **LM-ΔY** method sought target shifts of hidden-layer activations via linear backpropagation: the Jacobian of the upper layers was evaluated at the current point, and the normal equations were solved by conjugate gradients (CG). Such linearisation ignores the non-linearities of the upper layers at large shifts and accumulates error as the target is propagated from layer to layer. 
This work proposes **In-situ DE-ΔY** (Differential Evolution in Activation Space): for a selected hidden layer $i$, a population of $K=8$ antithetic perturbation candidates is generated in the activation space $Y_i$; each candidate is passed through the remaining upper layers of the **real noisy photonic chip** (5–6-bit quantisation, 12–18% drift, detector noise 0.10–0.15), after which surviving candidates that yield a positive reduction in the global error are blended in proportion to their gain to form a non-linear target $Y_i^{\text{opt}}$. Weights are updated by an analytical M-step in two variants: a Ridge pseudoinverse and an orthogonal Procrustes projection onto the manifold of semi-orthogonal matrices $W_{\text{orth}}=UV^{\top}$ obtained from the SVD of $X^{\top}Z_{\text{target}}$, which is suitable for MZI networks. Stochastic sub-chain mixing across batches prevents greedy overfitting of the upper layer alone. A comprehensive comparative experiment on CIFAR-10 and MNIST (six methods, four chip-degradation regimes, 3 seeds, 15 epochs) shows that replacing linear backpropagation with direct population-based search for a non-linear target substantially reduces degradation on harsh chips. 
On CIFAR-10, In-situ Linear LM-ΔY achieves 46.33 ± 0.51% (`typical`, 6-bit/12%) and 42.49 ± 1.62% (`harsh`, 5-bit/18%), whereas DE-ΔY (Pseudoinverse) achieves 46.36 ± 0.97% and 45.01 ± 0.20%, and DE-ΔY (Orthogonal/MZI) achieves 47.06 ± 0.50% and 46.69 ± 0.52% (+0.73 and +4.20 p.p. over LM). On MNIST, LM achieves 91.87 ± 0.50% (`typical`) and 79.56 ± 7.50% (`harsh`), while DE-ΔY (Orthogonal/MZI) achieves 92.20 ± 0.48% and 90.10 ± 3.43% (+0.33 and +10.54 p.p.); Pseudoinverse is unstable on `harsh` (78.59 ± 21.20% owing to the collapse of one seed). At the same time, DE-ΔY is 1.18–1.19× faster than LM in epoch time on GPU (3.69–3.71 s versus 4.41 s on CIFAR-10 `typical`; 4.16–4.19 s versus 4.92 s on MNIST) owing to parallelisation of the population via `vmap` and elimination of the host CG solver, but it requires approximately 8.3–8.5× more candidate passes through the upper chip layers (12,069 versus 1,455 base passes on CIFAR-10; 14,867 versus 1,755 on MNIST). 
Hybrid fine-tuning of the Off-chip Adam model with 3 epochs of DE-ΔY raises its accuracy on CIFAR-10 from 43.40 ± 2.70% to 57.39 ± 0.53% (`typical`) and from 28.78 ± 0.30% to 52.06 ± 1.43% (`harsh`), and on MNIST from 94.63 ± 1.38% to 96.96 ± 0.22% and from 66.62 ± 11.79% to 95.31 ± 0.16%, approaching QAT/Noise-aware Adam (57.95/54.35% and 98.08/97.44% in the previous full run) without accessing digital gradients through the physical weights. Among alternative 3-epoch fine-tuning methods initialised from the same Off-chip Adam model, QAT/Noise-aware Adam achieved the best accuracy (CIFAR-10 59.68/52.71%, MNIST 98.29/97.51% for `typical`/`harsh`), whereas LM-ΔY was statistically on par with Hybrid DE-ΔY (57.46/51.94% and 97.04/95.53%) but slower and reliant on CG, while Orthogonal/MZI, DFA, and Sliding Window were inferior. 
Introducing fixed residual-shortcut connections into layers 2–3 is not a free improvement: residual + Pseudoinverse improves CIFAR-10 `ideal`/`light` (+1.25/+1.03 p.p.) and markedly stabilises MNIST `harsh` (+12.23 p.p., with std falling from 21.20 to 0.87 p.p.), whereas residual + Orthogonal helps on `light`/`typical` but degrades `harsh` (−6.98 p.p. on CIFAR-10, −3.19 p.p. on MNIST). We separately analyse why Hinton's classical Forward-Forward yields only 33.82 ± 1.58% on CIFAR-10 `ideal` and 81.34 ± 2.44% on MNIST `ideal` in our setting (0 chip passes, 8.5–9.9 s per epoch): the local goodness objective and spatial label modulation transfer poorly to a compact 3-layer CNN and a noisy chip. We additionally examine EMA transfer/fine-tuning (which provides no significant gain beyond DE-ΔY; Section 5.10), review the literature on architectures and state-of-the-art results (PCNN 94.49% on photonic MNIST / 97.45% digital twin; L2ight ResNet-18 93.91% on CIFAR-10 in simulation; Section 2.1), and conduct an experiment on the standard 5-layer MLP 784–500–100–100–10 from GIFT (Hybrid DE-ΔY 96.35% on MNIST typical; on harsh, the dense MLP requires weight scaling/QAT; Section 5.11). All experiments were run strictly on GPU; the article includes a transparent AI Assistance Disclosure and acknowledgements documenting the research history.

**Keywords:** photonic neural networks, in-situ training, differential evolution, antithetic sampling, non-linear activation optimisation, orthogonal matrices, MZI, Procrustes, backpropagation-free machine learning, noise robustness, Sim-to-Real gap.

---

## 1. Introduction

Photonic and analogue accelerators perform matrix multiplications at the speed of light and with potentially low energy consumption, but training them on a physical chip faces a **Sim-to-Real gap**: weights trained by digital Adam in ideal arithmetic are distorted after transfer to the chip by DAC/phase-shifter bit quantisation, static fabrication variation (drift), and photodetector noise. In the previous version of this study (LM-ΔY), it was shown that classical Off-chip Adam on a typical chip (6-bit, 12% drift, noise 0.10) loses more than 14–18 percentage points, whereas the in-situ LM-ΔY + Random Sub-chains method, which uses exactly one physical forward pass per batch, ranks first among in-situ methods without backpropagation through physical weights but is inferior to QAT/Noise-aware Adam in absolute accuracy.

The key limitation of LM-ΔY is **linear backpropagation of $\Delta Y$**: for layer $\ell$, it linearises the mapping of the upper layers at the current point, computes the Jacobian $J_\ell$ via `jax.vjp`/`jax.jvp`, and solves the normal equations $(J_\ell^{\top}J_\ell+\mu I)\Delta=J_\ell^{\top}(Y_{\ell+1}^{\text{opt}}-\Phi(Y_\ell))$ by conjugate gradients. This scheme has three fundamental drawbacks:

1. **The linearisation barrier.** When propagating through non-linear leaky ReLU activations, quantised weights, and noisy upper layers, the linear model $Y_{\ell+1}\approx \Phi(Y_\ell)+J_\ell\Delta$ becomes increasingly inaccurate as the required shift grows and chip degradation worsens. Cascading such linearised targets from top to bottom accumulates error.
2. **The linearisation point.** The Jacobian is computed for the ideal (digital) `forward_conv` function with the current weights rather than for the actual noisy, quantised pathway; consequently, the optimisation does not "see" local quantisation and noise non-linearities when forming the target.
3. **Dependence on derivatives.** The use of `vjp`/`jvp`/`cg` requires differentiability and is not strictly forward-only with respect to the upper layers.

**The idea of this work is to replace linear backpropagation with population-based direct search for the target in activation space.** Instead of computing a Jacobian, we ask the chip itself: "What happens to the global error at the network output if the activation of layer $i$ is shifted in the direction $+v_k$ or $-v_k$?" Each answer is obtained by a **real forward pass** through the upper layers of the noisy photonic chip; no reverse derivatives or linearisation are used. Candidate selection and weighted blending of the surviving directions form a non-linear target $Y_i^{\text{opt}}$, which is then fitted by the weights in an analytical M-step.

The contributions of this work are as follows:

1. **The In-situ DE-ΔY method:** a formalisation of population-based search for a non-linear $\Delta Y$ in activation space with antithetic pairs $+v_k,-v_k$ ($K=8$), measurement of the actual reduction in global error on the noisy chip, proportional blending of surviving candidates, and an optional DE difference vector $F(v_{\text{best}}-v_{\text{second}})$.
2. **Two analytical M-steps:** a Ridge pseudoinverse and an orthogonal Procrustes/MZI projection $W_{\text{orth}}=UV^{\top}$ from the SVD of $X^{\top}Z_{\text{target}}$, with a smooth projection onto the manifold of rotations (semi-orthogonal matrices for rectangular layers).
3. **Stochastic mixing of layers/sub-chains** across batches (top / mid / full), which reduces greedy overfitting of the upper block and distributes candidate passes across layers.
4. **A strictly forward-only JAX implementation** with `@jax.jit`, without `jax.vjp`, `jax.jvp`, `jax.grad`, or `cg` in the DE solver; assertion tests verify orthogonality, antitheticity, and the absence of automatic differentiation.
5. **A comprehensive GPU benchmark** on CIFAR-10 and MNIST: Off-chip Adam, In-situ Photonic DFA, In-situ Linear LM-ΔY, In-situ DE-ΔY (Pseudoinverse), In-situ DE-ΔY (Orthogonal/MZI), and Hybrid Fine-tuning (3 epochs of DE-ΔY on top of Off-chip Adam), across 4 chip-degradation regimes, 3 seeds, and 15 epochs, measuring accuracy, epoch time, and the numbers of base and candidate physical passes.
6. **An AI Assistance Disclosure section** transparently describing which parts of the work were performed with the help of an AI assistant and which were performed by the human author.

---

## 2. Related Work

**Local and backpropagation-free learning algorithms.** Classical backpropagation [1], together with the least-squares methods of Levenberg [2] and Marquardt [3], forms the basis of LM-ΔY. Alternatives that avoid backpropagation through physical weights—Difference Target Propagation [4], Direct Feedback Alignment [5], and Forward-Forward [6]—either require additional passes and special labelling or suffer from the bias of random projections. The previous version of this work showed that, under a budget of one physical forward pass per batch, in-situ LM + Random Sub-chains outperforms DFA and Forward-Forward on degraded chips (CIFAR-10 and MNIST) but is inferior to QAT/STE in absolute accuracy.

**Evolutionary and gradient-free optimisation.** Differential evolution [21] and Evolution Strategies [22] optimise parameters from a finite number of function evaluations, using antithetic/mirrored sampling to reduce the variance of the gradient estimator [23]. Unlike parametric search in weight space, this work applies population-based search **in the activation space of a hidden layer**, with the fitness function evaluated by a real forward pass through the upper layers of the photonic chip. This is related to the idea of gradient-free in-situ optimisation in G-MFO [11] and model-free training of optical systems [14,15], but with an explicit separation of roles: population-based search forms a non-linear activation target, while the weights are updated analytically (Ridge/Procrustes), which sharply reduces the number of required passes compared with coordinate-wise or parametric search.

**In-situ training of photonic computing systems.** Programmable photonic circuits based on Mach–Zehnder interferometers [7], in-situ adjoint backpropagation [8,10], physical training [9], single photonic chips with accelerated training [12], DFA for large architectures [13], analogue online training [16], spectral shapers [17], signed photonic matrix cores [18], the local forward-only algorithm FFzero [19], and pre-trained photonic CNNs with in-situ fine-tuning [20] all demonstrate rapid progress. This work remains within the paradigm of **forward-only in-situ training without backpropagation through physical weights** and specifically addresses the limitation of linear target propagation, without requiring adjoint or bidirectional passes.

**Orthogonal matrices and MZI networks.** Rotation/semi-orthogonal matrices are naturally implemented by MZI meshes [7,24]; the nearest-orthogonal-matrix problem is the classical Procrustes problem [25], whose solution is given by polar decomposition/SVD. In this work, the orthogonal M-step replaces the Ridge pseudoinverse for DE-updated convolutional layers, providing a hardware-friendly alternative while preserving accuracy through a smooth step $\beta$ (see Section 5).

### 2.1. Standard Architectures and State-of-the-Art Results in the Literature

To situate our compact 3-layer CNN relative to work on in-situ/on-chip training of photonic networks, we compiled published architectures and accuracies (Table 1). The protocols differ across studies (physical chip versus simulator, training from scratch versus fine-tuning a digital twin, different datasets and epoch budgets), so the table provides reference points rather than a strict ranking.

**Table 1.** Overview of architectures and accuracies for in-situ/on-chip training of photonic and optical networks (based on publications from 2018–2026). Sources: arXiv:2604.02429, arXiv:2110.14807, arXiv:2506.22122, arXiv:2307.11957, arXiv:2512.20580, arXiv:2208.01623, arXiv:2503.16943, arXiv:2212.06141, arXiv:2603.24790.

| Study | Platform / method | Dataset | Architecture | Accuracy |
|---|---|---|---|---|
| Ranjan et al., 2026 [20] (PCNN) | All-photonic CNN (MZI, MMI, microring) + digital twin + gradient-free in-situ training | MNIST | Photonic CNN: convolutions, max-pooling, non-linearity, FC | **97.45%** (digital twin), **94.49%** (chip) |
| L2ight, Gu et al., 2023 [26] | In-situ subspace learning / zero-order optimisation (simulation, imperfect optical tensor processor) | CIFAR-10; MNIST; Fashion-MNIST | **ResNet-18**, VGG-8; CNN-S `CONV8K3S2–CONV6K3S2–FC10`; CNN-L `{CONV64K3}×3–Pool5–FC10` | **93.91 ± 0.02%** (ResNet-18, CIFAR-10), 90.20 ± 0.05% (VGG-8)—simulation |
| GIFT, Kosmella et al., 2025 [14] | In-situ fine-tuning of an ONN using gradient information about noise | MNIST | **5-layer FFN 784–500–100–100–10** (tanh); deeper 784–500–250–250–100–50–10 | up to **+28% relative** gain under noise misspecification |
| G-MFO, Zhao et al., 2024 [11] | Gradient-based model-free in-situ training of diffractive systems | MNIST, Fashion-MNIST | 1–2 phase layers 128×128 (16,384 parameters per layer) | 83.1% / 74.0% (single-layer experiment); two-layer simulator outperforms hybrid training |
| Moustakas et al., 2025 [17] | Programmable spectral shapers (16/6 optical nodes) | Fashion-MNIST | Convolutional optical node based on spectral kernels | **90.1%** (16 nodes, BP), 89.4% (6 nodes, BP), **88.54%** (6 nodes, FF); experiment −0.2% |
| FICONN, Bandyopadhyay et al., 2024 [12] | Integrated coherent photonic network: 12 NOFU + 3 CMXU | Vowel | 3-layer DNN | **92.7%** (in-situ = digital with the same number of weights) |
| Skalli et al., 2025 [15] | LA-VCSEL optical neural network; model-free algorithms | MNIST (one-vs-all) | 100-node VCSEL network with Boolean readout | ~84% (LA-VCSEL), ~92% (linear model), ~97.5% (100-node software FFNN) |
| Zheng et al., 2023 [27] (DAT) | Dual adaptive training of diffractive PNNs | MNIST, Fashion-MNIST | DPNN-S (1 block), DPNN-M (7 blocks) | outperforms in-silico deployment and PAT |
| Guo et al., 2026 [19] (FFzero) | Forward-only local learning without backprop/autodiff; simulated photonic network | classification/regression | MLP and CNN | stable training without BP (conceptual reference point) |
| **This work (DE-ΔY)** | In-situ DE-ΔY + Pseudoinverse/Orthogonal-MZI; Hybrid; strictly forward-only | CIFAR-10, MNIST | 3-layer CNN (32/64/128 channels, ~113.7k parameters) + readout | CIFAR-10: 47.06/46.69% (Orth, typical/harsh), Hybrid 57.39/52.06%; MNIST: 92.20/90.10%, Hybrid 96.96/95.31% |

**Published state-of-the-art reference points.** Among studies on in-situ/on-chip training of photonic networks, the highest accuracy on MNIST on photonic hardware is reported for PCNN (Ranjan et al., 2026): **94.49%** on the chip and **97.45%** for the differentiable digital twin; on CIFAR-10 in ONN simulation, the highest accuracy is reported for L2ight with **ResNet-18**: **93.91 ± 0.02%** (and 90.20 ± 0.05% with VGG-8). However, L2ight uses a pre-trained subspace mapping and approximate gradients rather than strictly forward-only search. On Fashion-MNIST, the best reference point in our review is the spectral shaper (Moustakas et al., 2025): **90.1%** (BP, 16 nodes) and **88.54%** (Forward-Forward, 6 filters). Our Off-chip Adam on a 3-layer CNN achieves 98.50% on MNIST `ideal`, and Hybrid DE-ΔY achieves 96.96% (`typical`) / 95.31% (`harsh`), which is comparable to PCNN on photonic hardware. On CIFAR-10, our compact 3-layer CNN achieves 62.35% (Off-chip Adam ideal) and 57.39% (Hybrid), whereas L2ight's 93.91% corresponds to ResNet-18 and a different protocol (augmentation, 200 epochs, subspace pre-training). For a fair comparison on a standard architecture, in Section 5.11 we transfer our DE-ΔY/Hybrid method to the 5-layer MLP **784–500–100–100–10** from GIFT [14].

**Standard architectures encountered in the literature:** (i) MLP/FFN—784–500–100–100–10 and 784–500–250–250–100–50–10 (GIFT), a 100-node VCSEL network, the 3-layer DNN of FICONN, and an MLP 8–16–16–4 (L2ight); (ii) small CNNs—CNN-S `CONV8K3S2–CONV6K3S2–FC10` (MNIST) and CNN-L `{CONV64K3}×3–Pool5–FC10` (Fashion-MNIST) in L2ight, the photonic CNN in PCNN, and our 3-layer CNN for CIFAR-10; (iii) deep networks—VGG-8 and ResNet-18 (L2ight, CIFAR-10/100/TinyImageNet); (iv) diffractive/optical processors—1–2 phase layers of size 128×128 (G-MFO), DPNN-S/M (DAT), and spectral shapers (16/6 nodes). Segmentation U-Net architectures do not appear in the reviewed work on in-situ photonic training; transferring our method to them requires support for skip connections and upsampling/transposed convolutions, and we leave this for future work (see also Section 5.8 on residual connections).

---

## 3. Methodology

### 3.1. Architecture and Physical Chip Model

We consider a 3-layer convolutional network with a $3\times3$ kernel, stride 2, and leaky ReLU activation $\phi_\alpha(z)=\max(z,\alpha z)$, $\alpha=0.4$. The input is a $32\times32\times3$ image (for MNIST, $28\times28$ images are zero-padded to $32\times32$ and replicated across 3 channels); the activation sizes after the layers are $16\times16\times32$, $8\times8\times64$, and $4\times4\times128$; the readout is a linear layer over 10 classes. The weight shapes are $(28,32)$, $(289,64)$, $(577,128)$, and $(2049,10)$ (including the bias component in the im2col representation), giving ~113.7k parameters in total.

For each convolutional layer $\ell\in\{1,2,3\}$, the physical chip implements weight quantisation to $b$ bits on the grid $[-3,3]$ and multiplication by a static multiplicative drift:

$$
Q_b(w) = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{\operatorname{clip}(w,-3,3)+3}{\Delta_b}\right)\Delta_b - 3,\,-3,\,3\right), \qquad \Delta_b=\frac{6}{2^b-1},
\tag{1}
$$

$$
\widetilde{W}_\ell = (1+\delta_\ell)\odot Q_b(W_\ell), \qquad
y_\ell = \phi_\alpha\!\left( X_\ell \widetilde{W}_\ell + \xi_\ell \right), \qquad
X_\ell = \operatorname{im2col}(y_{\ell-1})\oplus \mathbf{1},
\tag{2}
$$

where $\delta_\ell\sim\mathcal{N}(0,\sigma_{\text{drift}}^2)$ is the static variation, $\xi_\ell\sim\mathcal{N}(0,\sigma_{\text{noise}}^2)$ is detector noise, $\odot$ denotes element-wise multiplication, and $\oplus$ denotes concatenation of a column of ones (bias). In the ideal regime ($b=32$, $\sigma_{\text{drift}}=\sigma_{\text{noise}}=0$), quantisation and noise are disabled. It is precisely function (2), with the current $\delta_\ell,\xi_\ell$, that is used in the forward passes of DE-ΔY, so the target search sees the actual non-linearities of quantisation, drift, and detector noise.

### 3.2. Objective Function and Target Logits

The network output is the logits $\hat{z} = y_3^{\top} W_{\text{out}} + b_{\text{out}}$. We use regression to "ideal" logits $\pm 2$:

$$
z_c(y) = \begin{cases} +2, & c=y,\\ -2, & c\neq y, \end{cases}
\qquad
\mathcal{L}(W) = \frac{1}{B}\sum_{i=1}^{B}\left\| \hat{z}_i - z(y_i) \right\|_2^2 .
\tag{3}
$$

For each example $b$ in the batch, the per-example error is defined as $\ell_b(\hat z_b)=\frac{1}{10}\sum_{c=1}^{10}(\hat z_{b,c}-z_c(y_b))^2$.

### 3.3. Linear LM-ΔY and Its Barrier

In the previous LM-ΔY method, the upper block is updated analytically: for the readout layer, the target shift of the features has a closed-form solution

$$
\Delta Y_3^\star = -E\left(W^{\top}W+\mu I_K\right)^{-1}W^{\top}, \qquad E = Y_3 W + b\mathbf{1}^{\top} - Z,
\qquad Y_3^{\text{opt}} = \operatorname{clip}\!\left(Y_3+\Delta Y_3^\star,\,-6,\,6\right),
\tag{4}
$$

and for a convolutional layer $\ell$, the target for the preceding activation is obtained from the linearised problem

$$
\min_{\Delta}\; \left\| \Phi_\alpha(Y_\ell) + J_\ell\,\Delta - Y_{\ell+1}^{\text{opt}} \right\|_F^2 + \mu\left\|\Delta\right\|_F^2,
\qquad
\left(J_\ell^{\top}J_\ell + \mu I\right)\Delta = J_\ell^{\top}\!\left(Y_{\ell+1}^{\text{opt}} - \Phi_\alpha(Y_\ell)\right),
\tag{5}
$$

where $J_\ell=\partial \Phi_\alpha/\partial Y_\ell$ is the layer Jacobian, and the normal equations are solved by matrix-free CG (`cg_maxiter=4`). Here $\Phi_\alpha$ in the LM implementation is the ideal convolution `forward_conv` without quantisation/drift/noise; the linearisation error grows with $\|\Delta\|$, the depth of the cascade, and chip degradation. DE-ΔY replaces (5) for hidden layers with direct population-based search.

### 3.4. In-situ DE-ΔY: Population-Based Direct Search for a Non-Linear Target

Let $i$ be a selected hidden layer with activation $Y_i\in\mathbb{R}^{B\times H_i\times W_i\times C_i}$ and base error $\ell_b^{\text{base}}$, measured by a base forward pass through the chip (2). One DE-ΔY step consists of four stages.

**1. Generation of an antithetic population.** For each example $b$, $K/2$ independent directions $u_{b,k}$ are generated (in the implementation, $K=8$, i.e., 4 pairs). We use a channel-coherent mode: $u_{b,k}\in\mathbb{R}^{C_i}$ is a random Gaussian vector over channels, broadcast across spatial positions and normalised to unit RMS:
$$
u_{b,k} \leftarrow u_{b,k}\big/\sqrt{\tfrac{1}{C_i}\sum_{c}u_{b,k,c}^2}.
\tag{6}
$$
The population is constructed from antithetic pairs:
$$
\mathcal{P}_b=\{\epsilon u_{b,1},\ldots,\epsilon u_{b,K/2},-\epsilon u_{b,1},\ldots,-\epsilon u_{b,K/2}\}, \qquad K=8,
\tag{7}
$$
where $\epsilon$ is the perturbation scale ($\epsilon=1.0$ in the main experiments). Antitheticity ensures a zero pair mean and reduces the variance of the direction estimate; in the pilot comparison, the element-wise mode (`element`) was inferior to the channel-wise mode (Section 6).

**2. Parallel forward pass through the noisy chip.** For each candidate $v_{b,k}\in\mathcal{P}_b$, a forward pass is performed through the remaining upper layers of the real chip with the current $\widetilde{W}_{>i}$, drifts $\delta$, and detector noise:
$$
\hat z_{b,k} = F_{>i}\!\left(Y_i + v_{b,k};\, \widetilde{W}_{>i}, \delta, \xi\right),
\qquad
\ell_{b,k}=\frac{1}{10}\left\|\hat z_{b,k}-z(y_b)\right\|_2^2 .
\tag{8}
$$
Passes over the population are vectorised via `jax.vmap`; the noise keys of the upper layers match those of the base pass (common random numbers), which isolates the effect of the activation shift from independent detector noise. For layer $i=2$, the upper path includes layer 3 and the readout; for $i=1$, it includes layers 2, 3, and the readout. For the top hidden layer $Y_3$, the upper path is the linear readout, for which the exact target (4) is already the least-squares solution; in the main experiments, DE search is applied to $Y_2$ and $Y_1$, where the upper path is non-linear. (The `make_de_insitu_step` implementation also supports layer 3; disabling DE for $Y_3$ is a deliberate design choice, not a limitation.)

**3. Evolutionary selection and target formation.** For each example, the gain is computed as
$$
\Delta L_{b,k} = \ell_b^{\text{base}} - \ell_{b,k}.
\tag{9}
$$
Only candidates with $\Delta L_{b,k}>0$ survive; their weights are proportional to their gain:
$$
w_{b,k} = \frac{\max(\Delta L_{b,k},0)}{\sum_{j=1}^{K}\max(\Delta L_{b,j},0)} .
\tag{10}
$$
If no candidate improves the error, the shift is zero. The resulting non-linear target is
$$
\Delta Y_{i,b} = \eta\sum_{k=1}^{K} w_{b,k}\, v_{b,k}
\;\;+\;\; \mathbb{1}[\Delta L_{b,\text{best}}>0]\,F\left(v_{b,\text{best}}-v_{b,\text{second}}\right),
\qquad
Y_{i,b}^{\text{opt}} = \operatorname{clip}\!\left(Y_{i,b}+\Delta Y_{i,b},\,-6,\,6\right),
\tag{11}
$$
where $\eta$ is the target step ($\eta=1.0$ in the experiments) and the second term is an optional DE difference vector with mutation factor $F$ (disabled by default; it did not yield a consistent gain in the pilot comparison, see Section 6). Importantly, (8)–(11) use no derivatives: $\Delta Y$ is a weighted combination of directions **actually evaluated on the chip**, so it can traverse curved regions of the non-linear error landscape that are inaccessible to the linear model (5).

**4. Analytical M-step for weight updates.** Given the known target $Y_i^{\text{opt}}$, the monotone activation is inverted as $\widetilde Z_i = \phi_\alpha^{-1}(Y_i^{\text{opt}})$, and the weights $W_i$ are updated in one of two ways.

*Variant A (Ridge pseudoinverse).* The standard analytical step is
$$
W_i^\star = \left(X_i^{\top}X_i+\lambda_i I\right)^{-1}X_i^{\top}\widetilde Z_i,
\qquad
W_i \leftarrow \operatorname{clip}\!\left((1-\beta)W_i+\beta W_i^\star,\,-\gamma,\,\gamma\right).
\tag{12}
$$

*Variant B (orthogonal Procrustes / MZI step).* We compute $M=X_i^{\top}\widetilde Z_i$ and its SVD $M=U S V^{\top}$; the nearest semi-orthogonal matrix (a rotation/reflection matrix realisable by an MZI mesh) is
$$
W_i^{\text{orth}} = U V^{\top},
\qquad
W_i \leftarrow \operatorname{clip}\!\left((1-\beta)W_i+\beta W_i^{\text{orth}},\,-\gamma,\,\gamma\right).
\tag{13}
$$
For a rectangular layer $D\times C$ with $D\ge C$, the columns of $W_i^{\text{orth}}$ are orthonormal ($(W_i^{\text{orth}})^{\top}W_i^{\text{orth}}=I_C$), whereas for $D<C$ the rows are orthonormal ($W_i^{\text{orth}}(W_i^{\text{orth}})^{\top}=I_D$); in both cases, the matrix lies on the Stiefel manifold. Smooth exponential smoothing with step $\beta$ acts as a "smooth projection" onto the rotation manifold. In the scale-preserving variant, $UV^{\top}$ can be multiplied by the mean column norm of the Ridge solution; however, the pilot GPU experiment showed that the pure projection `orth_scale="none"` ($W_{\text{orth}}=UV^{\top}$) yields the best final accuracy, so this is the variant used in the main experiments. For the Orthogonal/MZI variant, the orthogonal M-step is applied only to the DE-updated layers ($W_2$, $W_1$); the upper block (readout and $W_3$) retains the exact linear LM target and Ridge update, so as to isolate the effect of the orthogonal M-step and avoid disrupting the output layer.

### 3.5. Stochastic Mixing of Layers and Sub-chains

To avoid greedy overfitting of the upper block alone and to reduce cost, a sub-chain $s\in\{0,1,2\}$ is selected at random for each batch:
* $s=0$ ("top", probability $p_{\text{top}}=0.30$): only the readout (exact target (4)) and $W_3$ (Ridge on $Y_3^{\text{opt}}$) are updated;
* $s=1$ ("mid", $p_{\text{mid}}=0.35$): DE search for the target $Y_2$ and an update of $W_2$ are additionally performed;
* $s=2$ ("full", $p_{\text{full}}=0.35$): DE search for the target $Y_1$ and an update of $W_1$ (together with $Y_2$) are additionally performed.

The idea of Random Sub-chains—randomly selecting the sub-chain to be updated on each batch—was proposed by the human author in the previous version of this study and proved to be one of the key improvements: in the LM-ΔY ablation, sub-chains improved accuracy by +2.63 p.p. (46.22% versus 43.59% for the full chain) and accelerated an epoch by 1.79× (41.62 s versus 74.57 s). Unlike Random Sub-chains in LM-ΔY (where the entire lower chain was updated with probability 0.35 using CG solutions), here three levels are mixed, and the lower layers receive targets from direct population-based search. The base physical forward pass through the chip is always one per batch; additional candidate passes are spent only in the mid/full branches. Training parameters: $\lambda^{\text{base}}=(10,5,2,1)$ for (readout, $W_3$, $W_2$, $W_1$), scale $s_{\text{reg}}\in\{1,3,8,15\}$ across degradation regimes, $\beta_e=\max(0.015,\,0.04\cdot0.9^{\,e-1})$, $\gamma=3.0$, $\alpha=0.4$, and $\mu=1.2$.

### 3.6. Hybrid Fine-tuning

**Short definition.** Hybrid fine-tuning is neither a separate architecture nor an ensemble of two models; it is a **two-stage sequential training pipeline**: (1) pre-training with **Off-chip Adam** in ideal digital arithmetic, followed by (2) in-situ fine-tuning with **In-situ DE-ΔY (Pseudoinverse)** on the target noisy photonic chip.

**Stage 1—pre-training (what exactly constitutes pre-training).** Pre-training is **`Off-chip Adam`**—the same method represented by the separate `Off-chip Adam` row in the article's tables. It is a 3-layer photonic CNN (~113.7k parameters, leaky ReLU with $\alpha=0.4$) trained on CIFAR-10 (50,000 training examples) or MNIST (60,000 training examples, $28\times28\to32\times32\times3$) for 15 epochs with batch size 512, using the MSE objective towards "ideal" logits $\pm 2$ (Equation (3)) and the Adam optimiser ($\beta_1=0.9$, $\beta_2=0.999$, $\text{lr}=10^{-3}$). The ideal digital forward pass `forward_net_ideal` is used without quantisation, drift, or noise; **there are no passes through the physical chip at this stage**. Initialisation, batch order, and Adam steps coincide with the `Off-chip Adam` row, so each seed yields exactly the same pre-trained checkpoint $(W_1,W_2,W_3,W_{\text{out}})$ that is evaluated as Off-chip Adam in the main table. This checkpoint does not depend on the chip regime.

**Stage 2—what is used after pre-training.** After pre-training, **`In-situ DE-ΔY` in the `Pseudoinverse` variant** (not Orthogonal/MZI) is applied to the weights for **3 epochs** on the physical chip under the specified degradation regime. On each batch, one base forward pass through the noisy chip is performed; for the hidden layer $Y_2$ or $Y_1$, a population of $K=8$ antithetic candidates is generated (4 channel-coherent pairs $+v_k,-v_k$, $\epsilon=1.0$, $\eta=1.0$), each candidate is evaluated by a real forward pass through the upper chip layers with the current quantised and drifting weights, and surviving candidates ($\Delta L_k>0$) are then blended in proportion to their gain (Equations (6)–(11); the DE difference tail is disabled). Weights $W_2$ and $W_1$ are updated by the analytical Ridge pseudoinverse M-step (12); the readout and $W_3$ use the exact closed-form linear LM target (4) and a Ridge update. The orthogonal Procrustes/MZI projection (13) is **not used** in Hybrid. The M-step size is reduced to $\beta_e=\max(0.015,\,0.02\cdot0.9^{\,e-1})$ (i.e., 0.0200, 0.0180, 0.0162 for epochs 1–3) to avoid destroying the pre-trained features; the regularisation coefficients are unchanged: $\lambda=(10,5,2,1)\cdot s_{\text{reg}}$, $s_{\text{reg}}\in\{1,3,8,15\}$ for (`ideal`,`light`,`typical`,`harsh`). Hybrid is trained separately for each chip regime: four independent 3-epoch fine-tuning runs are launched from the same pre-trained checkpoint; the primary practical interest lies in the 5–6-bit `typical` and `harsh` regimes.

**A separate paragraph on what exactly Hybrid "mixes".** Hybrid does not mix two models, their weights, or their output logits: the word "hybrid" here denotes the sequential combination of two training phases—digital pre-training with `Off-chip Adam` (ideal arithmetic, 15 epochs) and in-situ fine-tuning with `DE-ΔY (Pseudoinverse)` on the noisy chip (3 epochs). At inference, a single model is used—the result of the second stage; the pre-trained weights serve only as the initial point and a "carrier" of general features, and the pre-trained model does not participate in computing the output prediction. Within the second stage, "mixing" refers to two other things: (a) stochastic mixing of updated sub-chains across batches—with $p_{\text{top}}=0.30$, $p_{\text{mid}}=0.35$, $p_{\text{full}}=0.35$, the readout and $W_3$ are updated on every batch (100%), $W_2$ in the `mid` and `full` branches (on average 70% of batches), and $W_1$ only in the `full` branch (on average 35% of batches); and (b) blending of surviving candidates from the DE population when forming the target $\Delta Y_i=\eta\sum_{k:\Delta L_k>0}w_k v_k$, $w_k=\Delta L_k/\sum_j\Delta L_j$. Hybrid uses only one M-step—the Ridge pseudoinverse; the two M-step variants (Pseudoinverse and Orthogonal/MZI) and the two models (Off-chip Adam and DE-ΔY) are neither mixed nor ensembled.

**Budget and accounting.** Stage 1 requires 0 chip passes (~29–30 s on GPU for 15 epochs). Stage 2 on CIFAR-10 requires 291 base passes and 2,379 candidate passes through the upper chip layers (~12 s), and on MNIST 351 base passes and 2,965 candidate passes (~14 s). In the article's CSV tables, the time and pass counts for the `Hybrid Fine-tuning (DE-ΔY, 3 ep)` row cover only the 3 fine-tuning epochs; the 15 epochs of offline pre-training are not included in these figures and are noted separately. This regime models the practical scenario of "training in the digital domain → in-situ tuning on a 5–6-bit chip" and does not require training from scratch.

### 3.7. Pseudocode and Accounting for Chip Passes

```
Input: batch (X, y), weights (W1,W2,W3,Wout), drifts δ, noise key; hyperparameters K, ε, η, p_top,p_mid,p_full
1. One base forward pass: y1,y2,y3 ← ChipForward(X; W, δ)   [1 base pass]
2. Y3_opt ← LM_readout(y3, Wout)  (closed-form equation (4))
3. Wout ← RidgeUpdate(Y3_opt, z_target, β)
4. W3 ← MStep(y2, Y3_opt, β)  [Ridge in both variants]
5. s ~ Categorical(p_top,p_mid,p_full)
6. If s ≥ 1:
      P2 ← AntitheticPopulation(K, ε)           # (K,B,8,8,64)
      ℓ_k ← vmap_{k}(Loss(F_{>2}(y2 + P2[k]; W3,δ,ξ)))   [K candidate passes]
      Y2_opt ← DESelect(y2, P2, ℓ_base, ℓ_k, η) → clip[-6,6]
      W2 ← MStep(y1, Y2_opt, β·0.8)             # Pseudoinverse or Procrustes/MZI
7. If s == 2:
      P1 ← AntitheticPopulation(K, ε)           # (K,B,16,16,32)
      ℓ_k ← vmap_{k}(Loss(F_{>1}(y1 + P1[k]; W2,W3,δ,ξ))) [K candidate passes through layers 2,3]
      Y1_opt ← DESelect(y1, P1, ℓ_base, ℓ_k, η) → clip[-6,6]
      W1 ← MStep(X, Y1_opt, β·0.6)
8. Return updated (W1,W2,W3,Wout) and the base error
```

Over 15 epochs on CIFAR-10 (97 batches/epoch, 1,455 batches), exactly 1,455 base passes are performed; with $p_{\text{top}}=0.30,p_{\text{mid}}=0.35,p_{\text{full}}=0.35$, the expected number of candidate passes per batch is $K(p_{\text{mid}}+2p_{\text{full}})=8\cdot1.05=8.4$, i.e., about 12,200 candidate passes through the upper layers (the exact value for each run is stored in the CSV). For MNIST (117 batches/epoch, 1,755 batches), there are 1,755 base passes and about 14,700 candidate passes. Unlike LM-ΔY, which has one base pass and no candidate passes, DE-ΔY trades additional direct forward passes through the **upper** chip layers for a non-linear estimate of the target without a Jacobian or CG.

### 3.8. Residual-Shortcut Modification: Testing the Forward-Only Effect

Residual/skip connections are traditionally motivated by the need to propagate gradients backwards; in our setting, no backward pass through physical weights is used, so the question arises whether residual connections are useful **in the forward direction** for forward-only in-situ training. To test this, we introduce a fixed parameter-free connection after the activation in layers 2 and 3:

$$
y_\ell = \phi_\alpha(X_\ell\widetilde W_\ell+\xi_\ell) + S_\ell(y_{\ell-1}),
\qquad
S_\ell(y)=\operatorname{repeat}\!\left(\operatorname{avgpool}_{2\times2}(y),\,2,\,\text{axis}=-1\right),
\tag{14}
$$

where $\operatorname{avgpool}_{2\times2}$ halves the spatial size, and channel repetition matches $32\to64$ (layer 2) and $64\to128$ (layer 3); layer 1 has no shortcut. The ideal forward pass uses the same equation (14) with $\widetilde W_\ell=W_\ell$ and $\xi_\ell=0$. In DE-ΔY, candidates $Y_i+\epsilon v_k$ are passed through the **residual version** of the upper layers (14), so the population-based target search sees the same shortcut connections as the deployed network. The analytical M-step for a residual layer subtracts the known shortcut from the target:

$$
\widehat Z_\ell = \phi_\alpha^{-1}\!\left(Y_\ell^{\text{opt}} - S_\ell(Y_{\ell-1})\right),
\qquad
W_\ell^\star = \left(X_\ell^{\top}X_\ell+\lambda_\ell I\right)^{-1}X_\ell^{\top}\widehat Z_\ell
\tag{15}
$$

(and analogously for the orthogonal projection (13)); for the upper layer $W_3$, the target $Y_3^{\text{opt}}$ is taken from the linear LM formula (4). As a control, we also implement a residual variant of LM-ΔY, in which the Jacobian in CG includes the derivative of the shortcut operator $S_\ell$. Shortcuts have no trainable parameters, so the number of model parameters is unchanged; the only additional cost is element-wise averaging/repetition in the forward pass.

---

## 4. Experimental Setup

### 4.1. Data, Architecture, and Budget

* **CIFAR-10:** 50,000 train / 10,000 test, normalisation to $[-1,1]$, one-hot labels.
* **MNIST:** 60,000 train / 10,000 test, $28\times28$ images zero-padded to $32\times32$ and replicated across 3 channels, normalisation to $[-1,1]$, one-hot labels; the same preprocessing protocol.
* **Model:** 3 convolutional layers + linear readout (Section 3.1), $\alpha=0.4$, ~113.7k parameters.
* **Budget:** 15 epochs, batch size 512 (CIFAR-10: 97 batches/epoch; MNIST: 117), three seeds `[42, 123, 777]`; the full test set (10,000 images) is evaluated in 20 chunks. All methods except Off-chip Adam are trained on the physical chip simulator; Hybrid starts from Off-chip Adam and is fine-tuned for 3 epochs. All runs were performed on an NVIDIA GeForce RTX 2070 (JAX 0.6.2/CUDA); JIT compilation and cuDNN algorithm autotuning are performed on the GPU.
* **Drifts:** for regime $r$, the static drift $\delta_\ell$ is deterministically generated from `jax.random.PRNGKey(100+r)` and held fixed during training (as in the previous version); detector noise is sampled on each batch from `PRNGKey(epoch*1000+i)` for the DE methods and LM, using the same keys.

### 4.2. Chip Degradation Regimes

| Regime | Bit width $b$ | Static drift $\sigma_{\text{drift}}$ | Detector noise $\sigma_{\text{noise}}$ | Scale $s_{\text{reg}}$ |
|---|---:|---:|---:|---:|
| `ideal` | 32 | 0.00 | 0.00 | 1 |
| `light` | 8 | 0.05 | 0.04 | 3 |
| `typical` | 6 | 0.12 | 0.10 | 8 |
| `harsh` | 5 | 0.18 | 0.15 | 15 |

### 4.3. Compared Methods and Hyperparameters

1. **Off-chip Adam**—MSE training in ideal digital arithmetic (Adam, $\beta_1=0.9$, $\beta_2=0.999$, lr $10^{-3}$), with 0 chip passes during training; evaluated under all four regimes.
2. **In-situ Photonic DFA**—forward pass through the chip, random static feedback matrices ($lr_{\text{state}}=0.22$), Ridge weight update; 1 base pass per batch.
3. **In-situ Linear LM-ΔY + Random Sub-chains**—the previous method: Equations (4)–(5), `cg_maxiter=4`, $\mu=1.2$, $p_{\text{full}}=0.35$, $\lambda=(10,5,2,1)\cdot s_{\text{reg}}$, $\beta_e=\max(0.015,0.07\cdot0.9^{e-1})$; 1 base pass per batch.
4. **In-situ DE-ΔY (Pseudoinverse)**—the new method: $K=8$, $\epsilon=1.0$, $\eta=1.0$, channel-wise population, $p_{\text{top}}/p_{\text{mid}}/p_{\text{full}}=0.30/0.35/0.35$, $\beta_e=\max(0.015,0.04\cdot0.9^{e-1})$, M-step (12), $\lambda=(10,5,2,1)\cdot s_{\text{reg}}$.
5. **In-situ DE-ΔY (Orthogonal / MZI)**—the same DE search, but with M-step (13) using $W_{\text{orth}}=UV^{\top}$ (`orth_scale="none"`) for $W_2,W_1$; the upper block is as in item 4.
6. **Hybrid Fine-tuning**—Off-chip Adam (15 epochs, ideal) → 3 epochs of DE-ΔY (Pseudoinverse) with $\beta_e=\max(0.015,0.02\cdot0.9^{e-1})$ for each of the four chip regimes (all regimes are reported in the main tables; the emphasis is on the 5–6-bit `typical`/`harsh` regimes).
7. **Alternative fine-tuning methods initialised from the same Off-chip Adam model** (Section 5.7): three epochs of `QAT / Noise-aware Adam` (lr $3\cdot10^{-4}$, selected by a pilot sweep), `In-situ Linear LM-ΔY`, `In-situ DE-ΔY (Orthogonal/MZI)`, `In-situ Photonic DFA`, and `In-situ Sliding Window`; for all methods except QAT, a common small step $\beta_0=0.02$ (decay 0.9, floor 0.015) is used. This allows us to test honestly whether Hybrid DE-ΔY is the best way to fine-tune.
8. **Residual-shortcut variant** (Sections 3.8 and 5.8): fixed parameter-free forward connections $y_\ell=\phi_\alpha(X_\ell W_\ell)+S_\ell(y_{\ell-1})$, $S_\ell=\operatorname{repeat}(\operatorname{avgpool}_{2\times2}(y_{\ell-1}),2)$, in layers 2 and 3, trained from scratch for 15 epochs with DE-ΔY (Pseudoinverse/Orthogonal) and LM-ΔY, to test whether residual connections are useful in strictly forward-only training, where they do not serve to propagate gradients backwards.
9. **Hinton's Forward-Forward (Spatial + Readout)**—a backpropagation-free baseline: layer-wise offline training on positive/negative pairs with spatial sinusoidal label modulation (10 patterns of size $32\times32$), a goodness threshold of 1.5, $\text{lr}=2\cdot10^{-3}$, and an analytical Ridge readout ($\lambda=25$, $\beta=0.08$); training is performed in ideal arithmetic (0 chip passes), after which the model is evaluated under all four degradation regimes.

### 4.4. Metrics and Data Provenance

We record **test accuracy (%) on the physical chip** and in ideal arithmetic, **epoch time (s)**, total time, the **number of base passes** (one per batch), the **number of candidate passes through the upper chip layers**, training loss, and per-epoch curves. All aggregates are the mean and sample standard deviation (`ddof=1`) over three seeds. All aggregated values and figures are based on full three-seed runs.

## 5. Results & Discussion

### 5.1. Main Results: DE-ΔY versus Linear LM-ΔY and Baselines

Figure 1 shows the robustness curves of six methods to chip degradation on CIFAR-10 and MNIST; numerical values are summarised in Tables 2–3. All numbers were obtained in the full GPU run; the summary tables and plots were built from the aggregated results of three seeds.

![Robustness to chip degradation for all six methods](../results/figures/fig_de1_robustness.png)

**Figure 1.** Test accuracy on the photonic chip (%) for six methods under four degradation regimes: Ideal (32-bit, 0%), Light (8-bit, 5% drift, noise 0.04), Typical (6-bit, 12%, noise 0.10), and Harsh (5-bit, 18%, noise 0.15). Points show the mean over three seeds `[42, 123, 777]`, and whiskers show `mean ± std`; CIFAR-10 (left) and MNIST (right), 15 epochs (Hybrid: 3 fine-tuning epochs after 15 epochs of Off-chip Adam).

**Table 2.** CIFAR-10: test accuracy on the chip (%), full GPU run (15 epochs, seeds 42/123/777, $n=3$, `mean ± std`). Hybrid: 3 epochs of DE-ΔY fine-tuning after 15 epochs of Off-chip Adam.

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), p.p. |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 | −33.57 |
| In-situ Photonic DFA | 45.83 ± 0.66 | 44.59 ± 1.25 | 42.04 ± 0.41 | 42.62 ± 1.37 | −3.20 |
| Forward-Forward (Hinton, Spatial + Readout) | 33.82 ± 1.58 | 33.85 ± 1.98 | 30.18 ± 2.54 | 30.98 ± 3.25 | −2.84 |
| In-situ Linear LM-ΔY | 52.24 ± 0.39 | 48.70 ± 0.89 | 46.33 ± 0.51 | 42.49 ± 1.62 | −9.75 |
| In-situ DE-ΔY (Pseudoinverse) | 51.47 ± 0.42 | 48.73 ± 1.32 | 46.36 ± 0.97 | 45.01 ± 0.20 | −6.46 |
| **In-situ DE-ΔY (Orthogonal / MZI)** | 51.39 ± 0.18 | **49.43 ± 0.27** | **47.06 ± 0.50** | **46.69 ± 0.52** | **−4.71** |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | **63.81 ± 0.22** | **62.11 ± 0.36** | **57.39 ± 0.53** | **52.06 ± 1.43** | −11.75 |

**Table 3.** MNIST: test accuracy on the chip (%), full GPU run (15 epochs, seeds 42/123/777, $n=3$, `mean ± std`). Hybrid: 3 epochs of DE-ΔY fine-tuning after 15 epochs of Off-chip Adam.

| Method | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh−Ideal), p.p. |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 | −31.88 |
| In-situ Photonic DFA | 94.34 ± 0.24 | 91.91 ± 0.76 | 90.79 ± 1.17 | 76.36 ± 15.55 | −17.98 |
| Forward-Forward (Hinton, Spatial + Readout) | 81.34 ± 2.44 | 81.05 ± 2.63 | 79.31 ± 1.08 | 78.06 ± 2.68 | −3.28 |
| In-situ Linear LM-ΔY | 95.86 ± 0.24 | 93.85 ± 0.07 | 91.87 ± 0.50 | 79.56 ± 7.50 | −16.30 |
| In-situ DE-ΔY (Pseudoinverse) | **95.89 ± 0.11** | **94.44 ± 0.18** | 92.03 ± 0.41 | 78.59 ± 21.20 | −17.30 |
| **In-situ DE-ΔY (Orthogonal / MZI)** | 95.50 ± 0.03 | 93.94 ± 0.18 | **92.20 ± 0.48** | **90.10 ± 3.43** | **−5.40** |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 | −2.96 |

(In the Hybrid row, bold indicates the best value in that column; in the other rows, bold marks the best in-situ methods without pre-training. The Forward-Forward results come from the same full GPU run under an identical protocol: 15 epochs, batch size 512, seeds 42/123/777, three independent training runs without chip access; Section 5.9 analyses in detail why its accuracy is low.)

Key observations for CIFAR-10:

- **The Sim-to-Real gap is reproduced in full.** Off-chip Adam, the best method on the ideal chip (62.35 ± 0.36%), loses 33.57 p.p. on `harsh` (28.78 ± 0.30%): 5-bit quantisation, 18% drift, and noise 0.15 destroy the digital weights. In-situ Photonic DFA is more robust in terms of slope (−3.20 p.p.) but is limited by the bias of random projections (42.62 ± 1.37% on `harsh`).
- **In-situ Linear LM-ΔY** achieves 52.24 ± 0.39% on `ideal`, 48.70 ± 0.89% on `light`, 46.33 ± 0.51% on `typical`, and 42.49 ± 1.62% on `harsh` (slope −9.75 p.p., std on `harsh` 1.62 p.p.). Its linear target works well on the ideal/light chip, but on `harsh` the cascaded CG linearisation loses accuracy.
- **In-situ DE-ΔY (Pseudoinverse)** is slightly inferior to LM on `ideal` (51.47 ± 0.42%, −0.77 p.p.), essentially matches it on `light` (48.73%) and `typical` (46.36%), and achieves **45.01 ± 0.20%** on `harsh` (+2.52 p.p. over LM) while sharply reducing variance (std 0.20 versus 1.62 p.p.). Interestingly, on `harsh` the ideal-arithmetic accuracy of this method (40.90%) is lower than its hardware accuracy (45.01%): the target found by forward passes through the noisy chip is adapted to the hardware reality rather than to ideal arithmetic (a similar effect was previously observed for QAT).
- **In-situ DE-ΔY (Orthogonal / MZI)** is the best in-situ method without pre-training on `light`, `typical`, and `harsh`: 49.43 ± 0.27%, 47.06 ± 0.50%, and **46.69 ± 0.52%**, respectively (+0.73 p.p. over LM on `light` and `typical`, and **+4.20 p.p.** on `harsh`), with a slope of only −4.71 p.p. versus −9.75 for LM. On `ideal`, it is slightly below LM and Pseudoinverse (51.39 ± 0.18%), which is consistent with the limitation of the orthogonal projection (all singular values equal to 1) on a "clean" chip; under degradation, the semi-orthogonal layers act as a spectral regulariser and stabilise the cascade.
- **Hybrid Fine-tuning** with 3 epochs of DE-ΔY raises Off-chip Adam from 43.40 ± 2.70% to 57.39 ± 0.53% on `typical` (+13.99 p.p.) and from 28.78 ± 0.30% to 52.06 ± 1.43% on `harsh` (+23.29 p.p.); on `ideal` and `light`, it even improves the original model (63.81% and 62.11% versus 62.35% and 59.93%). For comparison, QAT/Noise-aware Adam in the previous full GPU run with the same seeds achieved 57.95 ± 0.68% (`typical`) and 54.35 ± 0.83% (`harsh`): the hybrid nearly matches QAT on `typical` (−0.56 p.p.) and trails by 2.29 p.p. on `harsh`, without using a backward pass through a digital copy of the weights.

Key observations for MNIST:

- **Off-chip Adam** retains 98.50 ± 0.03% on `ideal` and 98.40 ± 0.10% on `light`, but falls to 94.63 ± 1.38% on `typical` and 66.62 ± 11.79% on `harsh` (−31.88 p.p.). The high variance on `harsh` (std 11.79 p.p.) reflects the sensitivity of digital weights to the particular drift sample.
- **In-situ Linear LM-ΔY** achieves 95.86 ± 0.24%, 93.85 ± 0.07%, 91.87 ± 0.50%, and 79.56 ± 7.50% across the regimes; on `harsh`, variance remains high (std 7.50 p.p.), and one of the seeds drops to 70.90%.
- **DE-ΔY (Pseudoinverse)** slightly exceeds or matches LM on `ideal`/`light`/`typical` (95.89%, 94.44%, 92.03%), but on `harsh` it exhibits **instability**: 78.59 ± 21.20% owing to the collapse of seed 777 (54.13%), compared with 89.85% and 91.78% for the other two seeds. This is an important negative result: the pseudoinverse M-step, with weights unconstrained in spectrum, can accumulate error under large non-linear shifts in the harsh regime.
- **DE-ΔY (Orthogonal / MZI)** eliminates this instability: on `harsh`, it achieves **90.10 ± 3.43%** (+10.54 p.p. over LM, +11.51 p.p. over Pseudoinverse; all three seeds achieve 92.00%, 92.16%, and 86.14%), on `typical` 92.20 ± 0.48% (+0.33 p.p.), on `light` 93.94 ± 0.18% (+0.09 p.p.), and on `ideal` 95.50 ± 0.03% (−0.36 p.p. versus LM). The Harsh−Ideal slope is only −5.40 p.p. versus −16.30 for LM.
- **Hybrid Fine-tuning** on MNIST achieves 96.96 ± 0.22% on `typical` (+2.33 p.p. over Off-chip Adam) and **95.31 ± 0.16%** on `harsh` (+28.69 p.p.); on `ideal`/`light`, it is slightly below the original Off-chip Adam (−0.23/−0.40 p.p.), which is explained by the short fine-tuning on a noisy chip. QAT in the previous run achieved 98.08 ± 0.07% (`typical`) and 97.44 ± 0.28% (`harsh`); the hybrid trails by 1.12 and 2.13 p.p. but uses only forward passes and 3 fine-tuning epochs.
- **Hinton's Forward-Forward** sits at the bottom of the tables by a wide margin: 33.82 ± 1.58% (`ideal`) and 30.18 ± 2.54% (`typical`) on CIFAR-10; 81.34 ± 2.44% and 79.31 ± 1.08% on MNIST. On a degraded chip it hardly adapts (training was offline, with 0 chip passes) and requires 3–5× more time per epoch than the in-situ methods (8.52 s on CIFAR-10 and 9.88 s on MNIST versus 2.7–4.4 s and 3.0–4.9 s). We analyse the reasons separately in Section 5.9, because Forward-Forward is an important backpropagation-free alternative and an honest comparison with it is necessary.

### 5.2. Overcoming the Linearisation Barrier: Paired Comparison of DE-ΔY and LM-ΔY

To separate the effect of non-linear search from between-seed variance, Table 4 reports the paired accuracy differences (DE − LM) across the three seeds.

**Table 4.** Paired accuracy difference DE-ΔY − In-situ Linear LM-ΔY across seeds `[42,123,777]` (p.p.); `mean ± std` over the three paired differences. A positive value indicates a gain for DE-ΔY.

| Dataset | Method | Ideal | Light | Typical | Harsh |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | DE-ΔY (Pseudoinverse) | −0.77 ± 0.19 | +0.04 ± 0.76 | +0.04 ± 0.57 | +2.52 ± 1.52 |
| CIFAR-10 | DE-ΔY (Orthogonal / MZI) | −0.85 ± 0.34 | **+0.73 ± 0.62** | **+0.74 ± 0.75** | **+4.19 ± 2.13** |
| MNIST | DE-ΔY (Pseudoinverse) | +0.03 ± 0.13 | **+0.58 ± 0.13** | +0.15 ± 0.73 | −0.97 ± 13.74 |
| MNIST | DE-ΔY (Orthogonal / MZI) | −0.36 ± 0.26 | +0.09 ± 0.21 | **+0.33 ± 0.39** | **+10.54 ± 4.09** |

Table 4 shows the following:

1. **On an ideal chip, LM linearisation is superior** to both DE variants on CIFAR-10 (−0.77…−0.85 p.p.) and to Orthogonal on MNIST (−0.36 p.p.): when the upper layers are nearly linear and there is no noise, the CG Jacobian yields a more accurate target in one base pass, whereas the random population of $K=8$ directions introduces estimation noise. This honestly identifies the boundary of DE's applicability: its advantage emerges under chip degradation.
2. **On a degraded chip, non-linear direct search wins systematically.** On `harsh`, DE-ΔY (Orthogonal) improves on LM by +4.19 ± 2.13 p.p. (CIFAR-10, all three seeds positive) and by +10.54 ± 4.09 p.p. (MNIST, all three seeds positive); on `typical`, the gain is +0.74 p.p. (CIFAR-10) and +0.33 p.p. (MNIST). The reasons are: (i) candidates are evaluated by real passes through the quantised, drifting pathway rather than through the ideal linearised $\Phi_\alpha$; (ii) target error is measured directly at the network output, so non-linearities of the upper layers and activation clipping are accounted for exactly; and (iii) the random population with antithetic pairs acts as a finite-difference estimator of the descent direction in a high-dimensional activation space without a Jacobian.
3. **The degradation slope** Harsh−Ideal is reduced from −9.75 to −4.71 p.p. on CIFAR-10 and from −16.30 to −5.40 p.p. on MNIST when moving from LM to DE-ΔY (Orthogonal). This is the quantitative expression of "overcoming the linearisation barrier": the linear method loses more than half of its accuracy as noise/quantisation increases, whereas direct evolutionary search retains a substantial part of the quality.
4. **DE-ΔY Pseudoinverse has a failure mode** on MNIST `harsh` (seed 777: 54.13%): without spectral constraints, large non-linear shifts in rare batches can lead to ill-conditioned Ridge targets and collapse. The orthogonal projection (13) acts as an explicit regulariser and completely eliminates this failure (worst seed 86.14%).

### 5.3. Pseudoinverse versus Orthogonal / MZI

The orthogonal M-step (13) not only provides a hardware-friendly weight form (semi-orthogonal matrices are realised by an MZI mesh with diagonal attenuators) but also improves robustness:

- On CIFAR-10, Orthogonal outperforms Pseudoinverse on `light` (+0.70 p.p.), `typical` (+0.70 p.p.), and `harsh` (+1.68 p.p.), while being slightly inferior on `ideal` (−0.08 p.p.); this is also reflected in the final training loss on `typical`: 1.1489 ± 0.0021 versus 1.1796 ± 0.0054 for Pseudoinverse and 1.1762 ± 0.0129 for LM.
- On MNIST, Orthogonal is inferior to Pseudoinverse on `ideal` (−0.39 p.p.) and `light` (−0.50 p.p.), but clearly superior on `typical` (+0.17 p.p.) and especially on `harsh` (+11.51 p.p.); it also has the lowest variance among in-situ methods on `harsh` (std 3.43 versus 21.20 for Pseudoinverse and 7.50 for LM).
- Mechanism: the projection $UV^{\top}$ constrains the singular values of the weights to unity (exact semi-orthogonality is verified by the assertion test `R^T R = g^2 I` / `R R^T = g^2 I`), which prevents exponential amplification of noise components as signals propagate through several layers in cascade. On an ideal chip, this constraint reduces expressiveness, but at 5–6 bits and 12–18% drift, the regularising effect dominates.
- In the pilot GPU comparison (Table 13), the pure projection `orth_scale="none"` ($W_{\text{orth}}=UV^{\top}$) achieved 47.54% on `typical` (CIFAR-10, seed 42), versus 46.43% for `median_sv` and 45.02% for `mean_norm`; applying the orthogonal step also to the upper layer $W_3$ (`orth_top=true`) sharply worsened the result (42.07%), confirming that the output layer should retain the exact linear LM target and Ridge update.

### 5.4. Hybrid Fine-tuning: Rapid Adaptation of a Pre-trained Model

Recall (see Section 3.6 for details) that Hybrid is a two-stage pipeline in which pre-training is `Off-chip Adam` (15 epochs in ideal digital arithmetic, with no chip passes), followed by `In-situ DE-ΔY (Pseudoinverse)` (3 epochs on the noisy chip). At inference, only the model from the second stage is used; the weights and logits of the pre-trained and fine-tuned models are neither averaged nor ensembled. The hybrid scenario shows that DE-ΔY is effective not only for training from scratch but also as an in-situ tuning method:

- **CIFAR-10:** Off-chip Adam 43.40 ± 2.70% (`typical`) → 57.39 ± 0.53% after 3 epochs of DE-ΔY (+13.99 ± 2.84 p.p. paired); 28.78 ± 0.30% (`harsh`) → 52.06 ± 1.43% (+23.29 ± 1.69 p.p.). On `ideal`/`light`, the hybrid also improves the original model (63.81% and 62.11%). By fine-tuning epoch on `typical`: 55.04 ± 1.08% → 56.86 ± 0.49% → 57.39 ± 0.53%; on `harsh`: 48.48 ± 0.83% → 52.89 ± 0.51% → 52.06 ± 1.43% (saturation after epoch 2).
- **MNIST:** Off-chip Adam 94.63 ± 1.38% (`typical`) → 96.96 ± 0.22% (+2.33 ± 1.52 p.p.); 66.62 ± 11.79% (`harsh`) → 95.31 ± 0.16% (+28.69 ± 11.71 p.p.). On `ideal`/`light`, there is a small decrease (−0.23/−0.40 p.p.) because fine-tuning is performed for a noisy chip; this is an expected trade-off.
- **Comparison with QAT/Noise-aware Adam** (previous full GPU run, same seeds and protocol): CIFAR-10 QAT 57.95 ± 0.68% (`typical`) and 54.35 ± 0.83% (`harsh`); hybrid 57.39 ± 0.53% and 52.06 ± 1.43%. MNIST QAT 98.08 ± 0.07% and 97.44 ± 0.28%; hybrid 96.96 ± 0.22% and 95.31 ± 0.16%. Thus, 3-epoch forward-only tuning closes most of the gap between Off-chip Adam and QAT (on CIFAR-10 `harsh`, 23.29 of 25.57 p.p., i.e., ~91% of the gap; on MNIST `harsh`, 28.69 of 30.82 p.p., ~93%), without requiring a backward pass through a digital copy of the chip. On CIFAR-10 `typical`, the hybrid closes 13.99 of 14.55 p.p. (~96% of the gap).
- **Cost:** the hybrid requires 15 epochs of offline Off-chip Adam pre-training (~29–30 s on GPU) plus only 3 epochs of DE-ΔY (291 base and 2,379 candidate passes on CIFAR-10; 351 and 2,965 on MNIST; ~12–14 s of fine-tuning, excluding pre-training). In Tables 5–6, only the fine-tuning epoch metrics are reported for Hybrid.

### 5.5. Computational Cost and Number of Chip Passes

**Table 5.** CIFAR-10: training cost in the typical regime (`typical`: 6-bit, 12% drift, noise 0.10), full GPU run (15 epochs, seeds 42/123/777, $n=3$, `mean ± std`). For Hybrid, time/passes cover only the 3 epochs of DE-ΔY fine-tuning (excluding the 15 epochs of offline Off-chip Adam pre-training).

| Method | Chip Acc, % | Ideal Acc, % | Epoch time, s | Total time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|---:|---:|
| Off-chip Adam | 43.40 ± 2.70 | 62.35 ± 0.36 | 1.90 ± 0.24 | 29 ± 4 | 0 | 0 |
| In-situ Photonic DFA | 42.04 ± 0.41 | 41.51 ± 1.90 | 2.75 ± 0.07 | 41 ± 1 | 1455 | 0 |
| Forward-Forward (Hinton, offline) | 30.18 ± 2.54 | 33.82 ± 1.58 | 8.52 ± 0.02 | 128 ± 0.3 | 0 | 0 |
| In-situ Linear LM-ΔY | 46.33 ± 0.51 | 46.05 ± 1.32 | 4.41 ± 0.13 | 66 ± 2 | 1455 | 0 |
| In-situ DE-ΔY (Pseudoinverse) | 46.36 ± 0.97 | 44.15 ± 1.91 | 3.69 ± 0.12 | 55 ± 2 | 1455 | 12069 |
| In-situ DE-ΔY (Orthogonal / MZI) | 47.06 ± 0.50 | 47.03 ± 0.46 | 3.71 ± 0.11 | 56 ± 2 | 1455 | 12069 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 57.39 ± 0.53 | 59.40 ± 0.44 | 4.11 ± 0.55 | 12 ± 2 | 291 | 2379 |

**Table 6.** MNIST: training cost in the typical regime (`typical`), full GPU run (15 epochs, seeds 42/123/777, $n=3$, `mean ± std`). For Hybrid, only the 3 fine-tuning epochs are included.

| Method | Chip Acc, % | Ideal Acc, % | Epoch time, s | Total time, s | Base passes | Candidate passes |
|---|---:|---:|---:|---:|---:|---:|
| Off-chip Adam | 94.63 ± 1.38 | 98.50 ± 0.03 | 2.01 ± 0.23 | 30 ± 3 | 0 | 0 |
| In-situ Photonic DFA | 90.79 ± 1.17 | 90.44 ± 0.80 | 3.04 ± 0.06 | 46 ± 1 | 1755 | 0 |
| Forward-Forward (Hinton, offline) | 79.31 ± 1.08 | 81.37 ± 2.44 | 9.88 ± 0.02 | 148 ± 0.3 | 0 | 0 |
| In-situ Linear LM-ΔY | 91.87 ± 0.50 | 91.75 ± 0.31 | 4.92 ± 0.18 | 74 ± 3 | 1755 | 0 |
| In-situ DE-ΔY (Pseudoinverse) | 92.03 ± 0.41 | 91.12 ± 1.00 | 4.19 ± 0.12 | 63 ± 2 | 1755 | 14867 |
| In-situ DE-ΔY (Orthogonal / MZI) | 92.20 ± 0.48 | 92.51 ± 0.24 | 4.16 ± 0.09 | 62 ± 1 | 1755 | 14867 |
| Hybrid Fine-tuning (DE-ΔY, 3 ep) | 96.96 ± 0.22 | 97.24 ± 0.07 | 4.56 ± 0.57 | 14 ± 2 | 351 | 2965 |

![Cost on typical chip](../results/figures/fig_de3_cost.png)

**Figure 2.** Training cost on the typical chip (left: CIFAR-10; right: MNIST): mean epoch time, chip accuracy, and number of candidate passes.

- **DE-ΔY is faster than LM-ΔY in epoch time** despite the additional candidate passes: 3.69–3.71 s versus 4.41 s on CIFAR-10 `typical` (~0.84×) and 4.16–4.19 s versus 4.92 s on MNIST (~0.85×). The reason is that LM-ΔY solves the normal equations with CG on the digital host and constructs VJP/JVP graphs, whereas DE-ΔY evaluates the population with forward passes that `jax.vmap` vectorises efficiently on the GPU. On a real chip, candidate passes could be executed in parallel (spatial/spectral multiplexing), but their energy budget (approximately 8.3× the base passes on CIFAR-10 and 8.5× on MNIST) remains the main limitation.
- **DFA** remains the fastest in-situ method (2.75 s on CIFAR-10, 3.04 s on MNIST), but trails DE-ΔY in accuracy by 2.8–6.5 p.p. depending on the regime.
- **Hybrid** requires only 3 epochs of DE-ΔY fine-tuning (~12–14 s) after a one-off offline pre-training; this makes it a practical scenario for rapidly adapting an already trained digital model to a specific chip.

### 5.6. Convergence Across Epochs

Figure 3 shows the learning curves on the typical chip for LM-ΔY and the two DE variants; values at key epochs are summarised in Table 7.

![LM vs DE convergence and gain](../results/figures/fig_de2_lm_vs_de.png)

**Figure 3.** Top: convergence curves on the typical chip (6-bit, 12% drift, noise 0.10) for In-situ Linear LM-ΔY, DE-ΔY (Pseudoinverse), and DE-ΔY (Orthogonal/MZI), showing the mean and `mean ± std` band over three seeds (CIFAR-10 left, MNIST right). Bottom: paired gain of DE-ΔY relative to LM-ΔY across regimes, p.p.

**Table 7.** Chip accuracy by epoch (`typical`, 15 epochs, seeds 42/123/777, $n=3$, `mean ± std`, %). For Hybrid, fine-tuning epochs 1–3 are reported.

| Dataset | Method | Ep. 1 | Ep. 5 | Ep. 10 | Ep. 15 |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | Off-chip Adam | 37.84 ± 1.55 | 45.36 ± 1.02 | 42.41 ± 3.74 | 43.40 ± 2.70 |
| CIFAR-10 | In-situ Photonic DFA | 37.00 ± 0.84 | 41.48 ± 1.21 | 42.15 ± 0.41 | 42.04 ± 0.41 |
| CIFAR-10 | In-situ Linear LM-ΔY | 44.93 ± 0.42 | 46.35 ± 0.32 | 46.36 ± 1.33 | 46.33 ± 0.51 |
| CIFAR-10 | In-situ DE-ΔY (Pseudoinverse) | 43.07 ± 0.49 | 45.53 ± 0.33 | 45.85 ± 0.49 | 46.36 ± 0.97 |
| CIFAR-10 | In-situ DE-ΔY (Orthogonal / MZI) | 43.54 ± 0.47 | 46.40 ± 0.49 | 46.84 ± 0.37 | 47.06 ± 0.50 |
| CIFAR-10 | Hybrid Fine-tuning (DE-ΔY, 3 ep) | 55.04 ± 1.08 | 56.86 ± 0.49 (ep. 2) | 57.39 ± 0.53 (ep. 3) | — |
| MNIST | Off-chip Adam | 89.20 ± 1.75 | 94.43 ± 0.81 | 94.36 ± 1.99 | 94.63 ± 1.38 |
| MNIST | In-situ Photonic DFA | 89.58 ± 0.87 | 90.17 ± 0.23 | 90.89 ± 0.79 | 90.79 ± 1.17 |
| MNIST | In-situ Linear LM-ΔY | 91.95 ± 0.67 | 91.78 ± 0.49 | 92.03 ± 0.62 | 91.87 ± 0.50 |
| MNIST | In-situ DE-ΔY (Pseudoinverse) | 92.01 ± 0.33 | 92.17 ± 0.68 | 92.37 ± 0.29 | 92.03 ± 0.41 |
| MNIST | In-situ DE-ΔY (Orthogonal / MZI) | 91.15 ± 0.56 | 92.31 ± 0.16 | 92.15 ± 0.34 | 92.20 ± 0.48 |
| MNIST | Hybrid Fine-tuning (DE-ΔY, 3 ep) | 97.13 ± 0.42 | 97.17 ± 0.02 (ep. 2) | 96.96 ± 0.22 (ep. 3) | — |

- **CIFAR-10:** LM-ΔY starts faster (44.93% after epoch 1 versus 43.54% for Orthogonal and 43.07% for Pseudoinverse), which is explained by the exact closed-form readout target and the fast Ridge update of the head. However, LM reaches a plateau by epoch 5 (46.35%) and finishes at 46.33%, whereas Orthogonal continues to improve: 46.40% (ep. 5) → 46.84% (ep. 10) → 47.06% (ep. 15). Pseudoinverse catches up with LM only by the end (46.36%).
- **MNIST:** LM also quickly reaches a plateau of ~92%, whereas Orthogonal is slightly inferior at the start (91.15% at ep. 1) and overtakes by epochs 5–15 (92.31%, 92.20%). On `harsh` (not shown in the figure), LM degrades from 86.07% (ep. 1) to 79.56% (ep. 15), while Orthogonal maintains 90.10% at epoch 15; Pseudoinverse exhibits growing variance (std 5.78 p.p. by ep. 10 and 21.20 p.p. by ep. 15).
- **Hybrid** shows rapid improvement over 3 epochs: CIFAR-10 `typical` 55.04 → 56.86 → 57.39%, `harsh` 48.48 → 52.89 → 52.06%; MNIST `typical` 97.13 → 97.17 → 96.96%, `harsh` 96.01 → 95.43 → 95.31%. Saturation or a slight decline after epoch 2 indicates the need for early stopping or a smaller step $\beta$ for longer fine-tuning.

### 5.7. Testing Alternative Fine-tuning Methods from the Same Off-chip Adam

To answer whether Hybrid DE-ΔY is the best way to exploit a pre-trained digital model, we conducted a separate full GPU experiment: starting from the **same** 15-epoch `Off-chip Adam` checkpoint (one per seed), we ran 3 epochs of fine-tuning with each of six methods. The protocol is identical (4 chip regimes, 3 seeds, full dataset); for DE-ΔY/LM/DFA/Sliding, a common small step $\beta_0=0.02$ (decay 0.9, floor 0.015) was used, and for QAT the learning rate was set to $3\cdot10^{-4}$ based on a pilot sweep on seed 42 (CIFAR-10 `typical`/`harsh`: $10^{-3}$ → 58.36/52.98%, $3\cdot10^{-4}$ → 59.49/53.23%, $10^{-4}$ → 59.77/51.13%). The summary is given in Table 8.

**Table 8.** Chip accuracy after 3 epochs of fine-tuning from the same Off-chip Adam model (CIFAR-10/MNIST, seeds 42/123/777, $n=3$, `mean ± std`, %). Time and pass counts for the `typical` regime are given in parentheses/below.

| Fine-tuning method (3 epochs)        | CIFAR-10 Ideal | CIFAR-10 Typical |   CIFAR-10 Harsh |      MNIST Ideal |    MNIST Typical |      MNIST Harsh |
| ---------------------------------- | -------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| Off-chip Adam (no fine-tuning)     |   62.35 ± 0.36 |     43.40 ± 2.70 |     28.78 ± 0.30 |     98.50 ± 0.03 |     94.63 ± 1.38 |    66.62 ± 11.79 |
| **DE-ΔY (Pseudoinverse) — Hybrid** |   63.81 ± 0.22 |     57.39 ± 0.53 |     52.06 ± 1.43 |     98.27 ± 0.05 |     96.96 ± 0.22 |     95.31 ± 0.16 |
| DE-ΔY (Orthogonal / MZI)           |   56.59 ± 0.35 |     50.87 ± 0.91 |     47.73 ± 1.09 |     97.24 ± 0.24 |     95.65 ± 0.14 |     92.73 ± 0.52 |
| QAT / Noise-aware Adam             |   63.90 ± 0.23 | **59.68 ± 0.63** | **52.71 ± 0.48** | **98.61 ± 0.06** | **98.29 ± 0.13** | **97.51 ± 0.04** |
| In-situ Linear LM-ΔY               |   63.81 ± 0.29 |     57.46 ± 0.42 |     51.94 ± 0.28 |     98.26 ± 0.07 |     97.04 ± 0.18 |     95.53 ± 0.55 |
| In-situ Photonic DFA               |   56.22 ± 0.30 |     45.65 ± 1.84 |     44.12 ± 0.42 |     98.10 ± 0.07 |     96.30 ± 0.20 |     93.06 ± 2.59 |
| In-situ Sliding Window             |   63.52 ± 0.31 |     54.83 ± 0.57 |     50.45 ± 0.93 |     98.20 ± 0.05 |     96.67 ± 0.22 |     93.96 ± 2.28 |

Cost in the `typical` regime (CIFAR-10 / MNIST): QAT—2.01 / 2.06 s per epoch, 0 candidate passes; LM-ΔY—4.73 / 5.21 s, 0 candidate passes; DE-ΔY Pseudoinverse—4.07 / 4.57 s, 2,379 / 2,965 candidate passes (291 / 351 base passes); DE-ΔY Orthogonal—4.03 / 4.49 s; DFA—2.97 / 3.19 s; Sliding Window—3.13 / 3.40 s.

**Answer to the question "Have the other fine-tuning methods been tested, and did they perform better?":**

- **Yes, all six were tested.** The best accuracy is achieved by **QAT / Noise-aware Adam fine-tuning**: 59.68 ± 0.63% (`typical`) and 52.71 ± 0.48% (`harsh`) on CIFAR-10; 98.29 ± 0.13% and 97.51 ± 0.04% on MNIST. It outperforms Hybrid DE-ΔY by +2.29 p.p. (`typical`, CIFAR-10), +0.65 p.p. (`harsh`, within one std), +1.33 p.p. (`typical`, MNIST), and +2.20 p.p. (`harsh`, MNIST). However, QAT uses a backward pass and a straight-through estimator through a digital copy of the chip, so it is not a forward-only method.
- **In-situ Linear LM-ΔY fine-tuning is statistically on par with Hybrid DE-ΔY**: CIFAR-10 57.46 ± 0.42% / 51.94 ± 0.28% versus 57.39 ± 0.53% / 52.06 ± 1.43%; MNIST 97.04 ± 0.18% / 95.53 ± 0.55% versus 96.96 ± 0.22% / 95.31 ± 0.16% (paired differences within ±0.22 p.p.). This is an important and honest result: in the short fine-tuning regime for a pre-trained model, linear LM-ΔY with CG matches DE-ΔY in accuracy but runs more slowly (4.73–5.21 s versus 4.07–4.57 s per epoch) and uses `vjp/jvp/cg`. The advantages of DE-ΔY are its strictly forward-only nature, its greater non-linear headroom in training from scratch (Section 5.2), and its lower epoch cost on GPU.
- **DE-ΔY Orthogonal/MZI is inferior to Pseudoinverse in short fine-tuning** (CIFAR-10 50.87/47.73; MNIST 95.65/92.73): the semi-orthogonal projection is useful in 15-epoch training from scratch on a harsh chip, but over 3 epochs it restructures the already pre-trained weights too aggressively (accuracy even on `ideal` drops from 63.81% to 56.59% on CIFAR-10). Recommendation: Orthogonal for training from scratch, Pseudoinverse for rapid tuning.
- **DFA and Sliding Window** are substantially inferior to DE-ΔY/LM-ΔY and QAT in 3-epoch fine-tuning (DFA: 45.65/44.12 on CIFAR-10, 96.30/93.06 on MNIST; Sliding Window: 54.83/50.45, 96.67/93.96); their one-step state-correction heuristics transfer poorly to already formed pre-trained features.
- **Practical conclusion:** if a backward pass/STE and a digital twin are available, QAT fine-tuning yields the best accuracy; if strictly forward-only in-situ tuning is required, Hybrid DE-ΔY (Pseudoinverse) and LM-ΔY achieve nearly identical quality, with DE-ΔY being faster per epoch and requiring no Jacobian; for training from scratch on a degraded chip, DE-ΔY (Orthogonal) remains the best in-situ method (Section 5.2).

### 5.8. Residual Connections in Forward-Only Training

Residual connections are usually introduced to improve gradient flow during backpropagation. In our setting, there is no backward pass through physical weights, so the experiment in Section 3.8 tests whether residual connections provide any benefit **in the forward direction**—and whether they improve DE-ΔY. Table 9 reports the results of 15-epoch training from scratch with fixed shortcut connections (14) in layers 2–3; the DE-ΔY hyperparameters ($K=8$, $\epsilon=1.0$, $\eta=1.0$, $\beta_0=0.04$, top/mid/full 0.30/0.35/0.35) were unchanged relative to the main experiment.

**Table 9.** Residual-shortcut experiment: chip accuracy (%) after 15 epochs of training from scratch, CIFAR-10/MNIST, seeds 42/123/777 ($n=3$, `mean ± std`). The lower rows show the residual − non-residual difference, p.p.

| Dataset | Method | Ideal | Light | Typical | Harsh |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | In-situ DE-ΔY (Pseudoinverse) | 51.47 ± 0.42 | 48.73 ± 1.32 | 46.36 ± 0.97 | 45.01 ± 0.20 |
| CIFAR-10 | Residual + DE-ΔY (Pseudoinverse) | **52.72 ± 0.52** | **49.76 ± 1.52** | 46.32 ± 0.98 | 45.25 ± 1.09 |
| CIFAR-10 | In-situ DE-ΔY (Orthogonal/MZI) | 51.39 ± 0.18 | 49.43 ± 0.27 | 47.06 ± 0.50 | **46.69 ± 0.52** |
| CIFAR-10 | Residual + DE-ΔY (Orthogonal/MZI) | 51.04 ± 0.79 | **50.52 ± 0.49** | **48.13 ± 1.51** | 39.70 ± 1.24 |
| CIFAR-10 | Δ Residual − baseline (Pinv) | +1.25 | +1.03 | −0.04 | +0.24 |
| CIFAR-10 | Δ Residual − baseline (Orth) | −0.35 | +1.09 | +1.07 | −6.98 |
| MNIST | In-situ DE-ΔY (Pseudoinverse) | 95.89 ± 0.11 | 94.44 ± 0.18 | 92.03 ± 0.41 | 78.59 ± 21.20 |
| MNIST | Residual + DE-ΔY (Pseudoinverse) | **95.98 ± 0.15** | 94.34 ± 0.31 | 91.82 ± 0.77 | **90.82 ± 0.87** |
| MNIST | In-situ DE-ΔY (Orthogonal/MZI) | 95.50 ± 0.03 | 93.94 ± 0.18 | 92.20 ± 0.48 | 90.10 ± 3.43 |
| MNIST | Residual + DE-ΔY (Orthogonal/MZI) | 94.82 ± 0.20 | **94.05 ± 0.20** | **93.02 ± 0.24** | 86.91 ± 2.19 |
| MNIST | Δ Residual − baseline (Pinv) | +0.09 | −0.10 | −0.21 | **+12.23** |
| MNIST | Δ Residual − baseline (Orth) | −0.67 | +0.11 | +0.82 | −3.19 |

(In the residual rows, bold indicates the best value in that column among the two residual methods; in the baseline rows, bold indicates the best value among the two baseline methods.)

Observations:

- **Residual connections do affect forward-only training, even though they do not propagate gradients.** For DE-ΔY (Pseudoinverse), residual connections on CIFAR-10 improve `ideal` and `light` by +1.25 and +1.03 p.p. (52.72%/49.76% versus 51.47%/48.73%), while remaining neutral on `typical`/`harsh` (+0.24 p.p. on `harsh`). On MNIST, residual+Pinv yields **+12.23 p.p. on `harsh`** (90.82 ± 0.87% versus 78.59 ± 21.20%) and virtually eliminates the collapse of Pseudoinverse (std falls from 21.20 to 0.87 p.p.), while on `ideal`/`light`/`typical` the changes are within ±0.21 p.p. In other words, a fixed shortcut acts as forward feature reuse and as a stabiliser for the pseudoinverse M-step on a harsh chip, without requiring gradient flow.
- **However, residual connections are not a free universal improvement.** For DE-ΔY (Orthogonal/MZI), residual connections help on `light` and `typical` for both datasets (CIFAR-10: +1.09/+1.07 p.p., 50.52%/48.13%; MNIST: +0.11/+0.82 p.p., 94.05%/93.02%), but **consistently degrade `harsh`**: −6.98 p.p. on CIFAR-10 (39.70% versus 46.69%) and −3.19 p.p. on MNIST (86.91% versus 90.10%); they also slightly reduce `ideal` (−0.35/−0.67 p.p.). A likely explanation is that, on a harsh chip, the fixed shortcut carries quantised/noisy activations directly into the upper layers, while the semi-orthogonal constraint of the MZI layer leaves no degrees of freedom to compensate for this noise; the pseudoinverse M-step with an unconstrained spectrum compensates for such perturbations better (as seen on MNIST `harsh`).
- **Residual + LM-ΔY (CG) proved unstable in the pilot test.** In a 3-epoch pilot on CIFAR-10 (seed 42), the residual variant of LM-ΔY achieved only 21.5–24.9% on `typical` (for $\beta_0=0.02$–0.07) and 16.6–19.5% on `harsh`, whereas non-residual LM-ΔY achieves ~46.1% after 3 epochs. The likely reason is the ill-conditioning of the CG normal equations when the shortcut operator $S_\ell$ is added to the Jacobian, together with the sensitivity of cascaded linearisation to residual connections; a full conclusion would require separate tuning of the number of CG iterations and the damping $\mu$ (these pilot numbers are not included in the main tables).
- **Cost.** Residual shortcuts add no trainable parameters; the epoch time of residual DE-ΔY is 3.74–3.89 s (CIFAR-10) and 4.21–4.38 s (MNIST), versus 3.69–3.71 and 4.16–4.19 s without residual connections (an increase of ~1–5%); the numbers of base and candidate passes are unchanged (12069/1455 and 14867/1755).
- **Conclusion for the article.** In forward-only in-situ training, residual connections are not needed to "propagate gradients" (there are none), but they can be useful as a forward architectural device: (i) residual + Pseudoinverse is recommended as a stabiliser for `harsh` MNIST/Pseudoinverse and for a small gain on `ideal`/`light` CIFAR-10; (ii) residual + Orthogonal is **not recommended** for harsh regimes (5-bit/18%) without additional tuning, despite the gain on `light`/`typical`; (iii) combining residual connections with the linear CG target propagation of LM-ΔY requires caution and further investigation.

### 5.9. Why Hinton's Forward-Forward Is Inferior in Our Setting

Hinton's Forward-Forward (FF) [6] replaces backpropagation with a local "goodness" objective: each layer is trained separately so that, for positive examples (with the correct label), the neural energy exceeds a threshold, whereas for negative examples (with an incorrect label) it falls below the threshold. Our implementation uses the **Spatial + Readout** variant: the label is encoded as a sinusoidal spatial pattern of size $32\times32$, added to the image as an additional channel; positive and negative pairs are passed through a 3-layer CNN, the layers are trained locally with a goodness threshold of 1.5 and $\text{lr}=2\cdot10^{-3}$, and a linear Ridge readout ($\lambda=25$, $\beta=0.08$) is then trained on the normalised features $y_2,y_3$. The results (same 15 epochs, batch size 512, seeds 42/123/777, full GPU run; Tables 2, 3, 5, 6) are: CIFAR-10 `ideal` 33.82 ± 1.58%, `typical` 30.18 ± 2.54%, `harsh` 30.98 ± 3.25%; MNIST `ideal` 81.34 ± 2.44%, `typical` 79.31 ± 1.08%, `harsh` 78.06 ± 2.68%. On CIFAR-10, FF accuracy after epoch 1 (41.22 ± 0.95%) then declines by epoch 5 (40.86 ± 1.08%), epoch 10 (32.75 ± 2.09%), and epoch 15 (30.18 ± 2.54%), even though the goodness loss falls from 1.43 to 1.24; on MNIST, accuracy also declines from 93.72% (ep. 1) to 79.31% (ep. 15). The epoch time is 8.52 s (CIFAR-10) and 9.88 s (MNIST), with 0 chip passes during training.

**The precise problems with FF in this setting are as follows:**

1. **The local goodness objective does not align with the classification objective.** A layer maximises the activation norm on "positive" examples and minimises it on "negative" examples, but it receives no signal about the boundaries between the 10 classes. In a compact 3-layer CNN, a $4\times4\times128$ feature map remains after the third layer; averaging goodness over space and channels discards information about spatial structure, and a linear readout on normalised features cannot recover it sufficiently. On CIFAR-10, this yields only 33.82% even on an ideal chip—substantially below not only the in-situ methods but also plain Off-chip Adam (62.35%).
2. **Spatial label modulation is an artificial and fragile mechanism.** Rather than directly training a classifier, FF requires specially designed label patterns to be mixed into the input and each layer to be trained on positive/negative pairs. This (a) increases the number of forward/backward passes (in our implementation, three layers × positive/negative + a neutral pass for the readout), (b) makes features depend on the choice of patterns and the goodness threshold, and (c) transfers poorly to the chip: under 5–6-bit quantisation, drift, and noise, the fine differences in goodness between classes are blurred.
3. **Layer-wise greedy training and goodness overfitting.** Layers are trained independently, without end-to-end feedback from the classification error; by epochs 10–15, the local goodness loss continues to decrease while test accuracy falls (CIFAR-10: 41.22% → 30.18%). This is a classic symptom of misalignment between a local objective and the global task: features become "convenient" for the goodness function but less separable for the readout.
4. **FF in our implementation is not in-situ.** FF training is performed offline in ideal arithmetic (0 chip passes); an already trained network is transferred to the chip, so FF cannot adapt to quantisation/drift/noise (on MNIST, `ideal` 81.34% → `harsh` 78.06%; on CIFAR-10, 33.82% → 30.18%) and does not exploit the main advantage of the in-situ approach.
5. **Cost.** FF epoch time is 8.52 s on CIFAR-10 and 9.88 s on MNIST—1.9–3.2× longer than DE-ΔY and LM-ΔY—owing to multiple passes (positive/negative/neutral) and per-channel goodness statistics; in total, 15 epochs take 127.9 s and 148.2 s, respectively.

Thus, FF remains an important conceptual reference point (learning without backpropagation), but under our architecture, 15-epoch budget, and severe hardware degradation, it is not a competitive alternative: its limitation is not only hardware degradation but also the local goodness formulation itself, which does not optimise classification error. In-situ LM-ΔY, DE-ΔY, and Off-chip Adam outperform FF by 10–30 p.p. on CIFAR-10 and by 11–20 p.p. on MNIST, depending on the regime.

### 5.10. EMA Transfer and EMA Fine-tuning from a Pre-trained Digital Network

We separately tested the hypothesis that **EMA smoothing of the weights** of a pre-trained network (exponential moving average $\theta_{\text{ema}}\leftarrow d\,\theta_{\text{ema}}+(1-d)\theta$ over Adam steps) helps when transferring to a photonic chip and during subsequent DE-ΔY fine-tuning. The experiment was performed on CIFAR-10 and MNIST (3 seeds, 4 chip regimes): (i) `offchip_ema`—only the EMA weights of Off-chip Adam are evaluated without fine-tuning; (ii) `ft_de_ema_init`—3 epochs of DE-ΔY (Pseudoinverse) start from the EMA weights; (iii) `ft_de_ema_ft`—fine-tuning starts from the raw weights, but an EMA of the fine-tuned weights is maintained at each step and evaluated at the end; (iv) `ft_de_ema_both`—both techniques combined. A pilot sweep on CIFAR-10 (seed 42) selected $d_{\text{pre}}=0.99$ (per step) and $d_{\text{ft}}=0.95$ (per step); for comparison, $d_{\text{ft}}\in\{0.8,0.9,0.99,0.995\}$ gave lower quality on `harsh`.

**Table 10.** EMA experiment on CIFAR-10: chip accuracy (%), 3 seeds, `mean ± std`; `Off-chip Adam (raw)` denotes the baseline weights from Table 2.

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (raw weights) | 62.35 ± 0.36 | 59.93 ± 0.57 | 43.40 ± 2.70 | 28.78 ± 0.30 |
| Off-chip Adam → EMA weights (no fine-tune) | 63.42 ± 0.19 | **61.48 ± 0.48** | 44.12 ± 4.46 | 29.49 ± 1.54 |
| Off-chip Adam → DE-ΔY (raw init, raw FT) | 63.81 ± 0.22 | 62.11 ± 0.36 | 57.39 ± 0.53 | 52.06 ± 1.43 |
| Off-chip EMA init → DE-ΔY (raw FT) | 63.59 ± 0.21 | 61.80 ± 0.28 | 57.28 ± 0.31 | 51.99 ± 1.71 |
| Off-chip raw init → DE-ΔY + EMA FT | **63.82 ± 0.29** | 62.09 ± 0.48 | **57.41 ± 0.32** | 52.04 ± 2.11 |
| Off-chip EMA init → DE-ΔY + EMA FT | 63.60 ± 0.18 | 61.73 ± 0.38 | 56.97 ± 0.20 | 51.66 ± 2.28 |

**Table 11.** EMA experiment on MNIST: chip accuracy (%), 3 seeds, `mean ± std`; `Off-chip Adam (raw)` denotes the baseline weights from Table 3.

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (raw weights) | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 |
| Off-chip Adam → EMA weights (no fine-tune) | **98.51 ± 0.04** | 98.36 ± 0.11 | 94.70 ± 1.23 | 67.25 ± 12.30 |
| Off-chip Adam → DE-ΔY (raw init, raw FT) | 98.27 ± 0.05 | 98.00 ± 0.07 | 96.96 ± 0.22 | 95.31 ± 0.16 |
| Off-chip EMA init → DE-ΔY (raw FT) | 98.23 ± 0.04 | 97.96 ± 0.10 | 96.96 ± 0.06 | **95.38 ± 0.38** |
| Off-chip raw init → DE-ΔY + EMA FT | 98.26 ± 0.06 | 97.97 ± 0.09 | **97.05 ± 0.14** | 95.33 ± 0.41 |
| Off-chip EMA init → DE-ΔY + EMA FT | 98.22 ± 0.06 | 97.95 ± 0.15 | 96.90 ± 0.12 | 95.26 ± 0.33 |

Observations:

- **EMA smoothing alone slightly improves transfer but does not close the Sim-to-Real gap.** On CIFAR-10, EMA weights of Off-chip Adam increase chip accuracy from 43.40% to 44.12% (`typical`, +0.72 p.p.), from 28.78% to 29.49% (`harsh`, +0.71 p.p.), from 59.93% to 61.48% (`light`, +1.55 p.p.), and from 62.35% to 63.42% (`ideal`, +1.07 p.p.), but remain far from Hybrid DE-ΔY (57.39%/52.06%). On MNIST, the effect is even smaller: 94.63% → 94.70% (`typical`), 66.62% → 67.25% (`harsh`); on `ideal`/`light`, there is virtually no change. The reason is that EMA smooths the noise of the SGD trajectory during digital training but does not eliminate quantisation, static drift, or detector noise, which are the dominant factors on a 5–6-bit chip.
- **Initialising DE-ΔY with EMA weights does not provide a gain.** `ft_de_ema_init` is practically identical to Hybrid DE-ΔY: CIFAR-10 `typical` 57.28% versus 57.39%, `harsh` 51.99% versus 52.06%; MNIST `typical` 96.96% versus 96.96%, `harsh` 95.38% versus 95.31%. The differences are within standard deviations; EMA initialisation only slightly reduces variance in some regimes (MNIST `typical` std 0.06 versus 0.22).
- **EMA smoothing of weights during 3-epoch DE-ΔY fine-tuning also does not improve the result significantly.** `ft_de_ema_ft`: CIFAR-10 `typical` 57.41% (+0.02 p.p. over Hybrid), `harsh` 52.04% (−0.02); MNIST `typical` 97.05% (+0.09), `harsh` 95.33% (+0.02). In the `ft_de_ema_both` variant (EMA initialisation + EMA fine-tuning), quality is even slightly lower on CIFAR-10 (`typical` 56.97%, `harsh` 51.66%). EMA smoothing can serve as a mild stabiliser (reducing std on CIFAR-10 `typical` from 0.53 to 0.20–0.32 p.p.), but it neither replaces in-situ adaptation nor provides a substantial accuracy gain.
- **Practical conclusion:** for the "digital network → photonic chip" transfer, EMA smoothing of weights is not a solution by itself; the main contribution comes from in-situ DE-ΔY fine-tuning (3 epochs). EMA can be considered only as an optional technique for reducing variance or slightly improving the `ideal`/`light` regimes without fine-tuning, not as an alternative to DE-ΔY.


### 5.11. Validation on a Standard Architecture: 5-layer MLP 784–500–100–100–10

To test the transferability of DE-ΔY beyond our 3-layer CNN, we used the standard 5-layer fully connected architecture **784–500–100–100–10** from GIFT [14] (input 28×28=784, three hidden layers 500/100/100, and a linear readout with 10 outputs; leaky ReLU with $\alpha=0.4$ instead of tanh for compatibility with analytical activation inversion; quantisation, static drift, and detector noise on hidden layers W1–W3, with readout W4 as an ideal linear layer). Protocol: MNIST, batch size 512, 3 seeds `[42,123,777]`, 4 chip regimes; Off-chip Adam—15 epochs in ideal arithmetic; DE-ΔY (Pseudoinverse/Orthogonal-MZI)—15 epochs from scratch; Hybrid—3 epochs of DE-ΔY (Pseudoinverse) from Off-chip Adam.

For the dense MLP, the sub-chain schedule required adjustment: in preliminary tests, the full chain with DE-ΔY updates of $W_1$ (785×500) was unstable on `typical`/`harsh` (accuracy dropped to ~10–13%), because in a high-dimensional dense layer the population of $K=8$ directions yields a target too noisy for the Ridge update of $W_1$. The stable configuration is $p_{\text{top}}=0.5$, $p_{\text{mid}}=0.5$, $p_{\text{full}}=0$, $\epsilon=0.2$: DE target search is performed only for $h_2$ (dimension 100), $W_1$ remains fixed (random initialisation in training from scratch; pre-trained $W_1$ in Hybrid), and $W_3$ and the readout use the exact linear LM target and Ridge update. The results are shown in Table 12.

**Table 12.** Standard 5-layer MLP 784–500–100–100–10 (GIFT architecture [14]) on MNIST: chip accuracy (%), 3 seeds, `mean ± std`. Tuned schedule: $p_{\text{top}}=0.5$, $p_{\text{mid}}=0.5$, $p_{\text{full}}=0$, $\epsilon=0.2$. Source: `results/mlp_benchmark/mlp_tables.md`.

| Method | Ideal | Light | Typical | Harsh |
|---|---:|---:|---:|---:|
| Off-chip Adam (5-layer MLP) | **97.70 ± 0.02** | **97.62 ± 0.04** | **95.49 ± 0.86** | **70.97 ± 5.60** |
| In-situ DE-ΔY (Pseudoinverse) | 87.65 ± 0.22 | 86.29 ± 0.42 | 79.62 ± 6.05 | 10.99 ± 0.62 |
| In-situ DE-ΔY (Orthogonal/MZI) | 85.63 ± 0.15 | 85.86 ± 0.30 | 83.70 ± 1.40 | 13.81 ± 5.77 |
| Hybrid DE-ΔY (3 ep from Off-chip Adam) | 97.45 ± 0.11 | 97.22 ± 0.10 | 96.35 ± 0.31 | 13.08 ± 1.49 |

Observations:

- **On ideal and typical chips, the standard MLP performs comparably to the CNN and to the literature.** Off-chip Adam on the MLP achieves 97.70 ± 0.02% (`ideal`), close to the ~97.5% software FFNN reference from the VCSEL study [15] and above the 94.49% of the photonic PCNN on MNIST [20]; Hybrid DE-ΔY reaches 97.45% (`ideal`), 97.22% (`light`), and **96.35 ± 0.31%** (`typical`), which is close to our Hybrid on the 3-layer CNN (96.96% on MNIST `typical`) and to the PCNN digital twin (97.45%). DE-ΔY Orthogonal from scratch achieves 83.70 ± 1.40% (`typical`), outperforming Pseudoinverse (79.62 ± 6.05%) but trailing the CNN variant (92.20%)—the weaker inductive bias of the dense network and the absence of $W_1$ updates in the stable schedule take their toll.
- **On `harsh`, the dense MLP degrades catastrophically.** Off-chip Adam falls from 97.70% to 70.97 ± 5.60%; DE-ΔY and Hybrid fall to 10.99–13.81% on the chip, although Hybrid retains 92.14 ± 0.42% in ideal arithmetic. The reason is that MLP weights have a small scale (Xavier initialisation $\sim\sqrt{2/784}\approx0.05$), whereas the step of 5-bit quantisation on the grid $[-3,3]$ is $6/31\approx0.194$; most small weights are rounded to zero, and in a dense layer with 784 inputs this destroys the function. In the CNN, weights have a larger scale ($\sim0.27$) and a sparse convolutional structure, so 5–6-bit quantisation transfers better. Dense MLPs require per-layer weight/activation scaling, QAT, or quantisation-aware training; without these, transferring DE-ΔY to a standard MLP is limited to regimes of 6–8 bits and above.
- **Cost.** On `typical`, an Off-chip Adam epoch on the MLP takes 0.30 s, DE-ΔY (Pseudoinverse/Orthogonal) 0.52–0.62 s, and Hybrid 0.57 s (351 base + 1,408 candidate passes, since $p_{\text{full}}=0$); the number of base passes for DE-ΔY from scratch is 1,755. The higher speed of the MLP compared with the CNN is explained by the absence of convolutions and the smaller number of parameters in candidate passes.
- **Conclusion.** The standard 5-layer MLP from the literature confirms the transferability of Hybrid DE-ΔY to `ideal`/`light`/`typical` (96.35% on MNIST `typical`), but reveals an important limitation: in its current form, strictly forward-only DE-ΔY is not a "drop-in" method for dense networks on a 5-bit chip without weight scaling and QAT-like calibration. This limitation is acknowledged in Section 8.2; extending the method to more complex architectures (CNN-S/CNN-L from L2ight, VGG-8/ResNet-18, U-Net for segmentation) requires scaling of the M-step and accounting for weight quantisation.

---

## 6. Hyperparameter Sensitivity & Ablation

All pilot sweeps were run on GPU (NVIDIA RTX 2070, JAX 0.6.2/CUDA) on CIFAR-10, regime `typical`, seed 42. Because these are single-seed preliminary runs, they were used only to select hyperparameters; all main results in Sections 5–8 were obtained with three seeds. A summary of key configurations is given in Table 13.

**Table 13.** Pilot sensitivity of DE-ΔY to hyperparameters (CIFAR-10, `typical`, seed 42): chip accuracy after the specified number of epochs.

| Sweep                            | Configuration                              | Epochs |                                                                                Chip Acc, % | Conclusion                                            |
| -------------------------------- | ------------------------------------------ | ---: | -----------------------------------------------------------------------------------------: | ----------------------------------------------------- |
| Pseudoinverse, population scale  | ε=0.3 / 0.6 / 1.0 / 1.5                    |    3 |                                                          45.21 / 45.54 / **46.25** / 46.18 | ε≈1.0 is optimal even over a short horizon            |
| Pseudoinverse, population mode   | channel / element                          |    3 |                                                                          **45.54** / 45.05 | channel-coherent population is better                 |
| Pseudoinverse, DE tail           | off / on (F=0.5)                           |    3 |                                                                          45.54 / **46.32** | over 3 epochs, the tail helps slightly                |
| Pseudoinverse, DE tail           | ε=1.0, tail off / on                       |   15 |                                                                          **45.40** / 44.74 | over full training, the tail harms (higher target variance) |
| Pseudoinverse, step β            | β₀=0.03 / 0.04 / 0.05 / 0.07               |   15 |                                                          46.37 / **47.29** / 47.15 / 45.40 | a small step β₀≈0.04 is critical for stability        |
| Pseudoinverse, mixing            | p_top=0.30 / 0.50                          |   15 |                                                                          **47.29** / 46.20 | overly rare lower-layer updates are worse             |
| Pseudoinverse, η and μ           | η=1.0 / 0.5; μ=1.2 / 2.0                   |    3 |                                                       **46.25** / 45.30; **45.54** / 45.23 | η=1, μ=1.2 is a reasonable choice                     |
| Orthogonal, projection scale     | none ($UV^{\top}$) / median_sv / mean_norm |   15 |                                                                  **47.54** / 46.43 / 45.02 | pure semi-orthogonal projection is better             |
| Orthogonal, orthogonal top       | orth_top=false / true (mean_norm)          |   15 |                                                                              45.02 / 42.07 | the upper layer should remain Ridge/LM                |
| Hybrid, step β₀                  | 0.02 / 0.03 / 0.04 / 0.05                  | 3 ft | **57.46** / 57.41 / 56.86 / 56.75 (`typical`); **53.30** / 51.03 / 49.98 / 50.02 (`harsh`) | β₀=0.02 is best, especially on `harsh`                |
|                                  |                                            |      |                                                                                            |                                                       |

Main findings from the ablation study:

1. **Perturbation scale ε.** At ε=0.3, candidates are too small to reliably exceed noise/quantisation (45.21% versus 46.25% at ε=1.0 over 3 epochs); at ε=1.5, quality over a short horizon changes little, but over 15 epochs ε=1.0 is more stable (45.40% versus 45.26% with the old β₀=0.07). The choice ε=1.0 is a compromise between signal and non-linearity.
2. **Channel-wise versus element-wise population.** Channel-coherent directions (shared across all spatial positions) yield 45.54% versus 45.05% for element-wise directions over 3 epochs and require 1.4× less memory; this is consistent with convolutional channels being the natural functional units of activation.
3. **DE difference vector.** The optional tail $F(v_{\text{best}}-v_{\text{second}})$ slightly improves early convergence (46.32% versus 45.54% over 3 epochs), but over 15 epochs it worsens the result (44.74% versus 45.40% at ε=1.0; 44.01% at ε=0.6) because target variance increases; it is disabled in the main experiments. This confirms that weighted blending of all surviving candidates (11) is sufficient on its own and is more stable than a "greedy" DE tail.
4. **Analytical M-step size β.** An overly large β₀=0.07 causes overshooting and a drop to 45.40% over 15 epochs, whereas β₀=0.04 yields 47.29% (+1.89 p.p.). This explains why LM-ΔY with β₀=0.07 could not realise the potential of non-linear targets: even an exact target requires a smooth M-step on a noisy chip.
5. **Orthogonal M-step.** The pure projection $UV^{\top}$ (without scaling) yields 47.54% and outperforms variants that preserve column norms or use the median singular value (46.43% and 45.02%). Applying the orthogonal step to $W_3$ (`orth_top=true`) degrades quality catastrophically (42.07%), because the upper layer must match the linear readout target exactly; orthogonalisation should be applied only to the DE-updated hidden layers $W_2, W_1$.
6. **Hybrid step.** For 3-epoch fine-tuning, β₀=0.02 gives the best result in both degraded regimes (57.46% `typical`, 53.30% `harsh`), whereas β₀=0.05 is worse on `harsh` (50.02%) because it destroys pre-trained features. This is consistent with the role of Hybrid as "fine-tuning" rather than retraining.

---

## 7. Discussion: When Direct Evolutionary Search Overcomes the Linearisation Barrier

### 7.1. Why Direct Evolutionary Search Overcomes the Linearisation Barrier

The results of Sections 5–6 can be interpreted through three independent mechanisms.

**1. Elimination of upper-layer linearisation error.** LM-ΔY solves problem (5) by linearising $\Phi_\alpha$ at the current point. Under chip degradation, the mapping of the upper layers becomes piecewise linear with quantised weights and multiplicative drift; the second-order linearisation error grows as $\|\Delta\|^2$ and accumulates during the cascaded descent from $Y_3$ to $Y_1$. DE-ΔY constructs no linear model at all: it measures the **actual** error at the network output for each candidate shift (8). Therefore, the target $Y_i^{\text{opt}}$ (11) follows the real non-linear landscape of the chip rather than its tangent plane. This is why the gain of DE-ΔY over LM-ΔY is largest on `harsh` (+4.19 p.p. on CIFAR-10, +10.54 p.p. on MNIST) and smallest or negative on `ideal` (−0.36…−0.85 p.p.), where the upper path is nearly linear and linearisation is accurate.

**2. Accounting for hardware reality in the target itself.** All candidate passes (8) are executed through `forward_photonic_custom` with the current $\widetilde W=(1+\delta)\odot Q_b(W)$, i.e., with quantisation, static drift, and detector noise. Moreover, common random noise keys for the base and candidate passes (common random numbers) allow the effect of the activation shift to be isolated from detector noise. As a result, the target adapts to the specific chip instance: on CIFAR-10 `harsh`, DE-ΔY (Pseudoinverse) shows 45.01% on the chip versus 40.90% in ideal arithmetic; a similar "hardware" gap was observed for QAT. LM-ΔY, by contrast, uses the ideal convolution in (5), so its target is less consistent with the noisy pathway.

**3. Antithetic population as a finite-difference directional estimator.** For a quadratic error and small $\epsilon$, the pair $+v,-v$ gives
$$
\Delta L(v)-\Delta L(-v) \approx -2\,\epsilon\,\langle g_i, v\rangle,
$$
i.e., the antithetic pair implements a central finite-difference estimate of the directional derivative of the loss along $v$ without automatic differentiation; this is the classical mirrored sampling technique from evolution strategies [22,23]. Unlike gradient estimation, selecting only positive-gain candidates and weighting them by $\Delta L$ (9)–(11) produces a step that, at large $\epsilon$, can traverse curved regions of the error landscape. The channel-wise structure of the population (6) further reduces the search dimension and acts as a structural regulariser. At the same time, on an ideal chip, the estimation noise from $K=8$ directions does not pay off (LM is more accurate), which delineates the scope of the method.

### 7.2. Why the Orthogonal M-step (MZI) Stabilises DE-ΔY

The orthogonal projection (13) plays a dual role. First, it matches the physics of programmable MZI meshes: the matrix $UV^{\top}$ is realised as a unitary/orthogonal transformation without singular-value amplification, which is hardware-natural and does not require DACs with a wide dynamic range. Second, constraining the weight spectrum acts as **spectral normalisation**: each layer preserves the activation norm (up to approximation error from the smooth step $\beta$), so noise and quantisation components are not amplified exponentially as they pass through multiple layers. On `ideal`, this constraint slightly reduces expressiveness (Orthogonal trails Pseudoinverse by 0.08 p.p. on CIFAR-10 and 0.39 p.p. on MNIST), but on degraded chips the regularising effect dominates: on MNIST `harsh`, Orthogonal achieves 90.10 ± 3.43% versus 78.59 ± 21.20% for Pseudoinverse and 79.56 ± 7.50% for LM; on CIFAR-10 `harsh`, it achieves 46.69 ± 0.52% versus 45.01 ± 0.20% and 42.49 ± 1.62%. The orthogonal M-step also reduces the final training loss on `typical` (1.1489 on CIFAR-10 and 0.4517 on MNIST versus 1.1796/0.5079 for Pseudoinverse), indicating better alignment between targets and weights.

Importantly, orthogonalisation is applied only to the DE-updated layers $W_2, W_1$, while the upper block (readout and $W_3$) retains the exact linear target (4) and Ridge update: attempting to orthogonalise $W_3$ (`orth_top=true`) reduces accuracy to 42.07% in the pilot sweep. This division of responsibilities—"non-linear search in hidden layers + exact linear head"—is the practical recipe of the method.

### 7.3. Hybrid Regime and Practical Value

The Hybrid scenario shows that DE-ΔY can be used as a method for **in-situ tuning** of an already trained digital model: 3 epochs of direct population-based search compensate for most of the Sim-to-Real gap (up to ~91–96% of the gap between Off-chip Adam and QAT on CIFAR-10 `typical`/`harsh` and up to ~93% on MNIST `harsh`), requiring only 291–351 base passes and 2,379–2,965 candidate passes (CIFAR-10/MNIST), i.e., an order of magnitude fewer than training from scratch. On `ideal`/`light` CIFAR-10, the hybrid even improves on the original Off-chip Adam (63.81% versus 62.35% on `ideal`), which indicates that DE-ΔY is a full-fledged fine-tuning method rather than merely an "anti-noise" add-on. On MNIST `ideal`/`light`, there is a small trade-off (−0.23/−0.40 p.p.), associated with the fine-tuning deliberately adapting the weights to the noisy chip; the choice of the number of fine-tuning epochs and of β₀ remains a scenario hyperparameter.

### 7.4. Limitations and Open Questions

In addition to the limitations listed in Section 8.2, several conceptual questions should be noted. (i) **Candidate-pass budget:** on GPU, DE-ΔY is faster than LM-ΔY thanks to parallelism, but on a real photonic chip every candidate pass requires time/energy; a practical compromise is to reduce $K$ in early epochs, share candidate directions across a group of examples, or execute the population simultaneously at different wavelengths/spatial modes. (ii) **Estimation variance:** with $K=8$ and independent detector noise, the $\Delta L$ estimate is noisy; common noise keys and antithetic pairs reduce variance but do not eliminate it completely. (iii) **Convergence theory:** DE-ΔY is not a gradient method in the strict sense; convergence to a stationary point of the non-linear least-squares problem is not guaranteed, although the method is empirically stable across all three seeds when the orthogonal M-step is used. (iv) **Comparison with QAT:** QAT still achieves higher absolute accuracy on degraded chips (by 0.56–2.29 p.p. on CIFAR-10 and 1.12–2.13 p.p. on MNIST for `typical`/`harsh`), but it requires a backward pass through a digital copy of the weights and STE; DE-ΔY is an alternative within the paradigm of strictly forward-only in-situ training, and its main advantage is not absolute state-of-the-art accuracy but the combination of non-linear adaptation, GPU speed, and robustness to degradation without automatic differentiation.

### 7.5. Practical Recommendations

For engineering applications, we can recommend the following:

1. **Rapid adaptation of a pre-trained model to a 5–6-bit chip.** If a backward pass/STE and a digital twin are available, QAT/Noise-aware Adam fine-tuning is the best choice (3 epochs, lr≈3e-4): 59.68/52.71% on CIFAR-10 and 98.29/97.51% on MNIST (`typical`/`harsh`). If strictly forward-only in-situ tuning is required, use Hybrid DE-ΔY (Pseudoinverse, 3 epochs, β₀=0.02): 57.39/52.06% and 96.96/95.31%, which is statistically on par with LM-ΔY fine-tuning but faster per epoch and requires no Jacobian/CG. Orthogonal/MZI is not recommended for short tuning (it restructures pre-trained weights), nor are DFA/Sliding Window.
2. **Training from scratch on a degraded chip.** DE-ΔY (Orthogonal/MZI) with $K=8$, ε=1.0, β₀=0.04, and sub-chain probabilities 0.30/0.35/0.35 is the best in-situ method on `light`/`typical`/`harsh` (CIFAR-10 49.43/47.06/46.69%; MNIST 93.94/92.20/90.10%). On an ideal/low-noise chip, LM-ΔY or DE-ΔY (Pseudoinverse) is slightly more accurate.
3. **Residual connections.** In a forward-only setting, they are not needed for gradient propagation, but residual + Pseudoinverse is useful as a stabiliser: +1.25/+1.03 p.p. on CIFAR-10 `ideal`/`light` and +12.23 p.p. on MNIST `harsh` (eliminating Pseudoinverse collapse). Residual + Orthogonal/MZI is acceptable on `light`/`typical` but not on `harsh` (−6.98 p.p. on CIFAR-10, −3.19 p.p. on MNIST); residual + LM-ΔY (CG) is unstable in the pilot.
4. **Choice of M-step.** For training from scratch on a harsh chip, Orthogonal/MZI is the best choice (spectral regularisation); for short fine-tuning of pre-trained weights, use Pseudoinverse. When using Pseudoinverse on a harsh chip without residual connections, variance across epochs/seeds must be monitored.

## 8. Conclusion & Limitations

### 8.1. Conclusions

This work proposed and investigated a strictly forward-only in-situ method, **DE-ΔY**, which replaces linear backpropagation of target activations with population-based search for a non-linear target using forward passes through a noisy photonic chip, together with two analytical M-steps (Ridge pseudoinverse and orthogonal Procrustes/MZI projection). Based on the results of the full GPU benchmark on CIFAR-10 and MNIST (6 methods, 4 degradation regimes, 3 seeds, 15 epochs), we formulate the main conclusions.

1. **Non-linear direct target search overcomes the linearisation barrier of LM-ΔY on a degraded chip.** On CIFAR-10, DE-ΔY (Orthogonal/MZI) improves on In-situ Linear LM-ΔY by +0.73 p.p. (`typical`), +0.73 p.p. (`light`), and **+4.20 p.p.** (`harsh`: 46.69 ± 0.52% versus 42.49 ± 1.62%); DE-ΔY (Pseudoinverse) improves `harsh` by +2.52 p.p. (45.01 ± 0.20%). On MNIST, Orthogonal improves on LM by +0.33 p.p. (`typical`) and **+10.54 p.p.** (`harsh`: 90.10 ± 3.43% versus 79.56 ± 7.50%). The Harsh−Ideal slope is reduced from −9.75 to −4.71 p.p. (CIFAR-10) and from −16.30 to −5.40 p.p. (MNIST).
2. **On an ideal chip, LM linearisation remains more accurate.** DE-ΔY Orthogonal trails LM by 0.85 p.p. on CIFAR-10 `ideal` and by 0.36 p.p. on MNIST `ideal`; Pseudoinverse trails by 0.77 p.p. on CIFAR-10 and slightly outperforms LM on MNIST (+0.03 p.p.). This delineates the scope of applicability: DE-ΔY wins where the upper layers are genuinely non-linear and noisy (5–6 bits, 12–18% drift, noise 0.10–0.15).
3. **The orthogonal Procrustes/MZI M-step is not only a hardware-friendly but also a regularising alternative to the pseudoinverse.** The pure projection $W_{\text{orth}}=UV^{\top}$ gives the best result among the orthogonal variants (47.54% versus 46.43% and 45.02% in the pilot sweep), and on MNIST `harsh` it eliminates the collapse of Pseudoinverse (90.10 ± 3.43% versus 78.59 ± 21.20%). On an ideal/light chip, the orthogonal constraint slightly reduces accuracy, but on a degraded chip its stabilising effect dominates.
4. **DE-ΔY is more efficient than LM-ΔY in GPU time but requires more candidate passes.** The epoch time of DE-ΔY (Orthogonal) is 3.71 s versus 4.41 s for LM on CIFAR-10 `typical` (0.84×) and 4.16 s versus 4.92 s on MNIST (0.85×), because the population is evaluated in parallel via `vmap` without host-side CG. At the same time, DE-ΔY performs 12,069 candidate passes through the upper layers (versus 1,455 base passes) on CIFAR-10 and 14,867 (versus 1,755) on MNIST; on a real chip, the energy budget of these passes is the main limitation of the method.
5. **Hybrid 3-epoch DE-ΔY fine-tuning nearly closes the Sim-to-Real gap.** The accuracy of Off-chip Adam increases from 43.40% to 57.39% (`typical`) and from 28.78% to 52.06% (`harsh`) on CIFAR-10, and from 94.63% to 96.96% and from 66.62% to 95.31% on MNIST; this is close to QAT/Noise-aware Adam (57.95%/54.35% and 98.08%/97.44%) while using only forward passes and 3 fine-tuning epochs.
6. **Stochastic sub-chain mixing and tuning of the step β are essential.** The top/mid/full probabilities 0.30/0.35/0.35 and β₀=0.04 ensure stable training; an overly large step β₀=0.07 reduces the accuracy of DE-ΔY over 15 epochs to 45.40% (versus 47.29% at β₀=0.04), and the DE difference vector degrades the result over a long horizon (44.74% versus 45.40%).
7. **The strictly forward-only implementation is verified by tests.** The DE solver does not use `jax.vjp`, `jax.jvp`, `jax.grad`, or `cg`; assertion tests verify antitheticity of the population, semi-orthogonality of the Procrustes matrix, the DE selection rules, and the absence of automatic differentiation.
8. **Comparison of alternative fine-tuning methods from the same Off-chip Adam model:** QAT/Noise-aware Adam leads in accuracy (CIFAR-10 `typical`/`harsh` 59.68/52.71%, MNIST 98.29/97.51%) but requires a backward pass/STE. Hybrid DE-ΔY (Pseudoinverse) and In-situ Linear LM-ΔY are statistically on par (CIFAR-10 57.39/52.06% versus 57.46/51.94%; MNIST 96.96/95.31% versus 97.04/95.53%), with DE-ΔY being faster per epoch (4.07–4.57 s versus 4.73–5.21 s) and requiring no Jacobian/CG. DE-ΔY Orthogonal/MZI, DFA, and Sliding Window are inferior in 3-epoch fine-tuning (Orthogonal is useful for 15-epoch training from scratch on a harsh chip, but not for short tuning of pre-trained weights).
9. **Residual connections are useful in forward-only training, but not universally.** Fixed shortcuts (14) require no gradient, yet their effect depends on the M-step and the regime: residual + Pseudoinverse improves CIFAR-10 `ideal`/`light` (+1.25/+1.03 p.p.) and eliminates Pseudoinverse collapse on MNIST `harsh` (+12.23 p.p., std 21.20 → 0.87 p.p.); residual + Orthogonal/MZI improves `light`/`typical` (+1.09/+1.07 p.p. on CIFAR-10; +0.11/+0.82 p.p. on MNIST) but degrades `harsh` (−6.98 p.p. on CIFAR-10; −3.19 p.p. on MNIST). Residual + LM-ΔY (CG) is unstable in the pilot. Practical recommendation: residual+Pseudoinverse for stabilisation on a harsh chip; residual+Orthogonal only for moderate regimes and after further validation.
10. **Hinton's Forward-Forward** is not competitive in our implementation: 33.82 ± 1.58% (`ideal`) and 30.18 ± 2.54% (`typical`) on CIFAR-10, and 81.34 ± 2.44% and 79.31 ± 1.08% on MNIST, with 0 chip passes and 8.52–9.88 s/epoch; the reason is that the local goodness objective does not optimise classification, spatial label modulation is fragile, and layer-wise training overfits (Section 5.9).

11. **EMA weight smoothing does not replace in-situ adaptation.** EMA weights of Off-chip Adam slightly improve transfer on CIFAR-10 (44.12% versus 43.40% `typical`, 29.49% versus 28.78% `harsh`), but are far from Hybrid DE-ΔY (57.39%/52.06%); EMA initialisation and EMA fine-tuning of DE-ΔY do not statistically improve the baseline Hybrid (differences ≤0.1–0.2 p.p.), while the init+EMA variant is slightly worse on CIFAR-10 (56.97%/51.66%; Section 5.10, Tables 10–11).
12. **The standard 5-layer MLP 784–500–100–100–10 from GIFT** confirms the transferability of Hybrid DE-ΔY to `ideal`/`light`/`typical` (97.45%/97.22%/96.35% on MNIST; Off-chip Adam 97.70%/97.62%/95.49%), but on a 5-bit `harsh` chip the dense MLP requires weight scaling/QAT (Hybrid 13.08% on the chip versus 92.14% in ideal arithmetic; DE-ΔY Orthogonal 83.70% `typical`, 13.81% `harsh`; Section 5.11, Table 12). This demonstrates the applicability boundary of the current analytical M-step: it works well on a convolutional architecture with large weights, but it is not a "drop-in" solution for dense networks with small Xavier weights without quantisation calibration.

### 8.2. Limitations

* **Additional chip passes.** DE-ΔY requires $K$ candidate passes through the upper layers for each DE-updated layer; with $K=8$ and $p_{\text{mid}}=p_{\text{full}}=0.35$, this is approximately 8.4× more upper-layer passes than one base pass in LM-ΔY. The epoch time of DE-ΔY is higher than that of LM-ΔY (see Tables 2–3), although parallelisation via `vmap` on a GPU/photonic chip allows the population to be evaluated simultaneously. On a real photonic chip, candidate passes can be multiplexed in wavelength/time, but their energy budget remains the main limitation.
* **Accuracy of the M-step.** The quality of DE-ΔY is limited not only by target search but also by the analytical weight approximation (12)/(13) and the invertibility of leaky ReLU. For saturating activations (tanh/sigmoid) or non-invertible ReLU ($\alpha=0$), the activation inversion requires modification.
* **Orthogonal M-step.** The projection $UV^{\top}$ limits the expressiveness of the layer (all singular values equal 1), so in some regimes Orthogonal/MZI is inferior to Pseudoinverse in absolute accuracy; scalable variants (`mean_norm`, `median_sv`) did not outperform the pure projection in final accuracy in the pilot experiment, but require further investigation over longer schedules.
* **Noise and common random numbers.** Common detector keys are used to reduce the variance of candidate estimates; with independent noise for each candidate, a larger $K$ or averaging over multiple passes may be required.
* **Scale of networks and datasets.** The main experiments were performed on CIFAR-10, MNIST, and a 3-layer CNN (~113.7k parameters); the standard 5-layer MLP 784–500–100–100–10 on MNIST was additionally tested (Section 5.11). Deeper networks (VGG-8/ResNet-18, U-Net for segmentation), Fashion-MNIST/SVHN, large networks with batch normalisation, and real photonic hardware are left for future work.
* **Quantisation of dense MLPs.** On a 5–6-bit chip, small Xavier weights of a dense MLP (scale ~0.05 with a quantisation step of 0.095–0.194) are rounded to zero; transferring DE-ΔY to dense and deep networks requires per-layer weight/activation scaling or QAT calibration. In the MLP `harsh` (5-bit) experiments, DE-ΔY/Hybrid collapse despite being stable on `ideal`/`light`/`typical`.
* **EMA experiment.** Only EMA of the Off-chip Adam weights and of the DE-ΔY fine-tuned weights was tested (decay 0.99/0.95); EMA of logits/teacher networks, Polyak averaging with bias correction, and other schedules were not investigated. The effect of EMA on CIFAR-10/MNIST is within 0.1–1.5 p.p. and does not replace in-situ fine-tuning.
* **Statistical power.** Three seeds provide limited power for small differences (<0.5–1 p.p.); conclusions about the superiority of DE over LM should be interpreted in light of the standard deviations reported in the tables.
* **Single type of M-step optimiser for the readout.** The readout and the upper layer $W_3$ in the DE methods use the exact linear solution (4) and a Ridge update; DE-ΔY is not applied to $Y_3$, because the upper path for that layer is linear. This is a deliberate design choice, not an implementation limitation.
* **Fine-tuning alternatives.** Six methods were tested in 3-epoch fine-tuning from Off-chip Adam; QAT fine-tuning outperforms Hybrid DE-ΔY in accuracy, while LM-ΔY is statistically on par with it. A common step β₀=0.02 was used for LM/DFA/Sliding, and lr=3e-4 for QAT (selected on one seed); finer tuning of each method may slightly change absolute values, but not the main conclusion regarding the advantage of QAT and the parity of DE/LM.
* **Residual experiment.** One fixed parameter-free shortcut scheme (2×2 avgpool + channel repetition) was used in layers 2–3; other types of residual connections (learnable 1×1 projections, residual blocks with two convolutions, pre-activation residual connections) were not investigated. Residual + LM-ΔY (CG) proved unstable in the 3-epoch pilot test; no full tuning of CG/μ or 15-epoch run was performed for it, so the conclusion about its unsuitability should be regarded as preliminary.

---

## 9. Acknowledgements and Research History (Human + AI)

### 9.1. The Problem in Simple Terms: Why Adam "Breaks Down" on Noisy 5–6-bit Chips and Where Classical Backpropagation Gets Stuck

A conventional neural network is trained in ideal digital arithmetic: weights are stored with 32-bit precision, multiplications are exact, and the error gradient is propagated backwards through the same network (backpropagation). On a photonic or analogue chip, matters are different. First, weights must be set to a limited number of levels (5–6 bits, i.e., 32–64 levels instead of billions), and small differences between rounded and ideal weights accumulate across layers. Second, owing to fabrication variability and thermal drift, each physical element has its own multiplicative offset: weights that are ideally tuned in a digital model correspond to a different matrix on a specific chip. Third, photodetectors add noise. As a result, a network that performs excellently in the digital domain (Off-chip Adam, 62.35% on CIFAR-10 ideal) loses more than 33 p.p. on a harsh 5-bit chip and achieves only 28.78%: this is the Sim-to-Real gap.

Classical backpropagation encounters three fundamental obstacles in this situation. (1) It requires an exact derivative with respect to the very weights that are quantised, drifting, and noisy on the chip; the digital twin ceases to match the physical device, and the gradient points in the wrong direction. (2) Obtaining the gradient requires either a bidirectional/adjoint pass through the physical devices, or storage of forward and backward copies of the weights and high-precision analogue memory—both expensive and often infeasible on a photonic chip. (3) Even if the gradient is computed, the first optimisation step assumes that the weights can be smoothly changed by a small amount; on a 5-bit chip, a step smaller than the quantisation step simply vanishes, whereas a large step destroys the solution already found.

This raises a natural question: can a network be trained **without backpropagation through physical weights**, using only forward passes through the real noisy chip? The previous LM-ΔY method took the first step: instead of gradients with respect to weights, it sought desired activation shifts $\Delta Y$ and fitted the weights analytically (pseudoinverse). However, for hidden layers it still linearised the upper layers and solved the problem via the Jacobian and conjugate gradients (`vjp/jvp/cg`)—that is, it retained a digital linear model of the chip internally. This work takes the next step: it replaces that linear backpropagation with **direct evolutionary search for a non-linear target** using real passes through the chip.

### 9.2. How the Ideas Emerged: The Author's Contribution and the Work of the AI

The research began with the idea of **training the network by pseudoinverse**: rather than fitting weights by gradient descent, solve the least-squares problem $X W \approx Z_{\text{target}}$ analytically for each layer, where the target $Z_{\text{target}}$ is obtained by inverting the activation from the desired activation $Y^{\text{opt}}$. The author's original intuition concerned the **minimum activation shift $\Delta Y$**: if the output error is known, then the desired change in the features of the last hidden layer can be found in closed form (Equation (4)), after which the target is propagated down through the layers and the weights are updated by pseudoinverse. At this stage, part of the initial code was written using the Gemini language model based on the author's ideas—not immediately, but as the result of exploration and comparison of different implementation variants; this code formed the basis of the basic LM-ΔY pipeline and enabled a rapid transition from idea to reproducible experiments.

Very soon, however, it became clear that **the linear approach hits a ceiling**. LM-ΔY performs reasonably well on the ideal and light chip (52.24% and 48.70% on CIFAR-10), but on `harsh` it degrades to 42.49%, and on MNIST `harsh` to 79.56% with a very large spread. The reason is that the linear target $\Phi_\alpha(Y_\ell)+J_\ell\Delta$ ceases to be adequate when the upper layers are non-linear, quantised, and noisy. That is when the idea emerged to **replace linear backpropagation with evolutionary direct search for a non-linear $\Delta Y$**: instead of asking the Jacobian where to move, generate a population of antithetic candidates $+v_k,-v_k$ and **measure the actual reduction in the global error at the network output by a forward pass through the noisy chip**. Surviving candidates are blended in proportion to their gain, forming a non-linear target $Y_i^{\text{opt}}$. An additional idea was to use **orthogonal rotation matrices (MZI)**: instead of an arbitrary pseudoinverse, update the weights by the nearest semi-orthogonal matrix $W_{\text{orth}}=UV^{\top}$ from the SVD of $X^{\top}Z_{\text{target}}$, which corresponds to Mach–Zehnder interferometer meshes and simultaneously acts as a spectral regulariser. This gave rise to the two M-step variants—Pseudoinverse and Orthogonal/MZI—and to stochastic sub-chain mixing to avoid overfitting only the upper block.

The contributions to this evolution of ideas were distributed as follows. The **human author** posed the original problem of training via $\Delta Y$ and the pseudoinverse, formulated the requirement to abandon reverse derivatives and linearisation in hidden layers, proposed random sub-sampling of chains (Random Sub-chains), which in the LM-ΔY ablation yielded +2.63 p.p. and a 1.79× epoch speed-up, and also advanced the ideas of differential evolution in activation space, orthogonal MZI updates, hybrid fine-tuning, comparison of alternative fine-tuning methods, and residual connections; the author also defined the experimental protocol and was responsible for scientific interpretation. The **AI assistant** (OpenCode, DeepSeek V4.1 Flash; part of the initial code of the basic pipeline was previously written using the Gemini language model based on the author's ideas) implemented the modular JAX code (DE-ΔY, Pseudoinverse/Procrustes, the residual variant), tests, the benchmark, and aggregation/visualisation scripts, ran the GPU experiments and preliminary hyperparameter sweeps, and prepared the tables, figures, and drafts of the text. It is precisely this end-to-end investigation—from the idea of pseudoinverse and $\Delta Y$ training, through code obtained by exploring different variants with Gemini based on the author's ideas and the first LM-ΔY experiments (including Random Sub-chains), to DE-ΔY, orthogonal MZI updates, the residual test, and comparison with Forward-Forward and QAT—that is reflected in the present version of the article; previous versions of the papers are preserved in the repository archive.

### 9.3. An Honest Balance of Results: Where the Method Won and Where It Lost

**Where the method won.** On a harsh chip (5-bit/18% drift/noise 0.15), In-situ DE-ΔY (Orthogonal/MZI) achieves **46.69 ± 0.52% on CIFAR-10 versus 42.49 ± 1.62% for Linear LM-ΔY (+4.20 p.p.)** and **90.10 ± 3.43% on MNIST versus 79.56 ± 7.50% (+10.54 p.p.)**. On `typical`, the gain is also positive (+0.73 p.p. on CIFAR-10, +0.33 p.p. on MNIST), and the Harsh−Ideal degradation slope is reduced from −9.75 to −4.71 p.p. (CIFAR-10) and from −16.30 to −5.40 p.p. (MNIST). DE-ΔY (Orthogonal/MZI) outperforms **In-situ Photonic DFA** in all degraded regimes (DFA: 42.62% on CIFAR-10 `harsh`, 76.36% on MNIST `harsh`), while DE-ΔY (Pseudoinverse) on CIFAR-10 `harsh` achieves 45.01 ± 0.20% with record-low variance. Finally, 3-epoch hybrid DE-ΔY fine-tuning raises Off-chip Adam from 43.40% to 57.39% (`typical`) and from 28.78% to 52.06% (`harsh`) on CIFAR-10, and from 94.63% to 96.96% and from 66.62% to 95.31% on MNIST.

**Where the method honestly lost.** On an ideal chip, LM-ΔY linearisation remains slightly more accurate (52.24% versus 51.39–51.47% on CIFAR-10; 95.86% versus 95.50% on MNIST): when the upper layers are nearly linear, a random population of $K=8$ directions introduces estimation noise. In 3-epoch fine-tuning from Off-chip Adam, **QAT / Noise-aware Adam proved superior**: 59.68/52.71% on CIFAR-10 and 98.29/97.51% on MNIST (`typical`/`harsh`) versus 57.39/52.06% and 96.96/95.31% for Hybrid DE-ΔY; QAT uses a backward pass and STE through a digital copy of the chip. LM-ΔY fine-tuning is statistically on par with DE-ΔY (57.46/51.94% and 97.04/95.53%) but uses `vjp/jvp/cg` and is slower per epoch. Finally, residual connections did not prove to be a universal improvement: residual+Orthogonal degrades `harsh` (−6.98 p.p. on CIFAR-10, −3.19 p.p. on MNIST), and residual+LM-ΔY (CG) is unstable in the pilot. DE-ΔY also requires approximately 8.3–8.5× more candidate passes through the upper chip layers, although on GPU it runs faster than LM-ΔY owing to `vmap` (about 0.84–0.85× the epoch time). Thus, DE-ΔY is not a replacement for QAT in terms of absolute accuracy, but a strictly forward-only in-situ alternative that overcomes the linearisation barrier of LM-ΔY precisely where that barrier manifests itself—on a degraded chip.

---

## 10. AI Assistance Disclosure

This study was conducted in a hybrid "human + AI assistant" mode and is intended as an illustrative example of completing a full research cycle in collaboration with AI.

**Contribution of the human author (problem formulation and scientific responsibility):** formulation of the original idea of training by pseudoinverse and of minimum activation shift $\Delta Y$; the idea of random sub-sampling of chains (Random Sub-chains); formulation of the transition to strictly forward-only evolutionary search for a non-linear target; selection of the experimental protocol (CIFAR-10 and MNIST, four chip-degradation regimes, three seeds, 15 epochs); requirements to avoid `vjp/jvp/cg` in DE-ΔY; the two M-step variants (Pseudoinverse and Orthogonal/MZI); hybrid fine-tuning; comparison of alternative fine-tuning methods; and the residual test; scientific interpretation of the results and responsibility for the final text.

**Contribution of the AI assistant (engineering, orchestration, drafting):** part of the initial code of the basic LM-ΔY pipeline was written using the Gemini language model based on the author's ideas as a result of exploring different implementation variants; the implementation of DE-ΔY, the residual variant, assertion tests, aggregation and visualisation scripts, execution and monitoring of full GPU runs, preliminary single-seed hyperparameter sweeps, preparation of tables, figures, and manuscript drafts, as well as the literature review and the EMA/MLP experiments on a standard architecture, were performed with the help of OpenCode (DeepSeek V4.1 Flash).

**Verification of reliability.** All numerical results in the tables and text were obtained programmatically from CSV files of the full GPU runs and were not generated by the AI "from memory"; whenever discrepancies arose, the text was corrected to match the data. The AI assistant did not replace scientific expertise: possible inaccuracies in wording or bibliography introduced by the AI cannot be excluded and were reviewed by the human. Responsibility for the final scientific work rests with the human author. AI assistant: OpenCode, model DeepSeek V4.1 Flash.

---

## 11. Data and Code Availability

The code, aggregated tables, figures, and PDF version of the article are available in the public repository: https://github.com/saysaysx/in-situ-de-photonic-learning. Previous versions of the study and articles (LM-ΔY on CIFAR-10 and MNIST, the analysis of Random Sub-chains and lookahead) are preserved in the repository's `paper/archive/` directory. Solver tests pass without a GPU (5/5 for DE-ΔY and 3/3 for the residual variant); full experiments were performed on an NVIDIA GeForce RTX 2070 (JAX 0.6.2/CUDA).


---

## Appendix B. Sources of Tables and Figures

| Table / figure | Data source |
|---|---|
| Table 1 (literature review) | arXiv:2604.02429, arXiv:2110.14807, arXiv:2506.22122, arXiv:2307.11957, arXiv:2512.20580, arXiv:2208.01623, arXiv:2503.16943, arXiv:2212.06141, arXiv:2603.24790 |
| Tables 2–3 (CIFAR-10/MNIST, accuracy) | `results/de_benchmark/unified_summary.csv` |
| Table 4 (paired differences DE − LM) | `results/de_benchmark/unified_raw.csv`, `unified_summary.csv` |
| Tables 5–6 (cost, typical) | `results/de_benchmark/unified_summary.csv` |
| Table 7 (learning curves) | `results/de_benchmark/unified_curves.csv` |
| Table 8 (alternative fine-tuning methods) | `results/finetune_benchmark/ft_tables.md` |
| Table 9 (residual-shortcut experiment) | `results/residual_benchmark/residual_tables.md` |
| Tables 10–11 (EMA experiment) | `results/ema_benchmark/ema_tables.md` |
| Table 12 (standard 5-layer MLP) | `results/mlp_benchmark/mlp_tables.md` |
| Table 13 (hyperparameter tuning) | `results/de_benchmark/hyperparam_tuning.md` |
| Figure 1 (robustness to chip degradation) | `results/figures/fig_de1_robustness.png` |
| Figure 2 (training cost) | `results/figures/fig_de3_cost.png` |
| Figure 3 (LM and DE-ΔY convergence) | `results/figures/fig_de2_lm_vs_de.png` |


---

## References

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
