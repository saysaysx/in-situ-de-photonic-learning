# In-Situ обучение фотонных нейронных сетей без обратного распространения на MNIST: каскадная LM-ΔY оптимизация, случайные подцепи и устойчивость к деградации чипа

**Отдельная статья по MNIST (полный 15-эпохный прогон, 3 сида).**  
Язык текста: русский; подписи к рисункам — английский (arXiv/IEEE style). Все численные результаты получены на NVIDIA GeForce RTX 2070 в полном режиме: `run_benchmark.py` и `run_ablation.py` из папки `mnist/`, 15 эпох, полный MNIST (60 000 train / 10 000 test), сиды `[42, 123, 777]`; в таблицах указаны `mean ± std` по трём сидам. Исходные файлы основного CIFAR-10 эксперимента и его результаты не изменялись.

---

## Title & Abstract

**Title (EN):** *In-Situ Learning of Photonic Neural Networks without Backpropagation on MNIST: Cascaded LM-ΔY Optimization, Random Sub-chains, and Robustness to Chip Degradation*

**Аннотация.** In-situ обучение фотонных и аналоговых нейросетей позволяет учитывать реальные квантование, дрейф и шум чипа без обратного распространения через физические веса. В данной работе тот же протокол, что и для CIFAR-10, применён к MNIST: 60 000 train / 10 000 test, изображения $28\times28$ дополнены нулями до $32\times32$ и реплицированы в 3 канала, архитектура 3-слойной CNN (~113.7 тыс. параметров) и физическая модель чипа сохранены без изменений. Исследуются шесть методов: Off-chip Adam, QAT / Noise-aware Adam, предложенный In-situ LM + Random Sub-chains, In-situ Sliding Window, In-situ Photonic DFA и Forward-Forward. На идеальном чипе Off-chip Adam и QAT достигают 98.50±0.03%, LM + Random Sub-chains — 95.86±0.24%, Sliding Window — 95.35±0.27%, DFA — 94.34±0.24%, Forward-Forward — 81.34±2.44%. На типичном чипе (6 бит, 12% дрейф, шум 0.10) QAT сохраняет 98.08±0.07%, LM — 91.87±0.50%, DFA — 90.79±1.17%, Sliding Window — 90.39±1.97%, тогда как Off-chip Adam падает до 94.63±1.38% и далее до 66.62±11.79% на harsh. На harsh (5 бит, 18%, шум 0.15) QAT даёт 97.44±0.28%, LM — 79.56±7.50%, DFA — 76.36±15.55%, Forward-Forward — 78.06±2.68%, Off-chip Adam — 66.62±11.79%, Sliding Window — 45.35±3.19%. LM использует ровно 1755 физических forward-проходов за 15 эпох (117 батчей/эпоху) и работает 4.88±0.16 с/эпоху на typical. Ablation Study показывает, что Random Sub-chains повышает точность на 0.56 п.п. относительно полной цепи (91.87% против 91.31%) и ускоряет эпоху в 1.78 раза (5.08 с против 9.02 с); `cg_maxiter=4` остаётся лучшим компромиссом, а слишком малое $\mu=0.5$ заметно ухудшает качество и повышает дисперсию; скачок дрейфа 12%→18% на 10-й эпохе снижает финальную точность до 90.82±2.09% против 91.87±0.50% у статического дрейфа. На MNIST, как и на CIFAR-10, QAT остаётся сильнейшим на деградированном чипе, а LM — лучшим среди in-situ методов без обратного прохода через физические веса по среднему качеству на typical и harsh, хотя на harsh его разброс существенно выше.

**Ключевые слова:** фотонные нейросети, in-situ обучение, MNIST, Levenberg–Marquardt, Ridge-регрессия, Random Sub-chains, устойчивость к шуму, Sim-to-Real gap.

---

## 1. Introduction

Фотонные и аналоговые акселераторы позволяют выполнять матричные умножения с высокой энергоэффективностью, однако перенос обучения на физический чип затруднён **Sim-to-Real gap**: квантованием весов ограниченной разрядности, статическим разбросом (дрейфом) и шумом фотодетекторов. Классический backpropagation требует точных градиентов по идеальным весам и цифрового «двойника»; альтернативы без обратного распространения — Forward-Forward и Direct Feedback Alignment — имеют собственные ограничения (несколько проходов, специальная разметка или смещение случайных проекций).

MNIST — стандартный первый стресс-тест для in-situ и модельно-независимого обучения фотонных/оптических систем: он компактен, одноканален и имеет низкое внутриклассовое разнообразие, поэтому даже простые модели и локальные алгоритмы нередко достигают >90% точности. Цель настоящей отдельной работы — проверить, сохраняются ли выводы, полученные на CIFAR-10, на существенно более лёгком датасете при **том же** протоколе деградации чипа, архитектуре сети и бюджете обучения. Мы используем тот же in-situ метод **LM-ΔY + Random Sub-chains**: один физический forward-проход на батч, каскадную оптимизацию целевых активаций с LM-демпфированием, обращение кусочно-линейной активации, аналитический Ridge-шаг для весов и стохастический выбор подцепей.

Вклад работы: (i) адаптация протокола и загрузчика MNIST (padding $28\times28\to32\times32$, репликация в 3 канала) в отдельной папке `mnist/` без изменения исходных файлов CIFAR-10-эксперимента; (ii) полный бенчмарк шести методов на MNIST в четырёх режимах деградации чипа, на трёх сидах и 15 эпохах; (iii) полная Ablation Study по подцепям, итерациям CG, параметру $\mu$ и динамическому скачку дрейфа; (iv) графики 300 DPI и воспроизводимые CSV-артефакты.

---

## 2. Related Work

**Локальные и безбэкпропные алгоритмы.** Классический backpropagation [1], методы Левенберга [2] и Марквардта [3], Difference Target Propagation [4], Direct Feedback Alignment [5] и Forward-Forward [6] формируют теоретическую рамку сравнения. В отличие от DFA и FF, предлагаемый метод не вычисляет обратный проход через физические веса и использует ровно один прямой проход через чип на батч.

**In-situ обучение фотонных вычислений.** Программируемые фотонные схемы [7], физическое/оптическое обучение [8, 9], in-situ adjoint-backpropagation [10, 12, 18] и модельно-независимые подходы G-MFO [11], GIFT [14], VCSEL-сеть [15], аналоговое онлайн-обучение [16], DFA для крупных архитектур [13], спектральные формирователи [17], предобученная фотонная CNN с in-situ донастройкой [20] и forward-only FFzero [19] демонстрируют высокие результаты на MNIST и Fashion-MNIST. Настоящая работа отдельно фиксирует единый протокол с сильной деградацией чипа (5–6 бит, дрейф 12–18%, шум 0.10–0.15) и динамическим скачком дрейфа, чтобы проверить устойчивость выводов на MNIST.

---

## 3. Methodology

### 3.1. Архитектура и физическая модель чипа

Рассматривается 3-слойная свёрточная сеть с ядром $3\times3$, шагом 2 и leaky ReLU активацией $\phi_\alpha(z)=\max(z,\alpha z)$, $\alpha=0.4$. Вход — изображение $32\times32\times3$; размеры активаций после слоёв: $16\times16\times32$, $8\times8\times64$, $4\times4\times128$; readout — линейный слой на 10 классов. Веса имеют формы $(28,32)$, $(289,64)$, $(577,128)$, $(2049,10)$ (с учётом bias-компоненты в im2col-представлении), всего ~113.7 тыс. параметров.

Для каждого свёрточного слоя $\ell\in\{1,2,3\}$ физический чип реализует квантование весов до $b$ бит на сетке $[-3,3]$ и умножение на статический мультипликативный дрейф:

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

где $\delta_\ell\sim\mathcal{N}(0,\sigma_{\text{drift}}^2)$ — статический разброс, $\xi_\ell\sim\mathcal{N}(0,\sigma_{\text{noise}}^2)$ — шум детекторов, $\odot$ — поэлементное умножение, $\oplus$ — конкатенация столбца единиц (bias). В идеальном режиме ($b=32$, $\sigma_{\text{drift}}=\sigma_{\text{noise}}=0$) квантование и шум отключаются. Дополнительно предусмотрен температурный дрейф между эпохами как мультипликативное случайное блуждание $\delta_\ell \leftarrow \delta_\ell\odot(1+\eta_\ell)$.

### 3.2. Целевая функция и целевые активации

Выход сети — логиты $\hat{z} = y_3^{\top} W_{\text{out}} + b_{\text{out}}$. Вместо кросс-энтропии с one-hot меткой используется регрессия на «идеальные» логиты $\pm 2$:

$$
z_c(y) = \begin{cases} +2, & c=y,\\ -2, & c\neq y, \end{cases}
\qquad
\mathcal{L}(W) = \frac{1}{B}\sum_{i=1}^{B}\left\| \hat{z}_i - z(y_i) \right\|_2^2 .
\tag{3}
$$

Такая постановка делает задачу совместимой с обратимой кусочно-линейной активацией и позволяет строить замкнутые/итерационные обновления активаций.

### 3.3. Каскадная оптимизация целевых активаций $\Delta Y$ с демпфированием Левенберга–Марквардта

Идея метода — не распространять градиент через физические веса, а последовательно находить желаемые активации слоёв $Y_\ell^{\text{opt}}$, которые затем аппроксимируются весами аналитически.

**Readout-слой.** Для текущих признаков $Y_3$ и матрицы $W\in\mathbb{R}^{2048\times 10}$ (без bias) ищется поправка $\Delta Y_3$, минимизирующая регуляризованную ошибку:

$$
\min_{\Delta Y}\; \left\| (Y_3+\Delta Y)W + b - Z \right\|_F^2 + \mu\left\|\Delta Y\right\|_F^2 .
\tag{4}
$$

Из условия оптимальности получается замкнутое решение (эквивалент Woodbury-формы, используемой в коде):

$$
\Delta Y^\star = -E\left(W^{\top}W+\mu I_K\right)^{-1}W^{\top}, \qquad E = Y_3 W + b\mathbf{1}^{\top} - Z,
\qquad Y_3^{\text{opt}} = \operatorname{clip}\!\left(Y_3+\Delta Y^\star,\,-6,\,6\right),
\tag{5}
$$

где $K=10$ — число классов.

**Свёрточные слои.** Для слоя $\ell$ (начиная с $Y_3^{\text{opt}}$ вниз) решается линеаризованная задача Левенберга–Марквардта относительно поправки $\Delta$ к активации предыдущего слоя $Y_\ell$:

$$
\min_{\Delta}\; \left\| \Phi_\alpha(Y_\ell) + J_\ell\,\Delta - Y_{\ell+1}^{\text{opt}} \right\|_F^2 + \mu\left\|\Delta\right\|_F^2,
\tag{6}
$$

где $\Phi_\alpha(Y_\ell)=\operatorname{im2col}(Y_\ell)\widetilde{W}_{\ell+1}$ с последующей активацией, а $J_\ell=\partial \Phi_\alpha/\partial Y_\ell$ — якобиан слоя. Нормальные уравнения

$$
\left(J_\ell^{\top}J_\ell + \mu I\right)\Delta = J_\ell^{\top}\!\left(Y_{\ell+1}^{\text{opt}} - \Phi_\alpha(Y_\ell)\right)
\tag{7}
$$

решаются матрично-свободным методом сопряжённых градиентов (CG) с числом итераций `cg_maxiter` $\in\{2,4,6\}$ (по умолчанию 4), после чего $Y_\ell^{\text{opt}}=\operatorname{clip}(Y_\ell+\Delta,-6,6)$. Параметр $\mu$ играет роль доверительной области/демпфирования: большие $\mu$ подавляют неустойчивые поправки в шумном чипе.

### 3.4. Обращение активации и аналитический Ridge-шаг для весов

Зная желаемую активацию $Y_\ell^{\text{opt}}$, обращаем кусочно-линейную активацию:

$$
\phi_\alpha^{-1}(y) = \begin{cases} y, & y\ge 0,\\ y/\alpha, & y<0, \end{cases}
\qquad
\widetilde{Z}_\ell = \phi_\alpha^{-1}\!\left(Y_\ell^{\text{opt}}\right).
\tag{8}
$$

Тогда веса слоя обновляются аналитическим Ridge-решением (псевдообращение с регуляризацией) и экспоненциальным сглаживанием:

$$
W_\ell^\star = \left(X_\ell^{\top}X_\ell + \lambda_\ell I\right)^{-1} X_\ell^{\top}\widetilde{Z}_\ell,
\qquad
W_\ell \leftarrow \operatorname{clip}\!\left((1-\beta_e)W_\ell + \beta_e W_\ell^\star,\,-\gamma,\,\gamma\right),
\tag{9}
$$

где $X_\ell$ — im2col-матрица входа слоя (с bias), $\lambda_\ell = \lambda_\ell^{\text{base}}\cdot s_{\text{reg}}$ ($\lambda^{\text{base}}=(10,5,2,1)$ для readout и трёх свёрточных слоёв), $s_{\text{reg}}$ растёт с уровнем деградации чипа (1, 3, 8, 15), $\gamma=3.0$, а $\beta_e=\max(0.015,\,0.07\cdot 0.9^{\,e-1})$ убывает по эпохам $e$. Для readout-слоя используется линейная версия (9) с $X=[Y_3^{\text{opt}},\mathbf{1}]$.

### 3.5. Random Sub-chains

Чтобы снизить стоимость полного каскадного обновления, на каждом батче случаен выбор подцепи:

$$
s \sim \operatorname{Bernoulli}(p_{\text{full}}), \qquad p_{\text{full}}=0.35 .
\tag{10}
$$

Если $s=1$, обновляются все слои (readout, $W_3$, $W_2$, $W_1$); если $s=0$, обновляется только верхний блок (readout и $W_3$). Это сохраняет дешёвые обновления головы на каждом шаге и лишь в среднем в 35% случаев запускает дорогие CG-решения и Ridge-обновления нижних слоёв. В отличие от классического backprop, физический forward-проход всегда один и тот же (один проход через чип на батч), а Random Sub-chains экономит хост-вычисления.

---



---

## 4. Experimental Setup

### 4.1. Данные и архитектура

- **Датасет:** MNIST, 60 000 train / 10 000 test, 10 классов. Изображения $28\times28$ дополнены нулями по 2 пикселя с каждой стороны до $32\times32$ и реплицированы в 3 канала; пиксели нормализованы в $[-1,1]$, метки one-hot. Реализация загрузчика: `mnist/src/data.py` (`load_mnist`).
- **Модель:** та же 3-слойная свёрточная сеть + линейный readout, leaky ReLU с $\alpha=0.4$, ~113.7 тыс. параметров, что и в основном эксперименте на CIFAR-10.
- **Полный бюджет обучения:** 15 эпох, батч 512; при 60 000 примерах используется 117 полных батчей/эпоху (все батчи в пределах полного размера), три сида `[42, 123, 777]`. Один in-situ метод выполняет ровно $117 \times 15 = 1755$ прямых проходов через чип за обучение.

### 4.2. Режимы деградации чипа

| Режим | Разрядность $b$ | Статический дрейф $\sigma_{\text{drift}}$ | Шум детекторов $\sigma_{\text{noise}}$ | Масштаб регуляризации $s_{\text{reg}}$ |
|---|---:|---:|---:|---:|
| `ideal` | 32 | 0.00 | 0.00 | 1 |
| `light` | 8 | 0.05 | 0.04 | 3 |
| `typical` | 6 | 0.12 | 0.10 | 8 |
| `harsh` | 5 | 0.18 | 0.15 | 15 |

### 4.3. Методы и гиперпараметры

1. **Off-chip Adam** — MSE-обучение в идеальной цифровой арифметике, Adam ($\beta_1=0.9$, $\beta_2=0.999$, $\text{lr}=10^{-3}$), 0 проходов через чип при обучении.
2. **QAT / Noise-aware Adam** — Adam с forward-проходом через физическую модель (STE для квантования, дрейф, шум), 1 проход через чип на батч.
3. **In-situ LM + Random Sub-chains (предложенный метод)** — формулы (4)–(10), $\mu=1.2$, `cg_maxiter=4`, $p_{\text{full}}=0.35$, $\lambda=(10,5,2,1)\cdot s_{\text{reg}}$, $\gamma=3.0$, $\alpha=0.4$, 1 проход через чип на батч.
4. **In-situ Sliding Window** — одношаговая коррекция состояния активаций (`lr_state=0.22`) и Ridge-обновление весов; 1 проход через чип на батч.
5. **In-situ Photonic DFA** — прямые случайные проекции ошибки (`lr_state=0.22`) и Ridge-обновление весов; 1 проход через чип на батч.
6. **Forward-Forward (Spatial + Readout)** — офлайн-обучение на положительных/отрицательных парах, goodness 1.5, $\text{lr}=2\cdot10^{-3}$, аналитический readout Ridge; 0 проходов через чип при обучении.

### 4.4. Метрики и происхождение данных

Фиксируются Test Accuracy (%) на физическом чипе и в идеальной арифметике, время эпохи (с), полное время 15 эпох, число прямых проходов через чип, потеря обучения и кривые по эпохам. Все агрегированные значения — среднее и выборочное стандартное отклонение (`ddof=1`) по трём сидам. Полный прогон выполнен на NVIDIA GeForce RTX 2070 (JAX 0.6.2/CUDA): бенчмарк — 3139 с (~52.3 мин), ablation — 3620 с (~60.3 мин). Артефакты: `mnist/results/benchmark_summary.csv`, `mnist/results/learning_curves.csv`, `mnist/results/benchmark_raw.csv`, `mnist/results/ablation_summary.csv`, `mnist/results/ablation_curves_summary.csv`, `mnist/results/ablation_raw.csv`, `mnist/results/ablation_curves.csv`, логи `mnist/results/benchmark_worker_stdout.log`, `mnist/results/ablation_worker_stdout.log`.

---

## 5. Results & Discussion

### 5.1. Устойчивость к деградации чипа

![Robustness to chip degradation on MNIST](../mnist/results/figures/fig1_robustness.png)

**Рис. 1.** Точность на тесте на фотонном чипе (%) для шести методов на MNIST в четырёх режимах деградации. Точки — среднее по трём сидам `[42, 123, 777]`, усы — `mean ± std` (15 эпох, полный MNIST). Данные: `mnist/results/benchmark_summary.csv`.

**Таблица 1.** Точность на тесте на чипе (%), полный прогон `run_benchmark.py --dataset mnist` (15 эпох, 117 батчей/эпоху, сиды 42/123/777, $n=3$, `mean ± std`). Источник: `mnist/results/benchmark_summary.csv`, режим `full`.

| Метод | Ideal (32b) | Light (8b) | Typical (6b) | Harsh (5b) | Δ(Harsh − Ideal), п.п. |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 98.50 ± 0.03 | 98.40 ± 0.10 | 94.63 ± 1.38 | 66.62 ± 11.79 | -31.88 |
| QAT / Noise-aware Adam | 98.50 ± 0.03 | **98.45 ± 0.11** | **98.08 ± 0.07** | **97.44 ± 0.28** | -1.06 |
| **In-situ LM + Sub-chains (ours)** | 95.86 ± 0.24 | 93.85 ± 0.07 | 91.87 ± 0.50 | 79.56 ± 7.50 | -16.30 |
| In-situ Sliding Window | 95.35 ± 0.27 | 92.62 ± 0.30 | 90.39 ± 1.97 | 45.35 ± 3.19 | -49.99 |
| In-situ Photonic DFA | 94.34 ± 0.24 | 91.91 ± 0.76 | 90.79 ± 1.17 | 76.36 ± 15.55 | -17.98 |
| Forward-Forward | 81.34 ± 2.44 | 81.05 ± 2.63 | 79.31 ± 1.08 | 78.06 ± 2.68 | -3.28 |

- **Off-chip Adam** на идеальном чипе достигает 98.50±0.03%, но при деградации теряет 31.88 п.п. и падает до 66.62±11.79% на `harsh`; на `typical` остаётся 94.63±1.38%. Sim-to-Real gap на MNIST выражен слабее, чем на CIFAR-10, но остаётся существенным.
- **QAT / Noise-aware Adam** — сильнейший метод на всех деградированных режимах: 98.45±0.11% (`light`), 98.08±0.07% (`typical`), 97.44±0.28% (`harsh`), при этом на идеальном чипе совпадает с Off-chip Adam (98.50±0.03%).
- **In-situ LM + Random Sub-chains** занимает первое место среди in-situ методов на `typical` (91.87±0.50%) и лучшее среднее среди in-situ на `harsh` (79.56±7.50%), превосходя DFA (90.79±1.17% и 76.36±15.55%) и Sliding Window (90.39±1.97% и 45.35±3.19%). При этом на `harsh` его разброс между сидами растёт до 7.50 п.п., что указывает на чувствительность к сильной деградации.
- **In-situ Sliding Window** близок к LM на `ideal` и `light`, но на `typical` уступает ему 1.48 п.п., а на `harsh` катастрофически деградирует до 45.35±3.19% (потеря обучения растёт до 25.77 на одном из сидов).
- **In-situ Photonic DFA** занимает третье место среди in-situ на `typical` (90.79±1.17%) и второе на `harsh` по среднему (76.36±15.55%), но имеет высокий разброс на `harsh` (std 15.55 п.п.).
- **Forward-Forward** на MNIST существенно сильнее, чем на CIFAR-10 (81.34±2.44% на `ideal`, 79.31±1.08% на `typical`, 78.06±2.68% на `harsh`), однако уступает всем in-situ методам, кроме Sliding Window на `harsh`, и остаётся самым медленным по времени эпохи.

### 5.2. Вычислительная стоимость и проходы через чип

**Таблица 2.** Стоимость обучения и точность в типичном режиме (`typical`: 6-bit, 12% drift, noise 0.10), полный MNIST-прогон (15 эпох, сиды 42/123/777, $n=3$, `mean ± std`). Источник: `mnist/results/benchmark_summary.csv`.

| Метод | Chip Acc, % | Ideal Acc, % | Время эпохи, с | Полное время (15 эпох), с | Проходов через чип (15 эпох) |
|---|---:|---:|---:|---:|---:|
| Off-chip Adam | 94.63 ± 1.38 | 98.50 ± 0.03 | 1.93 ± 0.20 | 28.9 ± 3.0 | 0 |
| QAT / Noise-aware Adam | 98.08 ± 0.07 | 97.47 ± 0.36 | 1.87 ± 0.07 | 28.1 ± 1.0 | 1755 |
| **In-situ LM + Sub-chains (ours)** | 91.87 ± 0.50 | 91.75 ± 0.31 | 4.88 ± 0.16 | 73.2 ± 2.4 | 1755 |
| In-situ Sliding Window | 90.39 ± 1.97 | 85.26 ± 4.25 | 3.10 ± 0.08 | 46.5 ± 1.2 | 1755 |
| In-situ Photonic DFA | 90.79 ± 1.17 | 90.44 ± 0.80 | 3.02 ± 0.08 | 45.3 ± 1.2 | 1755 |
| Forward-Forward | 79.31 ± 1.08 | 81.37 ± 2.44 | 9.88 ± 0.06 | 148.2 ± 1.0 | 0 |

- Все in-situ методы (QAT, LM, Sliding Window, DFA) выполняют ровно 1755 физических forward-проходов за 15 эпох (117 проходов на эпоху).
- **QAT** — самый быстрый среди in-situ на `typical` (1.87±0.07 с/эпоху, 28.1±1.0 с всего); **DFA** (3.02±0.08 с) и **Sliding Window** (3.10±0.08 с) следуют за ним, **LM** медленнее DFA на 62% (4.88±0.16 с, 73.2±2.4 с всего).
- **Forward-Forward** в 2.0 раза медленнее LM (9.88±0.06 с/эпоху, 148.2±1.0 с всего), а **Off-chip Adam** самый быстрый (1.93±0.20 с/эпоху, 28.9±3.0 с всего), но проигрывает QAT 3.45 п.п. на `typical` и 30.82 п.п. на `harsh`.
- Время эпохи LM на MNIST ниже, чем на CIFAR-10 (4.88 с против 39.47 с в основном прогоне), что отражает меньшую вычислительную стоимость хостовых операций при том же числе батчей и архитектуре.

### 5.3. Сходимость по эпохам

![Learning curves on MNIST typical chip](../mnist/results/figures/fig2_convergence.png)

**Рис. 2.** Кривые обучения на типичном фотонном чипе (6-bit, 12% drift, noise 0.10; полный MNIST-прогон: 15 эпох, сиды 42/123/777): (a) точность на тесте на чипе, (b) MSE-потеря обучения. Показаны средние значения и полосы `mean ± std` по трём сидам. Данные: `mnist/results/learning_curves.csv`, режим `regime=typical`.

**Таблица 3.** Потеря обучения и точность на чипе по эпохам, `typical`, полный MNIST-прогон (15 эпох, сиды 42/123/777, $n=3$, `mean ± std`). Источник: `mnist/results/learning_curves.csv`.

| Метод | Loss, эп. 1 | Loss, эп. 15 | Chip Acc, эп. 1, % | Chip Acc, эп. 5, % | Chip Acc, эп. 10, % | Chip Acc, эп. 15, % |
|---|---:|---:|---:|---:|---:|---:|
| Off-chip Adam | 0.7476 ± 0.0159 | 0.1272 ± 0.0014 | 89.20 ± 1.75 | 94.43 ± 0.81 | 94.36 ± 1.99 | 94.63 ± 1.38 |
| QAT / Noise-aware Adam | 0.7669 ± 0.0168 | 0.1699 ± 0.0034 | 92.00 ± 0.44 | 97.29 ± 0.13 | 97.80 ± 0.05 | **98.08 ± 0.07** |
| **In-situ LM + Sub-chains (ours)** | 0.7523 ± 0.0289 | 0.5030 ± 0.0304 | 91.95 ± 0.67 | 91.78 ± 0.49 | 92.03 ± 0.62 | 91.87 ± 0.50 |
| In-situ Sliding Window | 0.7535 ± 0.0305 | 1.0925 ± 0.5874 | 90.94 ± 0.51 | 89.33 ± 1.90 | 90.26 ± 0.74 | 90.39 ± 1.97 |
| In-situ Photonic DFA | 0.8170 ± 0.0267 | 0.5536 ± 0.0405 | 89.58 ± 0.87 | 90.17 ± 0.23 | 90.89 ± 0.79 | 90.79 ± 1.17 |
| Forward-Forward | 1.3601 ± 0.0043 | 0.9718 ± 0.0035 | 93.72 ± 0.32 | 87.48 ± 1.26 | 85.32 ± 0.30 | 79.31 ± 1.08 |

- **LM** быстро выходит на плато: 91.95±0.67% уже после 1-й эпохи, затем 91.78 / 92.03 / 91.87% на эпохах 5 / 10 / 15 при потере 0.7523 → 0.5030. На MNIST ранняя сходимость почти полностью определяет финальный результат.
- **QAT** устойчиво растёт до 98.08±0.07% к 15-й эпохе (потеря 0.1699±0.0034) и заметно превосходит LM на деградированном чипе.
- **Off-chip Adam** достигает 94.43±0.81% к 5-й эпохе и стабилизируется около 94.6%, тогда как его идеальная точность 98.50%; на `typical` сохраняется разрыв ~3.9 п.п. относительно QAT.
- **Sliding Window** колеблется и теряет устойчивость к концу обучения: потеря растёт с 0.7535 до 1.0925±0.5874, а точность на `typical` остаётся около 90.4%.
- **DFA** медленно и устойчиво растёт с 89.58±0.87% до 90.79±1.17% при снижении потери до 0.5536±0.0405.
- **Forward-Forward** после 1-й эпохи показывает 93.72±0.32%, но затем точность падает до 79.31±1.08% к 15-й эпохе, несмотря на снижение FF-потери; локальные goodness-признаки плохо переносятся на линейный readout в данной постановке.

---

## 6. Ablation Study & Dynamic Re-calibration

Ablation Study выполнена на MNIST в полном режиме: 15 эпох, 117 батчей/эпоху, три сида `[42, 123, 777]`, режим `typical` (6-bit, 12% drift, noise 0.10), 10 конфигураций. Все числа ниже — из `mnist/results/ablation_summary.csv`, `mnist/results/ablation_curves_summary.csv`, `mnist/results/ablation_raw.csv`, `mnist/results/ablation_curves.csv` ($n=3$, `mean ± std`). В эксперименте `dynamic_drift` скачок дрейфа происходит на 10-й эпохе: $\sigma_{\text{drift}}$ заменяется новой реализацией с уровнем 0.18.

**Таблица 4a.** Конфигурации Ablation Study и стоимость эпохи (`run_ablation.py --dataset mnist`, полный режим: `typical`, 15 эпох, 117 батчей/эпоху, сиды 42/123/777, $n=3$, `mean ± std`). Источник: `mnist/results/ablation_summary.csv`.

| Эксперимент | Конфигурация | $p_{\text{full}}$ | CG maxiter | $\mu$ | Скачок дрейфа | Время эпохи, с |
|---|---|---:|---:|---:|---|---:|
| Sub-chains | `subchains` | 0.35 | 4 | 1.2 | нет | 5.08 ± 0.55 |
| Sub-chains | `full_chain` | 1.00 | 4 | 1.2 | нет | 9.02 ± 0.01 |
| CG iterations | `cg_2` | 1.00 | 2 | 1.2 | нет | 6.81 ± 0.11 |
| CG iterations | `cg_4` | 1.00 | 4 | 1.2 | нет | 9.05 ± 0.01 |
| CG iterations | `cg_6` | 1.00 | 6 | 1.2 | нет | 11.38 ± 0.11 |
| Trust region $\mu$ | `mu_0.5` | 1.00 | 4 | 0.5 | нет | 9.03 ± 0.02 |
| Trust region $\mu$ | `mu_1.2` | 1.00 | 4 | 1.2 | нет | 9.04 ± 0.01 |
| Trust region $\mu$ | `mu_2.5` | 1.00 | 4 | 2.5 | нет | 9.04 ± 0.02 |
| Dynamic drift | `drift_static` | 0.35 | 4 | 1.2 | нет | 4.80 ± 0.08 |
| Dynamic drift | `drift_jump` | 0.35 | 4 | 1.2 | да (эп. 10 → 18%) | 4.80 ± 0.08 |

**Таблица 4b.** Результирующее качество и потеря для конфигураций Ablation Study (полный режим, `typical`, 15 эпох, сиды 42/123/777, $n=3$, `mean ± std`). Все конфигурации выполняют 1755 проходов через чип. Источник: `mnist/results/ablation_summary.csv`.

| Конфигурация | Chip Acc, % | Ideal Acc, % | Final Loss | Полное время, с |
|---|---:|---:|---:|---:|
| `subchains` | **91.87 ± 0.50** | 91.75 ± 0.31 | 0.5030 ± 0.0304 | 76.1 ± 8.2 |
| `full_chain` | 91.31 ± 0.26 | 89.89 ± 0.70 | 0.6611 ± 0.0353 | 135.4 ± 0.2 |
| `cg_2` | 90.33 ± 1.42 | 88.53 ± 1.77 | 0.6838 ± 0.0655 | 102.1 ± 1.6 |
| `cg_4` | 91.31 ± 0.26 | 89.89 ± 0.70 | 0.6611 ± 0.0353 | 135.7 ± 0.2 |
| `cg_6` | 89.63 ± 1.21 | 90.17 ± 1.42 | 1.1972 ± 0.5135 | 170.7 ± 1.6 |
| `mu_0.5` | 87.54 ± 3.46 | 89.14 ± 2.44 | 1.5164 ± 0.5500 | 135.4 ± 0.3 |
| `mu_1.2` | 91.31 ± 0.26 | 89.89 ± 0.70 | 0.6611 ± 0.0353 | 135.6 ± 0.2 |
| `mu_2.5` | 91.16 ± 1.07 | 90.72 ± 1.20 | 0.7435 ± 0.2064 | 135.6 ± 0.3 |
| `drift_static` | **91.87 ± 0.50** | 91.75 ± 0.31 | 0.5030 ± 0.0304 | 72.0 ± 1.2 |
| `drift_jump` | 90.82 ± 2.09 | 91.51 ± 0.73 | 0.5979 ± 0.1129 | 71.9 ± 1.1 |

![Ablation study and dynamic drift response on MNIST](../mnist/results/figures/fig3_ablation_and_drift.png)

**Рис. 3.** Ablation Study и реакция на скачок дрейфа на MNIST (полный прогон: 15 эпох, сиды 42/123/777, `typical`): (a) Random Sub-chains против Full-chain; (b) точность по эпохам при `CG maxiter` = 2, 4, 6; (c) влияние $\mu$ = 0.5, 1.2, 2.5; (d) статический дрейф 12% против скачка до 18% на 10-й эпохе. Данные: `mnist/results/ablation_summary.csv`, `mnist/results/ablation_curves_summary.csv`.

### 6.1. Random Sub-chains vs Full-chain

При $p_{\text{full}}=0.35$ среднее время эпохи составляет **5.08±0.55 с** против **9.02±0.01 с** у полного прохода (ускорение **1.78×**), а полное время обучения — 76.1±8.2 с против 135.4±0.2 с. Точность на чипе при этом выше: **91.87±0.50% против 91.31±0.26% (+0.56 п.п.)**, потеря ниже (0.5030±0.0304 против 0.6611±0.0353), идеальная точность также выше (91.75±0.31% против 89.89±0.70%). Вывод о выигрыше Random Sub-chains по скорости и качеству воспроизводится на MNIST, хотя прирост точности меньше, чем на CIFAR-10 (+2.63 п.п.).

### 6.2. Число итераций CG (`cg_maxiter` = 2, 4, 6)

- `cg_2`: 90.33±1.42% (Loss 0.6838±0.0655), 6.81±0.11 с/эпоху;
- `cg_4`: **91.31±0.26%** (Loss 0.6611±0.0353), 9.05±0.01 с/эпоху;
- `cg_6`: 89.63±1.21% (Loss 1.1972±0.5135), 11.38±0.11 с/эпоху.

На MNIST рост числа итераций CG не даёт монотонного выигрыша: `cg_4` лучше `cg_2` на 0.98 п.п., но `cg_6` уступает `cg_4` на 1.68 п.п. и заметно повышает дисперсию потерь. Время эпохи растёт с 6.81 до 11.38 с (+67%). Практический вывод: `cg_maxiter=4` — разумный компромисс и на MNIST; увеличение до 6 не оправдано.

### 6.3. Параметр доверительной области $\mu$

- $\mu=0.5$: 87.54±3.46% (Ideal 89.14±2.44%), Loss 1.5164±0.5500;
- $\mu=1.2$: **91.31±0.26%** (Ideal 89.89±0.70%), Loss 0.6611±0.0353;
- $\mu=2.5$: 91.16±1.07% (Ideal 90.72±1.20%), Loss 0.7435±0.2064.

Слишком малое демпфирование $\mu=0.5$ приводит к выраженной нестабильности (std 3.46 п.п., потеря 1.5164±0.5500). Значения $\mu=1.2$ и $\mu=2.5$ близки по среднему (разница 0.15 п.п.), но $\mu=1.2$ даёт меньший разброс и меньшую потерю; значение по умолчанию $\mu=1.2$ обосновано и на MNIST.

### 6.4. Динамический дрейф и онлайн-перекалибровка

**Таблица 5.** Поэпохальная динамика при статическом дрейфе и скачке дрейфа на 10-й эпохе (`run_ablation.py --dataset mnist`, полный режим: `typical`, 15 эпох, сиды 42/123/777, $n=3$, `mean ± std`; время эпохи — среднее по сидам). Источник: `mnist/results/ablation_curves_summary.csv`, `mnist/results/ablation_summary.csv`.

| Конфигурация | Эпоха | Фаза | Chip Acc, % | Ideal Acc, % | Train Loss | Время эпохи, с |
|---|---:|---|---:|---:|---:|---:|
| `drift_static` | 9 | статический (12%) | 91.69 ± 0.39 | 91.76 ± 0.57 | 0.4799 ± 0.0075 | 4.98 |
| `drift_static` | 10 | статический (12%) | 92.03 ± 0.62 | 91.98 ± 0.56 | 0.4991 ± 0.0536 | 4.78 |
| `drift_static` | 15 | статический (12%) | 91.87 ± 0.50 | 91.75 ± 0.31 | 0.5030 ± 0.0304 | 4.64 |
| `drift_jump` | 9 | pre (12%) | 91.69 ± 0.39 | 91.76 ± 0.57 | 0.4799 ± 0.0075 | 4.98 |
| `drift_jump` | 10 | post (18%) | 92.16 ± 0.53 | 91.87 ± 0.74 | 0.5325 ± 0.0382 | 4.78 |
| `drift_jump` | 15 | post (18%) | 90.82 ± 2.09 | 91.51 ± 0.73 | 0.5979 ± 0.1129 | 4.64 |

- До 9-й эпохи конфигурации полностью идентичны. Сразу после скачка на 10-й эпохе средняя точность даже немного выше у `drift_jump` (92.16±0.53% против 92.03±0.62%), однако потеря обучения растёт с 0.4799±0.0075 до 0.5325±0.0382.
- К 15-й эпохе `drift_jump` снижается до 90.82±2.09% против 91.87±0.50% у статического дрейфа (−1.05 п.п.), а потеря растёт до 0.5979±0.1129 против 0.5030±0.0304. Идеальная точность при этом почти не меняется (91.51±0.73% против 91.75±0.31%), то есть основная часть падения обусловлена новым аппаратным дрейфом.
- Падение на MNIST (−1.05 п.п.) существенно меньше, чем на CIFAR-10 (−2.47 п.п.), но дисперсия на `drift_jump` (std 2.09 п.п.) указывает на чувствительность отдельных сидов к резкому изменению чипа.

---

## 7. Conclusion & Limitations

### 7.1. Выводы

1. **QAT / Noise-aware Adam остаётся сильнейшим методом на деградированных чипах и на MNIST:** 98.08±0.07% на `typical` и 97.44±0.28% на `harsh` при 98.50±0.03% на `ideal`; Off-chip Adam теряет 31.88 п.п. к `harsh` (66.62±11.79%).
2. **In-situ LM + Random Sub-chains — лучший среди in-situ методов без обратного прохода через физические веса на `typical` и по среднему на `harsh`:** 91.87±0.50% и 79.56±7.50% против 90.79±1.17% / 76.36±15.55% у DFA и 90.39±1.97% / 45.35±3.19% у Sliding Window. На `harsh` LM имеет заметно меньший разброс, чем DFA, но всё ещё высокий (std 7.50 п.п.).
3. **Стоимость и проходы:** LM использует ровно 1755 физических forward-проходов за 15 эпох и работает 4.88±0.16 с/эпоху на `typical` (73.2±2.4 с всего) — в 2.0 раза быстрее Forward-Forward (9.88±0.06 с), но медленнее QAT (1.87 с), DFA (3.02 с) и Sliding Window (3.10 с).
4. **Random Sub-chains — ключевой практический выигрыш:** +0.56 п.п. точности на чипе (91.87% против 91.31%) и ускорение эпохи в 1.78 раза (5.08 с против 9.02 с).
5. **CG и $\mu$:** `cg_maxiter=4` — лучший компромисс (91.31±0.26%); `cg_6` ухудшает среднее (89.63±1.21%) и повышает дисперсию; $\mu=0.5$ нестабильно (87.54±3.46%), тогда как $\mu=1.2$ и $\mu=2.5$ близки по среднему (91.31% против 91.16%).
6. **Динамический дрейф:** скачок 12%→18% на 10-й эпохе приводит к снижению точности до 90.82±2.09% против 91.87±0.50% у статического дрейфа (−1.05 п.п.) без восстановления за 5 пост-скачковых эпох; эффект на MNIST мягче, чем на CIFAR-10.

### 7.2. Ограничения

- **Требование обратимой/монотонной активации.** Обращение $\phi_\alpha^{-1}$ корректно для кусочно-линейных обратимых активаций (leaky ReLU); для насыщающихся или необратимых нелинейностей метод требует модификации.
- **Решение СЛАУ на хосте.** Ridge- и CG-шаги выполняются на цифровом хосте; на больших слоях хост-часть может доминировать по времени.
- **Разрыв с QAT.** На MNIST LM уступает QAT на 6.21 п.п. на `typical` и 17.88 п.п. на `harsh`; QAT использует цифрового двойника и STE, тогда как LM опирается только на физический forward-проход.
- **Высокая дисперсия на harsh.** У LM и DFA на `harsh` std достигает 7.50 и 15.55 п.п. соответственно, а Sliding Window теряет качество до 45.35±3.19%; выводы для harsh-режима на MNIST требуют большего числа сидов.
- **Один датасет и одна архитектура.** Настоящая статья намеренно повторяет компактную 3-слойную CNN с padding/репликацией MNIST; выводы не претендуют на обобщение на более глубокие или другие архитектуры.

### 7.3. Воспроизводимость

```bash
cd mnist
PYTHONPATH=../.pydeps: python3 -u run_benchmark.py --dataset mnist
PYTHONPATH=../.pydeps: python3 -u run_ablation.py --dataset mnist
PYTHONPATH=../.pydeps: python3 -u plot_paper_figures.py
```

Артефакты: `mnist/src/` (локальная копия модулей с загрузчиком MNIST), `mnist/run_benchmark.py`, `mnist/run_ablation.py`, `mnist/plot_paper_figures.py`, `mnist/results/*.csv`, `mnist/results/figures/*.png`, логи `mnist/results/benchmark_worker_stdout.log` и `mnist/results/ablation_worker_stdout.log`. Полные времена на GPU: бенчмарк 3139.0 с, ablation 3619.5 с.

---

## Приложение A. Источники таблиц и рисунков

| Таблица / рисунок | CSV-источник |
|---|---|
| Табл. 1, 2; Рис. 1 | `mnist/results/benchmark_summary.csv` |
| Табл. 3; Рис. 2 | `mnist/results/learning_curves.csv` (`regime=typical`) |
| Табл. 4a, 4b, 5; Рис. 3 | `mnist/results/ablation_summary.csv`, `mnist/results/ablation_curves_summary.csv` |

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

