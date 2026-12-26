# Обзор литературы: стандартные архитектуры и точность in-situ обучения фотонных/оптических сетей

**Дата:** 26 декабря 2026 г.  
**Область:** in-situ / on-chip обучение фотонных и оптических нейронных сетей, а также близкие безбэкпропные подходы.  
**Замечание о сопоставимости:** приведённые ниже точности получены на разных датасетах (MNIST, Fashion-MNIST, CIFAR-10, vowel), разных архитектурах (MLP, малые CNN, diffractive-слои, ResNet-18/VGG-8), разных протоколах (эксперимент на физическом чипе vs симулятор; обучение с нуля vs дообучение цифрового двойника; разные эпохи/батчи/аугментации). Поэтому числа — ориентиры, а не строгое ранжирование «одного и того же бенчмарка».

## 1. Сводная таблица архитектур и результатов

| Работа | Платформа / метод | Датасет | Архитектура сети | Тип обучения | Достигнутая точность |
|---|---|---|---|---|---|
| Ranjan, Thakral, Sehgal, arXiv:2604.02429 (2026) | Полностью фотонная CNN (MZI-меши, MMI-деревья, microring-нелинейность), дифференцируемый цифровой двойник + gradient-free in-situ (2 прямых прохода) | MNIST | Фотонная CNN: свёртки, max-pooling, нелинейность, FC-слои | Ex-situ BP по цифровому двойнику + in-situ донастройка | **97.45%** (цифровой двойник), **94.49%** (фотонный чип) |
| L2ight, arXiv:2110.14807 (2023) | In-situ subspace learning / zero-order оптимизация для ONN (симуляция, неидеальный оптический тензорный процессор) | CIFAR-10 | **ResNet-18**, VGG-8; также CNN-S (CONV8K3S2-CONV6K3S2-FC10) на MNIST, CNN-L (3×CONV64K3-Pool5-FC10) на Fashion-MNIST | Предобучение + in-situ subspace learning (не строго forward-only; оценки градиентов) | **93.91 ± 0.02%** (ResNet-18, CIFAR-10), **90.20 ± 0.05%** (VGG-8, CIFAR-10) — симуляция |
| GIFT (Kosmella et al.), arXiv:2506.22122 (2025) | In-situ fine-tuning ONN по градиентной информации о шуме (GIFT) | MNIST | **5-слойная FFN 784–500–100–100–10** (tanh); более глубокая 784–500–250–250–100–50–10 | In-silico предобучение + in-situ fine-tuning | До **+28% относительного** прироста точности при неверной спецификации шума (относительно baseline) |
| G-MFO (Zhao, Shu, Zhou), arXiv:2307.11957 / TPAMI 2024 | Gradient-based model-free optimization (Monte-Carlo градиент) для дифракционных оптических систем | MNIST, Fashion-MNIST | 1–2 дифракционных фазовых слоя 128×128 (16 384 обучаемых параметра на слой) | In-situ, model-free | Однослойный эксперимент: 83.1% (MNIST), 74.0% (FMNIST); двухслойный симулятор превосходит hybrid training |
| Moustakas, Bogris, Mesaritakis, arXiv:2512.20580 (2025) | Программируемые спектральные формирователи (16 оптических узлов), BP и Forward-Forward | Fashion-MNIST | Свёрточный оптический узел на частотных ядрах (16 фильтров; лёгкая версия 6 фильтров) | Backpropagation и Forward-Forward; эксперимент на waveshaper | **90.1%** (16 узлов, BP), 89.4% (6 узлов, BP), **88.54%** (6 узлов, Forward-Forward); эксперимент −0.2% |
| FICONN (Bandyopadhyay et al.), arXiv:2208.01623 / Nat. Photonics 2024 | Полностью интегрированная когерентная фотонная сеть: 12 NOFU + 3 CMXU, in-situ обучение | Vowel classification | 3-слойная DNN (12 нелинейных блоков, 3 матричных умножителя) | In-situ обучение (оптическое ускорение) | **92.7%** на тесте = 92.7% цифровой модели с тем же числом весов |
| Pai et al., arXiv:2205.08501 / Science 2023 | Кремниевые фотонные MZI-меши + цифровые нелинейности; in-situ backpropagation на упакованном чипе | Задачи классификации | Каскад MZI-мешей (photonic mesh) + digital nonlinearities | In-situ backpropagation (аналоговое измерение градиентов) | Точность «similar to digital equivalents» в присутствии систематической ошибки (в abstract нет единого числа) |
| Skalli et al., arXiv:2503.16943 (2025) | LA-VCSEL оптическая нейросеть; model-free алгоритмы (PEPG, SPSA и др.) | MNIST (one-vs-all) | 100-узловая VCSEL-сеть с фиксированными входными/рекуррентными весами и Boolean readout | Физическое обучение (in-situ) | LA-VCSEL ~84%, линейная регрессия ~92%; программная 100-узловая FFNN ~97.5% (референс) |
| Dual Adaptive Training (DAT), arXiv:2212.06141 (2023) | Дифракционные фотонные нейросети DPNN-S/DPNN-M | MNIST, Fashion-MNIST | Блоки из двух фазовых модуляторов + intensity measurement; DPNN-M из 7 блоков | In-situ адаптивное обучение | Превосходит in-silico прямое развёртывание и physics-aware training (PAT) |
| FFzero (Guo et al.), arXiv:2603.24790 (2026) | Forward-only локальное обучение без backprop/autodiff; симулированная фотонная сеть | Классификация и регрессия | MLP и CNN; фотонная симуляция | Forward-only, локальные цели + directional derivative | Демонстрация стабильного обучения без BP; используется как концептуальный ориентир |
| **Наша работа (DE-ΔY)** | In-situ DE-ΔY: прямой популяционный поиск ΔY + Pseudoinverse/Orthogonal-MZI + Hybrid | CIFAR-10, MNIST | 3-слойная CNN (32/64/128 каналов, ~113.7 тыс. параметров) + readout | Строго forward-only in-situ (DE-ΔY); Hybrid — 3 эпохи из Off-chip Adam | CIFAR-10: 47.06/46.69% (Orth, typical/harsh); MNIST: 92.20/90.10%; Hybrid: 57.39/52.06% и 96.96/95.31%; Off-chip Adam ideal: 62.35% / 98.50% |

## 2. Какие «стандартные» архитектуры встречаются в литературе

1. **Многослойные полносвязные сети (MLP/FFN):**
   - GIFT: 5-слойная FFN **784–500–100–100–10** (и более глубокая 784–500–250–250–100–50–10) на MNIST;
   - VCSEL-сеть: 100 узлов, one-vs-all MNIST;
   - FICONN: 3-слойная DNN (12 NOFU, 3 CMXU) на vowel-классификации;
   - L2ight: MLP 8–16–16–4 на Vowel.
2. **Небольшие свёрточные сети:**
   - L2ight: **CNN-S** `CONV8K3S2–CONV6K3S2–FC10` на MNIST; **CNN-L** `{CONV64K3}×3–Pool5–FC10` на Fashion-MNIST;
   - PCNN (2026): фотонная CNN для MNIST (свёртки + max-pool + нелинейность + FC);
   - наша 3-слойная CNN (CONV32/Filters3×3 stride2 → CONV64 → CONV128 → FC10) на CIFAR-10 и MNIST.
3. **Более глубокие стандартные сети:**
   - L2ight: **VGG-8** и **ResNet-18** на CIFAR-10/CIFAR-100/TinyImageNet (в симуляции; сообщается 93.91% для ResNet-18 на CIFAR-10 и 90.20% для VGG-8);
   - Transformer/1B-параметровые архитектуры с DFA в гибридной электронно-фотонной системе (arXiv:2409.12965) — не in-situ фотонное обучение, а оптическое ускорение обратной связи.
4. **Дифракционные/оптические вычислители:**
   - G-MFO: 1–2 фазовых слоя 128×128;
   - DAT: DPNN-S (1 блок) и DPNN-M (7 блоков);
   - спектральные формирователи: 16 (или 6) оптических узлов.
5. **Специализированные фотонные ячейки:**
   - MZI-меши с digital nonlinearities (Pai et al.), CMXU+NOFU (FICONN), microring weight bank + photodetectors (Guo et al. 2025), VCSEL-сеть (Skalli et al.).

## 3. Какое решение в литературе можно считать «максимально точным»

Если понимать «максимально точное» как **наибольшую опубликованную точность именно при in-situ/on-chip обучении фотонной сети**, то по обзору:

- **MNIST, фотонное железо:** лидер — **PCNN (Ranjan et al., 2026, arXiv:2604.02429)**: **94.49%** на полностью фотонной CNN (MZI + MMI + microring) и **97.45%** у её дифференцируемого цифрового двойника; обучение — ex-situ BP по двойнику + in-situ gradient-free донастройка за два прямых прохода.
- **CIFAR-10, симуляция ONN:** наиболее высокий результат в обзоре — **L2ight (arXiv:2110.14807)** на **ResNet-18**: **93.91 ± 0.02%** (и 90.20 ± 0.05% на VGG-8) при in-situ subspace learning с предобученным отображением и неидеальным оптическим тензорным ядром. Это не строго forward-only метод (используются приближённые градиенты/zero-order оценки), но он показывает, чего можно достичь на стандартной глубокой архитектуре при доступе к subspace-предобучению.
- **Fashion-MNIST:** спектральный формирователь (Moustakas et al., 2025) — **90.1%** (BP, 16 узлов) и **88.54%** (Forward-Forward, 6 фильтров); G-MFO на дифракционном симуляторе демонстрирует преимущество над hybrid training.
- **Vowel / простая классификация:** FICONN — **92.7%** (in-situ = digital).
- **Сравнение с цифровым пределом:** для MNIST лучшие цифровые сети дают ~99%+, у PCNN цифровой двойник — 97.45%; наш Off-chip Adam на 3-слойной CNN даёт 98.50% на идеальном чипе (архитектура и протокол другие), Hybrid DE-ΔY — 96.96% (`typical`) / 95.31% (`harsh`), что близко к уровню PCNN на фотонном железе (94.49%) и к цифровому двойнику (97.45%). Для CIFAR-10 наша компактная 3-слойная CNN даёт 62.35% (Off-chip Adam ideal), 57.39% (Hybrid) и 47.06%/46.69% (DE-ΔY Orth `typical`/`harsh`), тогда как L2ight на ResNet-18 сообщает 93.91% в симуляции — разрыв объясняется прежде всего архитектурой (ResNet-18 vs 3-слойная CNN ~113.7k параметров), протоколом (аугментации, 200 эпох, subspace-предобучение) и постановкой (in-situ subspace learning vs строго forward-only DE-ΔY).

**Вывод:** в литературе нет единого «самого точного» результата для всех условий; корректное сравнение требует одинаковых датасета, архитектуры, бюджета и физической модели. Наиболее сильные опубликованные ориентиры: PCNN 94.49%/97.45% (MNIST, фотоника/цифровой двойник) и L2ight 93.91% (CIFAR-10, ResNet-18, симуляция). Наша работа дополняет их строго forward-only методом для малой CNN и демонстрирует, что на жёстком чине DE-ΔY Orthogonal превосходит линейный LM-ΔY.

## 4. Что из этого следует проверить на стандартной архитектуре

1. **5-слойная FFN 784–500–100–100–10 из GIFT** — наиболее простая «стандартная» архитектура из литературы; на ней можно напрямую применить наши DE-ΔY / Hybrid и сравнить с нашей 3-слойной CNN и с цифровыми/литературными ориентирами.
2. **CNN-S `CONV8K3S2–CONV6K3S2–FC10` (L2ight, MNIST) и CNN-L `{CONV64K3}×3–Pool5–FC10` (Fashion-MNIST)** — стандартные малые CNN; интересны для проверки масштабируемости DE-ΔY на архитектурах с другой глубиной/каналами.
3. **VGG-8 / ResNet-18 на CIFAR-10** — наиболее амбициозный ориентир (L2ight 93.91%); для строгого аналитического M-step DE-ΔY потребуется либо блочное/приближённое обращение крупных слоёв, либо замена Ridge на итеративные решатели; это направление будущей работы.
4. **U-Net для сегментации** — следующая более сложная задача: требуются skip-connections (мы уже проверили фиксированные residual-shortcuts в разделе 5.8 нашей статьи), upsampling/transposed-conv и больше слоёв; DE-ΔY концептуально переносим (популяция в активациях + аналитический M-step), но потребуется поддержка многомасштабных признаков и более дешёвых M-шагов. В текущей работе оставлено как направление развития.

## 5. Источники (arXiv IDs)

- 2604.02429 — Ranjan, Thakral, Sehgal. Photonic convolutional neural network with pre-trained in situ training (2026).
- 2506.22122 — Kosmella, Stabile, Sanders. In situ fine-tuning of in silico trained Optical Neural Networks (GIFT, 2025).
- 2307.11957 — Zhao, Shu, Zhou. High-performance real-world optical computing trained by in situ gradient-based model-free optimization (G-MFO; TPAMI 2024).
- 2512.20580 — Moustakas, Bogris, Mesaritakis. Programmable Optical Spectrum Shapers as Computing Primitives for Accelerating Convolutional Neural Networks (2025).
- 2208.01623 — Bandyopadhyay et al. Single chip photonic deep neural network with accelerated training (FICONN; Nat. Photonics 2024).
- 2205.08501 — Pai et al. Experimentally realized in situ backpropagation for deep learning in nanophotonic neural networks (Science 2023).
- 2503.16943 — Skalli et al. Model-free front-to-end training of a large high performance laser neural network (2025).
- 2212.06141 — Dual adaptive training of photonic neural networks (2023).
- 2603.24790 — Guo et al. Local learning for stable backpropagation-free neural network training towards physical learning (FFzero, 2026).
- 2110.14807 — L2ight: Enabling On-Chip Learning for Optical Neural Networks via Efficient in-situ Subspace Optimization (2023).
- 1805.09943 — Hughes et al. Training of photonic neural networks through in situ backpropagation (Optica 2018).
- 2506.18041 — Guo et al. Fully analog end-to-end online training with real-time adaptibility on integrated photonic platform (2025).
- 2506.14272 — GHz spiking neuromorphic photonic chip with in-situ training (2025).
- 2409.12965 — Wang et al. Streamlined optical training of large-scale modern deep learning architectures with direct feedback alignment (2024).
