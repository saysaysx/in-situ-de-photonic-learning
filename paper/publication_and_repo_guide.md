# Рекомендации по размещению проекта на GitHub и публикации статьи

## 1. Рекомендуемая структура GitHub-репозитория

Текущий каталог `photo_neuro/` содержит много легаси-скриптов, локальных кэшей
(`.pydeps`, `.cache`), `response.zip` воркера и файлов с окружением (`.env`).
Для публичного репозитория рекомендуется **не публиковать рабочий каталог
целиком**, а собрать чистый репозиторий (или подкаталог `de-delta-y/`) со
следующей структурой:

```text
de-delta-y/
├── README.md                  # аннотация, ключевые результаты, quickstart, citation, лицензия
├── LICENSE                    # MIT для кода; CC-BY-4.0 для статьи/таблиц/рисунков
├── CITATION.cff               # метаданные для цитирования (авторы, версия, DOI Zenodo)
├── pyproject.toml             # или requirements.txt: jax==0.6.2 (CUDA), numpy, matplotlib, keras/tensorflow-cpu
├── .gitignore                 # .env, .cache/, .pydeps/, .jax_cache/, __pycache__/, *.zip, results/raw/
├── configs/
│   ├── regimes.json           # ideal/light/typical/harsh: bits, drift, noise, lam_scale
│   └── de_default.json        # K=8, eps=1.0, eta=1.0, p_top/p_mid/p_full, beta и т.д.
├── src/
│   ├── data.py                # CIFAR-10, MNIST (и опционально Fashion-MNIST/SVHN)
│   ├── model.py               # 3-слойная CNN, im2col, leaky ReLU, Ridge-обновления
│   ├── photonic_hw.py         # квантование, статический дрейф, шум детекторов
│   ├── solvers.py             # LM-ΔY (CG) + Random Sub-chains
│   ├── de_solvers.py          # In-situ DE-ΔY, Pseudoinverse, Procrustes/MZI
│   ├── residual_solvers.py    # residual-shortcut вариант (forward-only проверка)
│   ├── baselines.py           # Off-chip Adam, QAT, DFA, Sliding Window, Forward-Forward
│   └── logging_utils.py
├── scripts/
│   ├── run_de_benchmark.py    # основной бенчмарк (6 методов × 4 режима × 3 сида)
│   ├── run_finetune_benchmark.py  # сравнение методов дообучения из Off-chip Adam
│   ├── run_residual_benchmark.py  # residual-эксперимент
│   ├── build_de_tables.py
│   ├── build_de_ablation.py
│   ├── plot_de_figures.py
│   └── run_gpu_experiment.py  # клиент GPU-воркера (без токенов в репозитории)
├── tests/
│   ├── test_de_solvers.py     # assert-тесты: антитетичность, ортогональность, forward-only
│   └── test_residual.py
├── results/
│   ├── de_benchmark/          # unified_summary.csv, unified_curves.csv, unified_tables.md, hyperparam_tuning.md
│   ├── finetune_benchmark/    # сравнительные таблицы методов дообучения
│   ├── residual_benchmark/    # результаты residual-эксперимента
│   └── figures/               # fig_de1_robustness.png, fig_de2_lm_vs_de.png, fig_de3_cost.png
├── paper/
│   ├── manuscript_de_v2.md    # статья в Markdown
│   ├── manuscript_de_v2.pdf   # PDF-версия (экспорт из Markdown/LaTeX)
│   ├── figures/
│   └── refs.bib
└── docs/
    ├── hybrid_fine_tuning_explained.md
    ├── publication_and_repo_guide.md
    └── artifact_provenance.md # команды запуска, версии JAX/CUDA, время, ссылки на логи
```

### Что важно сделать в GitHub

1. **Не коммитить секреты и мусор.** В `.gitignore` обязательно включить
   `.env` (токен GPU-воркера), `.cache/`, `.pydeps/`, `.jax_cache/`,
   `__pycache__/`, `*.pyc`, `results/**/response.zip`, локальные кэши датасетов.
   Токен `GPU_WORKER_TOKEN` передавать только через переменные окружения/Secrets.
2. **Разделить код и большие артефакты.** Сводные CSV, Markdown-таблицы и
   PNG-рисунки (300 DPI, несколько МБ) можно хранить в Git. Тяжёлые логи
   полных прогонов, `response.zip`, сырые кривые по всем батчам и веса
   сложить в **Zenodo / Figshare** и указать DOI в README и статье
   (раздел Data & Code Availability). Для больших файлов при необходимости
   использовать Git LFS.
3. **Зафиксировать окружение.** Указать версии `jax==0.6.2` (CUDA), версию
   CUDA/cuDNN, `numpy`, `matplotlib`, `tensorflow-cpu` (или `keras`), а также
   команды установки. Приложить `requirements.txt`/`pyproject.toml` и
   `Dockerfile` или `environment.yml` (по возможности).
4. **Автоматические тесты.** Добавить GitHub Actions workflow, запускающий на
   CPU `PYTHONPATH=. python3 tests/test_de_solvers.py` и `python3 -m py_compile`
   для скриптов; GPU-тесты оставить опциональными (self-hosted runner).
5. **Воспроизводимость.** В README привести точные команды запуска
   (`scripts/run_de_benchmark.py`, `scripts/build_de_tables.py`,
   `scripts/plot_de_figures.py`), список сидов `[42,123,777]`, параметры
   режимов и ссылки на CSV/Markdown-таблицы. Указать, что полный прогон
   выполнялся на NVIDIA RTX 2070, JAX 0.6.2/CUDA через внешний воркер.
6. **Лицензии и цитирование.** Код — MIT (или Apache-2.0), статья, таблицы и
   рисунки — CC-BY-4.0. Добавить `CITATION.cff` с авторами, названием,
   версией и DOI релиза. При публикации релиза на GitHub присвоить тег
   `v1.0.0` и подключить Zenodo GitHub integration для получения DOI.
7. **Безопасность и чистота истории.** Проверить `git log`/`git grep` на
   случайно попавшие токены и пути `/home/...`; при необходимости
   переписать историю или начать чистый репозиторий. В `README` явно
   отметить, что `.env` и токены не входят в репозиторий.
8. **Документация API.** Краткие docstring уже есть в `src/de_solvers.py` и
   `src/residual_solvers.py`; полезно добавить `docs/ARTIFACTS.md` с
   описанием каждого CSV (колонки, режимы, число сидов) и `docs/GPU_WORKER.md`
   с контрактом запуска (без токена).

## 2. Где публиковать статью

### 2.1. Препринт (первый шаг)

- **arXiv**: основная категория **cs.LG** (Machine Learning), кросс-лист
  **physics.optics** (или **eess.SP**). Это даёт быстрый публичный DOI/идентификатор,
  закрепляет приоритет и позволяет получить отзывы до подачи в журнал/конференцию.
  В arXiv-версии обязательно сохранить раздел **AI Assistance Disclosure** и
  **Data & Code Availability** со ссылкой на GitHub/Zenodo.
- Перед загрузкой проверить формат: заголовок/аннотация на английском,
  рисунки 300 DPI, таблицы `mean ± std`, явные ограничения (симулятор, малая
  архитектура, бюджет кандидатных проходов).

### 2.2. Конференции

- **NeurIPS / ICML / ICLR** (основной трек или workshop): если акцент на
  алгоритме обучения без обратного распространения и на сравнении
  DE-ΔY/LM-ΔY; для первой версии реалистичны профильные workshop'ы
  (NeurIPS «Machine Learning and the Physical Sciences», «Differentiable
  Everything», ICML workshops on scientific ML/optical computing).
- **CLEO / SPIE Photonics West / Optica Advanced Photonics Congress**:
  если акцент на фотонном чипе, MZI-ортогональных обновлениях и in-situ
  обучении; удобный формат для доклада и получения отзывов оптического
  сообщества.
- **IEEE Photonics Conference / ECOC**: прикладные аспекты фотонных
  вычислений и устойчивости к аппаратным неидеальностям.

### 2.3. Журналы

- **Optica** (Optica Publishing Group) — сильный профильный журнал для
  фотонных вычислений и in-situ обучения; подходит, если подчеркнуть
  MZI-совместимость ортогонального M-шага и фотонную физику. Требует
  убедительной новизны и, желательно, экспериментальной валидации или
  развёрнутого анализа масштабируемости.
- **Photonics Research** / **Light: Science & Applications** / **Nature
  Communications** / **Science Advances** — более высокий уровень; для
  симуляционного исследования с 3-слойной CNN потребуется существенно
  расширить эксперименты (реальный чип, более крупные сети, несколько
  аппаратных платформ) и теоретический анализ.
- **Optics Express** / **IEEE Photonics Journal** / **Journal of Lightwave
  Technology** — доступные и быстрые профильные журналы; хороший вариант
  для полной воспроизводимой версии с акцентом на архитектуру и симулятор.
- **Neural Networks** / **IEEE Transactions on Neural Networks and Learning
  Systems (TNNLS)** / **Journal of Machine Learning Research (JMLR)** —
  если позиционировать работу прежде всего как новый алгоритм обучения
  (forward-only evolutionary target search + ортогональные M-шаги), а не как
  фотонное устройство.
- **Physical Review Applied** / **npj Computational Materials** — вариант для
  междисциплинарной аудитории «физика + ML».
- Для российской публикации (при необходимости ВАК/РИНЦ): профильные
  журналы по оптике/фотонике и информатике (например, «Оптика и
  спектроскопия», «Квантовая электроника», «Известия вузов. Радиофизика»,
  «Нейрокомпьютеры: разработка, применение») — но их индексация и требования
  к английской версии/DOI могут быть ниже, чем у перечисленных выше
  международных площадок.

### 2.4. Рекомендуемая стратегия

1. Опубликовать препринт на arXiv (cs.LG + physics.optics) и выложить
   GitHub-репозиторий с тегом `v1.0.0` и Zenodo DOI.
2. Подать расширенную версию на профильный workshop/conference (NeurIPS
   workshop / CLEO) для получения обратной связи.
3. После доработки (экспериментальная валидация на фотонном чипе или
   масштабирование на более крупные сети/CIFAR-100, анализ энергии
   кандидатных проходов) подать в **Optica** или **Photonics Research**; при
   смещении акцента в алгоритмическую сторону — в **Neural Networks** / **TNNLS**.
4. Во всех версиях сохранять раздел **AI Assistance Disclosure**, ссылку на
   код/данные и честное обсуждение ограничений (симулятор, 3-слойная CNN,
   стоимость $K$ кандидатных проходов, отсутствие реального эксперимента).

### 2.5. Чек-лист перед подачей

- [ ] Все таблицы и рисунки воспроизводятся из CSV скриптами; числа
      проверены на соответствие `unified_summary.csv`.
- [ ] Указаны сиды `[42,123,777]`, `mean ± std`, число эпох, батч, режимы.
- [ ] Раздел AI Assistance Disclosure включён и согласован с политикой
      целевого журнала/конференции (Nature/Springer/IEEE/Elsevier/Optica
      требуют раскрытия использования ИИ; arXiv — рекомендуется).
- [ ] Код, тесты, лицензия, `CITATION.cff`, инструкция запуска и Zenodo DOI
      доступны по ссылке из статьи.
- [ ] Явно описаны ограничения: симуляционная модель чипа, малая архитектура,
      отсутствие реального фотонного эксперимента, бюджет кандидатных
      проходов, чувствительность Pseudoinverse на жёстком чипе.
- [ ] Проверены библиографические ссылки и отсутствие секретов/токенов в
      репозитории.
