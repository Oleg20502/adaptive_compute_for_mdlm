# Фаза 1: обучаемый prompt-only router

Первая реализация исследует предсказуемость oracle gap из
[разбора Фазы 0](text_oracle_results.md). DLM, K={32,64,128}, sampler и
Landlock/seccomp scorer сохраняются. Official test автоматически не читается.

## Запуск на сервере

После обновления основного checkout запускать **из корня проекта**, используя
актуальный `src`, а не старую копию пакета в `outputs/text_backend_validation`.
Существующая conda-среда и upstream не изменяются. Проверенные read-only
версии в подготовленном venv: Torch 2.11.0, Transformers 4.57.6,
scikit-learn 1.8.0; зависимости устанавливать автоматически не требуется.
Первый feature-stage скачает pinned E5 checkpoint в обычный Hugging Face cache.

Сначала технический H100 smoke (оба настоящих encoder, 32 train-вопроса,
2 rollout/K и короткий routed benchmark на 32 dev-вопросах):

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm

PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-study \
  --config configs/text_router_h100_smoke.yaml \
  --source-root outputs/text_pilot \
  --output outputs/text_router_h100_smoke \
  --resume
```

`--source-root` должен указывать на завершённую коллекцию Фазы 0 с исходными
`samples/`, `scores/` и manifests. Нужны как минимум est=256/eval=128;
при большем числе используются первые 256/128. Если коллекция находится
в другом каталоге, изменить только этот аргумент. Source во время чтения
не должен иметь активного writer; его файлы pipeline не изменяет.

Основной запуск в tmux:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-study \
  --config configs/text_router_study.yaml \
  --source-root outputs/text_pilot \
  --output outputs/text_router_study \
  --resume
```

Это **2048 × 64 × 3 = 393216 новых обучающих генераций**. По прежним
измерениям чистая генерация ~13 часов; для overlapping generation/scoring
планировать 15–18 часов на разметку, затем feature/head/report/runtime стадии.
Время совместной нагрузки CPU/GPU пока является экстраполяцией. Smoke проверяет
совместимость, но не воспроизводит научный масштаб. Самостоятельный полный
H100-прогон при реализации не выполнялся.

## Стадии и управление

Общие параметры: `--config`, `--source-root`, `--output`, повторяемый
`--set key=value`, `--resume`. Эквивалентный установленный entrypoint —
`mdlm-text`; установка только проекта:
`python -m pip install --no-deps --no-build-isolation -e .`.
Optional extra `text-router` описывает зависимости, но устанавливать его
поверх существующего CUDA stack без необходимости не нужно.

Составная команда выполняет:

1. **Preflight/source snapshot.** Проверяет source hashes, frozen backend,
   manifests, отсутствие пересечений train/dev/calibration и заданную precision
   dev reference. Копирует числовую dev-таблицу и вопросы в новый study output.
2. **Features.** Заранее проверяет оба encoder и длины, чтобы не обнаружить
   проблему после многогочасовой разметки. Кэширует train/dev/calibration
   embeddings. В feature-worker requests нет gold или correctness.
3. **Labels.** Новый streaming producer/consumer из `cc0c0f5`: один persistent
   GPU worker, четыре ограниченных CPU scorer, атомарные shards, lock и resume.
   Train использует только `est=64`, `eval=0`; oracle analysis для него не нужен.
4. **Training.** Обучает матрицу голов и baselines на вложенных N/S.
5. **Calibration.** Подбирает lambda и смеси policies по predictions на
   calibration-вопросах; gold calibration не нужен.
6. **Analysis.** Вычисляет paired quality/NFE, learning curves, oracle recovery,
   descriptive inverse frontier и выбирает development configuration.
7. **Actual routed benchmark.** Recompute embeddings, routing, группировка K,
   генерация и восстановление порядка; никакого feature-cache в измерении.

Каждую стадию можно запустить отдельно, заменив `run-router-study` на:

- `cache-router-features`
- `collect-router-labels`
- `train-router`
- `calibrate-router`
- `analyze-router`
- `benchmark-routed`

Все сохраняют общий study output. Для `collect-router-labels` при повторном
запуске нужен `--resume`. Составная команда сама проверяет завершённые stages,
валидирует их hashes и переиспользует готовые файлы. Незавершённая head при
прерывании обучается заново; законченные heads сохраняются. При несовместимом
feature recipe/source использовать новый output, не удалять старые результаты.

Состояния: `study.json`, для разметки — `labels/pipeline.json` и
`labels/worker.log`. Ошибка scorer не вызывает исполнения кода вне sandbox.
Параллельный и sequential режимы переключаются `pipeline.parallel_scoring`.

## Конфиг первого исследования

Основные ручки находятся в `router.*`:

| Параметр | Default | Назначение |
|---|---|---|
| `questions`, `rollouts` | 2048, 64 | Максимальная train-таблица |
| `train_sizes` | [512,1024,2048] | Вложенные подвыборки вопросов |
| `sample_sizes` | [8,16,32,64] | Первые S rollout каждой ячейки |
| `dev_est`, `dev_eval` | 256, 128 | Зафиксированный reference Фазы 0 |
| `encoders` | [e5,dlm] | Два frozen представления |
| `heads` | [linear,mlp] | Общие utility predictors |
| `seeds` | [7101,7102,7103] | Training replicates |
| `primary_budgets` | [48,64,80] | Предварительно выбранные точки |
| `budgets` | 32…128, step 4 | Полные frontier plots |
| `gain_alphas` | [1,10] | Дополнительные MLP ablations на полном N/S |
| `device`, `python` | cuda, backend Python | Training/E5 device и worker interpreter |
| `epochs`, `patience` | 200, 20 | Максимум и early stopping |
| `learning_rate`, `weight_decay` | .001, .001 | AdamW neural heads; L2 baselines |
| `batch_size`, `hidden_size`, `dropout` | 128,128,.1 | Neural training/head |
| `bootstrap`, `bootstrap_seed` | 5000,9143 | Paired question bootstrap |
| `benchmark` | true | Выполнять runtime stage составной команды |
| `runtime_seed` | 7101 | Заранее выбранный runtime replicate |
| `benchmark_questions` | 512 | Число dev-вопросов runtime workload |
| `benchmark_repeats`, `benchmark_warmup` | 3,1 | Повторные измерения и прогрев |

`generation.batch_size=64` и `scoring.workers=4` сохранены из Фазы 0.
`sampling.est/eval` в конфиге не определяют размер router train:
`collect-router-labels` формирует его из `router.rollouts`, с нулевым eval.

Расширение таблицы на тех же вопросах возможно через `--resume`, например:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-study \
  --config configs/text_router_study.yaml --source-root outputs/text_pilot \
  --output outputs/text_router_study --resume \
  --set router.rollouts=128 --set 'router.sample_sizes=[8,16,32,64,128]'
```

Старые labels и головы для прежних N/S сохраняются. Изменение списка голов
не требует повторной генерации/feature extraction. Изменение sampler, весов,
batch size либо feature implementation требует отдельной совместимой
коллекции/study; оно не смешивается молча с прежними артефактами.

## Модели и честное сравнение

- Числовые признаки: log1p длины в символах/словах, counts числовых выражений
  и арифметических символов; стандартизация только по train subset.
- TF-IDF word ngrams 1–2, min_df=2, max_features=50000, sublinear TF.
  Vocabulary/IDF только по train subset, сохраняются без pickle.
- E5: `intfloat/e5-small-v2`, revision
  `ffb93f3bd4047442299a41ebb6fa998a38507c52`, `query: ` prefix,
  mean pooling с attention mask, L2 normalization. Превышение 512 токенов
  вызывает preflight error вместо скрытой обрезки.
- DLM: тот же EMA checkpoint, question prefix + полностью masked solution,
  ровно один forward. Question-only pooling последнего нормализованного hidden
  перед vocabulary projection, L2 normalization. Никакого gold/готового решения.
- Linear head либо LayerNorm → Linear(d,128) → GELU → Dropout(.1) → Linear(128,3).
  Три независимых sigmoid, без softmax или ограничения монотонности K.
- Основной loss: count-based binomial NLL, нормированный на trials. Gain-loss
  ablation добавляет MSE трёх попарных utility differences. Early stopping
  использует **только dev-est**, не dev-eval, по основному binomial NLL.
- Difficulty baseline: cross-fitted линейный predictor P(correct|K_min),
  затем три logits как квадратичные функции одного scalar. OOF folds=5.

Конфигурация encoder/head/loss выбирается на полном N=2048/S=64 по среднему
matched-NFE gain на B=48/64/80, усреднённому по training seeds. Baselines тоже
могут выиграть — это научный результат. Для runtime берётся seed=7101,
а не лучший seed и не скрытый ensemble.

Calibration lambda задаёт средний cap, не per-request hard limit. На новых
вопросах показывается фактический cost и отклонение от target: calibration
не гарантирует точного среднего на другом наборе. Для DLM features добавлен
1 NFE; calibration оставляет для генерации B−1. Cap ниже минимальной полной
стоимости помечается недостижимым. E5/TF-IDF/CPU overhead измеряется latency,
а не произвольным эквивалентом NFE.

Independent на dev строится по сохранённому dev-est под фактический cost
каждой router policy; dev-eval не используется для подбора смеси. Oracle
строится по dev-est=256. Общий dev-eval=128 используется для всех policies.
CI — paired bootstrap вопросов conditional on fixed heads/policies, training
seed variability показывается отдельно; primary budgets имеют simultaneous
band. Oracle recovery не ограничивается интервалом 0–100%, при неустойчивом
знаменателе не интерпретируется. Compute-for-accuracy — descriptive envelope.
Всё это development, а не финальное подтверждение на official test.

Runtime benchmark загружает модели до измерения, прогревает encoder и все K,
затем считает полное время feature/head/routing/bucketing/generation/decoding.
Disk writes и scoring исключены. Планирование baseline использует только
стоимость выбранных действий и dev-est utility; actual NFE обеих policies
сохраняется, целочисленное округление независимых counts может дать небольшую
разницу. Embeddings в каждом измерении пересчитываются. Полностью завершённый
benchmark на resume не повторяет загрузку модели и warmup.

## Артефакты и отдельный inference

`source.json`, `questions.json`, `dev.npz` — read-only source snapshot и его
provenance; `labels/` — новые raw samples, scores и verified labels;
`features/` — embeddings/IDs/version metadata; `models/<run_id>/` — веса,
training trace, predictions, calibrated policies и individual analysis.

Основные результаты: `report.md`, `analysis.json`, `frontiers.csv`,
`selected_policy.json`, `benchmark.json`, `plots/`. Графики включают frontier,
learning curves по N/S, gain/allocations, ranking marginal gains и inverse
compute frontier. Ничего не требуется повторно генерировать для анализа.

Для новых вопросов подготовить JSONL только с `question` и необязательным
`id`/`example_id`, затем:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text sample-routed \
  --policy outputs/text_router_study/selected_policy.json \
  --input questions.jsonl --budget 64 --output outputs/text_routed_new
```

Frozen bundle содержит конфиг worker, hashes checkpoint и policy, preprocessing
и lambda. На каждом вопросе вычисляются признаки, выбирается ровно один K,
генерируется одно решение. Выходы: `samples.jsonl`, `metrics.json`.
Generated Python здесь не исполняется. Output должен быть новым каталогом.

## CPU smoke на ноутбуке

```bash
conda run -n llm env PYTHONPATH=src python -m adaptive_text run-oracle-study \
  --config configs/text_router_smoke.yaml --output outputs/text_router_smoke_source --resume

conda run -n llm env PYTHONPATH=src python -m adaptive_text run-router-study \
  --config configs/text_router_smoke.yaml --source-root outputs/text_router_smoke_source \
  --output outputs/text_router_smoke --resume

conda run -n llm python -m pytest -q
```

CPU smoke использует mock backend/features/scorer; результат не является
научной оценкой. Настоящие E5/DLM рецепты также покрыты tiny CPU fixtures,
но CUDA/checkpoint/kernel совместимость проверяется отдельным H100 smoke.
