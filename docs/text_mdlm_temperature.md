# Temperature pilot для confidence MDLM

Проверяем **T0.3 и T0.5**, сохраняя checkpoint, tokenizer, prompt, numerical
settings, confidence ranking, unmasking schedule, K32/64/128 и scorer.
На каждую новую температуру: **512 legacy dev вопросов ×3K ×est16/eval16**,
49152 outputs. Всего98304 новых outputs и ориентировочно **4–5 часов на H100**
по измерениям завершённогоT1 experiment. Роутер не обучается.

New1536 не используется для выбора температуры; official test не читается.
Оба новых sampler оцениваются на одних и тех же вопросах. Повторные rollout
внутри est/eval независимы. Streams разных температур также раздельны;
это не common-random-number coupling. Bootstrap парный по вопросам.

## Запуск на mlspace в tmux

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_mdlm_temperature_scan.sh
```

Скрипт использует прежний `outputs/text_backend_validation/venv/bin/python`.
Новые dependencies и pip install не нужны. GPU-запуск выполняет пользователь.
Результаты: `outputs/text_mdlm_temperature_scan`.
После прерывания повторить ту же команду: каждый дочерний collection использует
`--resume` и выполняет только незавершённые генерации/scoring.

Можно задать отдельный output первым аргументом скрипта. Для иного interpreter
есть `MDLM_PYTHON`, для другого per-temperature config — `MDLM_CONFIG`.
Default config: `configs/text_mdlm_temperature.yaml`.

## Что делает скрипт

1. На CPU проверяет наличие завершённых greedy и T1 controls, их SHA, IDs,
   checkpoint/tokenizer/upstream/attention identity и совпадение рецепта.
   Controls проверяются до запуска GPU, сохраняется `controls.json`.
2. Последовательно запускает T0.3, затемT0.5 в собственных каталогах. Для каждого:
   preflight длин, smoke, benchmark, seed probe, основной oracle collection.
3. Считает общий сравнительный отчёт и два графика из сохранённых таблиц.

В отличие от большого time-planned experiment, этот pilot фиксирует **S16**:
`min_rollouts=rollout_multiple=16` и upper est/eval16. Если benchmark не позволяет
уложитьS16 в per-temperature limit4h, запуск останавливается до main collection,
а не уменьшает точность только одного варианта. Это throughput estimate,
не гарантия wall-clock deadline.

## Семантика temperature

Пусть `log p` — исходные processed log probabilities frozen MDLM.
Предлагаемый token выбирается по

```
argmax_token(log p - T * log Exp(1))
```

то есть из `softmax(log p / T)` после исключения MASK.
ПриT1 сохранён прежний численный путь sampler. ПриT0.3/0.5 случайность меньше.
T0 в этом stochastic protocol не используется: greedy остаётся отдельным
детерминированным control.

**Confidence позиции — исходная log probability предложенного token.**
Температура меняет только token proposals. Confidence не вычисляется по
перенормированным probabilities распределенияT и не использует noisy scores.
Upstream sampler temperature остаётся1: масштабирование применяется ровно один
раз в нашем adapter. Prefix, committed tokens, квоты раскрытия, stable position
tie-break, отсутствие ранней EOS stop и measured NFE=K сохраняются.
Численная математика и частоты sampling проверяются на CPU.

## Контроли и анализ

- Greedy: сохранённые binary outcomes тех же512 вопросов из
  `outputs/text_mdlm_oracle_k256`; берутся только колонки32/64/128.
- T1: первые16 est и16 eval rollouts тех же вопросов из
  `outputs/text_mdlm_stochastic_oracle_k128`. Эти outputs не генерируются повторно.
  Для сопоставимости oracle estimates T1 также используютS16, а неS64.
- T0.3/T0.5: новые независимые est16/eval16 utility tables.

Сравниваются fixed-K accuracy и finite-est oracle при разных средних NFE.
Основные бюджеты48/64/80. Для каждого stochastic sampler считаются gains:

1. Над собственным independent.
2. Над **общим independent** среди всех sampler/K вариантов, включаяgreedy.

Для одинаковогоK общий baseline выбирает sampler с лучшим **средним est utility**;
после этого оптимизирует input-independent смесьK. Это точно учитывает возможность
выбирать разные samplers при разныхK без зависимости от конкретного вопроса.
Ничьи при выборе sampler разрешаются в пользуgreedy. Eval не выбирает baseline.

5000 paired bootstrap по вопросам, условно на est-selected oracle policies;
independent смеси в каждом повторе сопоставляются с actual mean NFE oracle.
Интервалы не включают всю неопределённость выбора policy/температуры и не являются
финальной оценкой выбранного метода на новых данных. Greedy retrospective
perfect-information oracle не смешивается с finite-est stochastic oracle.
Дорогой следующий experiment автоматически не запускается.

В output:

- `T0.3/`, `T0.5/`: complete resumable study, raw samples/scores, utility tables,
  policies, child reports, plots и logs.
- `controls.json`, `bootstrap_counts.npz`, `mean_utilities.npz`.
- `comparison.json`, **`report.md`**, `plots/comparison.png`, `plots/common_gain.png`.

Сравнение можно пересчитать на CPU без модели:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -m adaptive_text.mdlm_temperature_analysis \
  --config configs/text_mdlm_temperature.yaml \
  --output outputs/text_mdlm_temperature_scan
```

Для проверки controls без генерации и без анализа новых температур добавить
`--check-only`. Старые controls используются только для чтения.
