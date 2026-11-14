# DUO T0.1: oracle results, 2026-11-14

**В этом режиме есть устойчивый adaptive-allocation gap.** На dev2048,
K8/16/32/64, est128/eval128 средний gain по заранее выбранным B16/24/32/48
равен **+1.549 п.п.** с conditional95% CI **[1.452;1.724]**.
В exploratory sweep caps8…64 наибольший наблюдаемый gain — **+3.507 п.п. приB12**.
Рост относительно предыдущего T1 experiment нельзя целиком приписать температуре:
одновременно изменились сетка действий, est count и основные budget caps.

![DUO T0.1 oracle overview](assets/text_duo_t01_oracle_results/duo_t01_overview.png)

## Проверки и воспроизводимость

Study/pipeline complete, backlog0, pipeline errors0. Все32 768 shards и
2 097 152 outputs оценены. Измеренный NFE8/16/32/64; prefix violations и
remaining MASK0. Backend metadata подтверждают temperature0.1. С T1 совпадают
checkpoint SHA, tokenizer SHA, attention adapter и версии библиотек.
Речь о том же frozen TinyGSM DUO и том же GSM8K train-derived dev2048;
официальный test не используется.

Компактные результаты скачаны в `outputs/text_duo_t01_oracle`; utility hash
проверен. Большие raw generations/scores и collection manifest остались на
сервере. Исходные est128 results сохранены также в локальном архиве
`outputs/text_duo_t01_oracle/archives/est128_results_20261114.tar.gz` перед
возможным дальнейшим расширением labels.

Дополнительный CPU-анализ:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python \
  docs/analysis/analyze_duo_t01_oracle.py
```

Выход: `inspection/inspection.json`, `duo_t01_overview.png`,
`duo_temperature_comparison.png`. Скрипт использует только сохранённые таблицы,
проверяет hashes, совпадение question IDs/cohorts и backend controls, записывает
hashes inputs и собственного кода. Новых GPU-запусков не выполнялось.

## Fixed-K accuracy

| K | Legacy512, % | New1536, % | Combined2048, % |
|---|---:|---:|---:|
| 8 | 16.371 | 15.715 | **15.879** |
| 16 | 26.729 | 26.028 | **26.204** |
| 32 | 33.089 | 32.614 | **32.732** |
| 64 | 36.211 | 35.914 | **35.988** |

Combined95% question-bootstrap CI: K8 [14.973;16.780], K16 [25.064;27.337],
K32 [31.437;34.042], K64 [34.642;37.364] процентов.
Приросты8→16 /16→32 /32→64 равны **10.325 /6.529 /3.256 п.п.**
Снижение температуры резко улучшает absolute accuracy: на общих K32/K64
у T1 было14.893/17.525%, а у T0.1 —32.732/35.988%.

## Oracle versus independent

Independent выбирает по est оптимальную общую смесь четырёх K. Oracle выбирает
по est128 распределение K для каждого вопроса при mean NFE≤B. Качество обеих
policies оценивается по независимому eval128. В следующих строках actual mean
NFE обеих policies совпадает с B с точностью solver.

| B | Independent, % | Oracle, % | Gain, п.п. | 95% CI gain | Relative accuracy gain, % |
|---|---:|---:|---:|---|---:|
| 12, exploratory | 21.041 | 24.548 | **3.507** | [3.361;3.649] | 16.67 |
| 16 | 26.204 | 28.199 | **1.996** | [1.855;2.306] | 7.62 |
| 24 | 29.468 | 31.824 | **2.356** | [2.178;2.528] | 7.99 |
| 32 | 32.732 | 33.531 | **0.799** | [0.664;1.086] | 2.44 |
| 48 | 34.360 | 35.408 | **1.048** | [0.923;1.171] | 3.05 |

B12 выделен после просмотра полной кривой; это не заранее заданный primary cap.
Основная сводная метрика усредняет только B16/24/32/48.

Средний primary gain по когортам:

| Cohort | Gain п.п. | 95% CI |
|---|---:|---|
| Legacy512 | 1.458 | [1.270;1.785] |
| New1536 | 1.575 | [1.462;1.771] |
| Combined2048 | **1.549** | **[1.452;1.724]** |

Для каждой когорты oracle оптимизируется на её est. Это оценка oracle headroom
на данной когорте, а не обобщения обученного router на новые вопросы.
Интервалы — paired bootstrap по вопросам,5000 repeats, conditional на
est-selected policies; independent в каждом bootstrap rematched к фактическому
расходу oracle по фиксированным est means. Они не являются CI для неизвестного
perfect-information ceiling и не полностью учитывают неопределённость выбора
policy по est.

## Где сигнал для роутинга

Для combined корреляции независимо оценённых разностей est128 versus eval128:

| Переход | Corr(est difference, eval difference) |
|---|---:|
| 8→16 | **0.827** |
| 16→32 | **0.624** |
| 32→64 | **0.302** |

Наиболее надёжные marginal labels — в нижней части сетки. Увеличение compute
32→64 тоже улучшает среднюю accuracy, но вопрос-специфичная оценка прироста
заметно шумнее. Наличие среднего fixed-K улучшения само по себе не гарантирует
большого adaptive gap.

Пример B16: oracle распределяет K8/K16/K32/K64 примерно как
43.55% /34.77% /21.63% /0.05%. При B24 —30.66% /21.53% /39.04% /8.76%.
Таким образом, даже на небольшом среднем бюджете он иногда выбирает K32/64,
компенсируя это дешёвыми K8 на других вопросах.

## Сопоставление температур на общей сетке

Прямой вывод «gain вырос с0.214 до1.549 только из-за температуры» некорректен:
старый experiment использовал K32/64/128, est64 и caps48/64/80.
Проверен дополнительный controlled subset: только **K32/64, est64/eval128**,
одинаковые IDs, одинаковые sampling backend/numerical settings кроме T,
независимые RNG streams. Каждая policy оценена на собственном независимом eval.

При B48 обе policies реально расходуют48NFE:
T1 даёт **+0.456 п.п.**, T0.1 — **+0.678 п.п.**; парный bootstrap интервал
разницы gain равен[0.078;0.364] п.п., conditional на policies.
При B40 разница менее уверенная. При cap56 policies насыщаются раньше и actual
mean NFE различаются, поэтому этот cap не используется как прямое сравнение
при одинаковой фактической стоимости.

Снижение T повышает accuracy очень сильно, а прирост **adaptive gain на общей
верхней части сетки** умереннее. Большая новая разница headroom связана также
с добавлением дешёвых действий8/16 и более точными labels.

![Temperature comparison and common-grid control](assets/text_duo_t01_oracle_results/duo_temperature_comparison.png)

## Est128: достаточно ли

Наличие gap уже ясно; точная величина finite-est oracle ещё не вышла на плато.
Средний gain на четырёх primary caps для вложенных est subsets:

| Est | Mean gain, п.п. |
|---|---:|
| 16 | 0.519 |
| 32 | 0.987 |
| 64 | 1.286 |
| 128 | **1.549** |

Последнее удвоение даёт ещё0.264п.п., около20.5% относительно S64 approximation.
При малых est некоторые policies не тратят весь cap; gain сопоставляется с
independent по actual cost, поэтому curves при одном nominal cap не всегда
имеют одинаковую фактическую стоимость между разными S.

Выполнена exploratory rollout-block cross-fit диагностика **без новых данных**:
на каждой question/K все256 имеющихся draws разделены на четыре блока64.
Один блок служит evaluation, labels берутся из1/2/3 других блоков. Оценки
усредняются по допустимым сочетаниям; ни одна policy не использует свои eval
draws для выбора действий. Shared question bootstrap учитывает, что folds
содержат те же вопросы и перекрывающиеся selection pools.

| Selection labels | Mean gain, п.п. |
|---|---:|
| S64 | 1.263 [1.187;1.414] |
| S128 | 1.504 [1.429;1.655] |
| S192 | 1.630 [1.553;1.782] |

При S128/S192 фактические расходы практически одинаковы на primary caps.
Дополнительный прирост есть, с убывающей отдачей. Это диагностическое
переиспользование данных, не новая независимая репликация; основной результат
est128/eval128 остаётся отдельным.

На большом cap finite-est проблема сохраняется: q при cap64 тратит48.85NFE и
получает35.425%, ниже fixed-K64 с35.988%. Поэтому текущую approximation нельзя
называть истинным ceiling; увеличение S и/или регуляризация policy потенциально
могут её улучшить.

## Compute-for-accuracy

Descriptive inverse envelope даёт максимум около **24.9% NFE savings**
(NFE ratio1.332). Около accuracy30% independent требует25.2mean NFE,
oracle/fixed-policy envelope —19.0, savings24.7%. Около accuracy35% —54.1
против42.4, savings21.7%.

Это интерполяция по eval outcomes сохранённых policies и fixed-K точек,
без гарантии выбора той же policy на новых данных или CI для savings.
NFE ratio не является измеренным ускорением latency. Будущий router должен
отдельно продемонстрировать, какую часть headroom он переносит на новые вопросы.

## Практический вывод и продолжение

Эта пара model+sampler уже обосновывает переход к router: gap воспроизводится
по когортам и особенно заметен на небольшом среднем compute. Перед большой
генерацией train labels имеет смысл досчитать ещё128 est для dev, как
предусмотрено заранее, и зафиксировать более точный oracle/reference.
Eval128 пока достаточно для обнаруженного эффекта.

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_duo_t01_oracle.sh outputs/text_duo_t01_oracle --extend-est-to 256
```

Конфиг не менять: base остаётся est128; explicit extension добавит только
**1 048 576 est outputs**, сохранив прежние est128, все eval128 и их seeds/jobs.
Ориентир~3.6часа GPU генерации на4H100; с scoring и проверкой старых shards —
примерно5–6часов, с зависимостью от NFS. Жёсткого лимита нет.
В стартовом логе выводится **общий целевой объём** после расширения;
это не число повторно генерируемых outputs. GPU-запуск пользователь выполняет сам.

Основной сбор+scoring+analysis завершились за9ч32мин (без предварительных
smoke/screen/benchmarks), средний темп61.0 outputs/s. Фикс local scorer runtime
работал; backlog в конце0. Snapshot этого S128 результата архивирован локально.
