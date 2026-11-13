# DUO ancestral: Phase 0, результаты 2026-11-13

Для DUO ancestral при **температуре1** на K32/64/128 обнаружен небольшой
положительный finite-est oracle gap.
Для combined dev2048 средний gain на B48/64/80 — **+0.214 п.п.**,
условный95% paired question-bootstrap CI **[+0.113; +0.330] п.п.**
Самый убедительный из трёх основных operating points — B48: +0.410 п.п.
Это существенно меньше результата MDLM с categorical confidence T1 на тех же
вопросах и с теми же est64/eval128: **+10.043 п.п.** [9.632;10.517].
Меняются одновременно checkpoint и sampler; разницу нельзя приписать только
архитектуре модели.

![DUO versus MDLM, same IDs and rollout counts](assets/text_duo_oracle_results/duo_vs_mdlm.png)

## Проверка запуска и данных

`outputs/text_duo_oracle/study.json`: complete.
`oracle/pipeline.json`: complete, ошибок pipeline нет, backlog0.
Все18 432 shards и1 179 648 outputs оценены. Dev2048 = legacy512 + new1536;
K32/64/128; независимые est64 и eval128 на каждой ячейке question/K.
Официальный GSM8K test не используется. Измеренная стоимость равна32/64/128
forwards; prefix violations и remaining MASK —0.

Checkpoint: `jdeschena/s-flm/tinygsm/duo.ckpt`, revision
`3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9`, SHA-256
`b068484958c5e31d95ecd2717aa65a98782749acccfd5f00cee46015d9679f8f`.
Backend metadata подтверждают DUO_BASE, uniform diffusion, time conditioning,
mean parameterization, ancestral/full steps, T1, top-p1, float64 sampling.
Используются прежние tokenizer/prompt/scorer, strict loading и EMA.

Utility table скачана и сверена с сохранённым SHA-256. Таблицы, policies,
bootstrap draws/counts и все готовые графики лежат локально в
`outputs/text_duo_oracle/`; большие raw samples/scores и collection manifest
остались на сервере.

## Fixed-K accuracy

Значения — eval128 accuracy (%); интервалы — bootstrap по вопросам.

| Cohort | K32 | K64 | K128 |
|---|---:|---:|---:|
| Legacy512 | 15.184 | 18.011 | 19.467 |
| New1536 | 14.796 | 17.362 | 18.959 |
| Combined2048 | **14.893** | **17.525** | **19.086** |

Для combined интервалы по отдельным fixed-K: [14.123;15.679],
[16.666;18.393], [18.177;20.001] процентов. Улучшения средних accuracy:
32→64 **+2.631 п.п.**, 64→128 **+1.561 п.п.**
У MDLM confidence T1 на matched eval128 эти улучшения составляют +14.165 и
+12.630 п.п. соответственно.

## Oracle при одинаковом фактическом mean NFE

Policy выбирается по est, качество оценивается по независимому eval на тех же
вопросах. Independent — оптимальная общая для всех вопросов смесь тех же K,
выбранная по est. В таблице actual mean NFE oracle и independent совпадают
с B с точностью численного solver.

| B | Independent accuracy % | Oracle accuracy % | Gain п.п. | 95% CI gain п.п. | Relative accuracy gain % |
|---|---:|---:|---:|---|---:|
| 48 | 16.209 | 16.619 | **+0.410** | [0.304;0.517] | 2.53 |
| 64 | 17.525 | 17.591 | **+0.066** | [-0.065;0.234] | 0.38 |
| 80 | 17.915 | 18.081 | **+0.166** | [0.037;0.297] | 0.93 |

Средний gain по трём caps: legacy +0.058 п.п. [-0.168;0.307],
new +0.269 [0.152;0.398], combined +0.214 [0.113;0.330].
Для каждой когорты oracle оптимизируется по её est; эти результаты не являются
оценкой обобщения обученного router на новых вопросах.

Oracle allocation [K32,K64,K128] для combined:
B48 [64.89%,27.66%,7.45%], B64 [43.39%,34.91%,21.70%],
B80 [28.52%,32.23%,39.26%].

Все интервалы условны на est-selected policies. Они не включают всю
неопределённость выбора policy по шумным labels и не являются CI для
неизвестного true oracle headroom.

## Почему результат слабее и почему est64 не является ceiling

Абсолютные utilities DUO хорошо согласуются между est и eval: корреляции
0.963/0.969/0.971 для трёх K. Однако согласованность разностей намного хуже:

| Model + sampler | Corr est/eval Δ32→64 | Corr est/eval Δ64→128 |
|---|---:|---:|
| DUO ancestral | **0.181** | **0.107** |
| MDLM confidence T1 | 0.954 | 0.950 |

Средняя оценённая Monte Carlo standard error разности для **отдельного
вопроса** при est64 —4.76 и5.03 п.п. у DUO. Это не standard error среднего
по2048 вопросам. Средний эффект от дополнительного compute есть, но выбор
того, какому вопросу его назначить, сильно зашумлён. Корреляция самих utilities
может быть высокой за счёт общей сложности вопроса и не означает столь же
надёжную оценку marginal utility.

![Agreement of independently estimated marginal utilities](assets/text_duo_oracle_results/utility_gain_reliability.png)

Особенно показателен большой cap: начиная примерно сB84 est-selected oracle
насыщается на mean NFE81.5 и eval accuracy18.129%. FixedK128 достигает19.086%.
При этом matched-cost gain относительно independent с cap81.5 остаётся +0.178
п.п. Здесь нет противоречия: cost caps отличаются от фактического расхода,
а finite-est oracle выбирает по шумным вероятностям и может уступить доступной
fixed policy при большом разрешённом cap. Это **не perfect-information ceiling**,
и результат +0.214 п.п. не ограничивает сверху возможный gain хорошего router.

## Устойчивость к количеству est

Main est-size sensitivity пока не показывает убедительного плато. Например,
для B64 gain на est16/32/64: -0.358/-0.163/+0.066 п.п.; для B80:
-0.262/-0.079/+0.166 п.п. Это вложенные подвыборки одного est pool,
а не независимые повторы эксперимента. При малых est некоторые policies
не расходуют весь cap; сравнение всегда сопоставлено по actual mean NFE.

![Est sensitivity](assets/text_duo_oracle_results/est_stability.png)

Дополнительно **без новых генераций** выполнена exploratory cross-fit
диагностика. На каждой question/K имеющиеся192 rollout разделены на три
непересекающихся блока64: исходный est и две половины eval. Один блок служит
оценкой, оставшиеся дают labels S64 либо S128. Для S64 по двум доступным
блокам отдельно строятся policies и усредняются оценки их качества; S128
использует объединение двух блоков. Каждый rollout pool внутри отдельной
policy остаётся независимым от её evaluation pool.

| Selection labels | Gain B48, п.п. | B64 | B80 | Средний gain, п.п. |
|---|---:|---:|---:|---:|
| S64 | 0.416 | -0.009 | 0.105 | **0.171** [0.094;0.262] |
| S128 | 0.523 | 0.111 | 0.265 | **0.299** [0.203;0.410] |

Увеличение labels помогает, но на этих данных эффект остаётся порядка десятых
п.п. Это не новая независимая репликация: folds используют те же вопросы и
rollouts, общие bootstrap weights учитывают зависимость оценок по вопросам.
Интервалы по-прежнему conditional на получившиеся policies.
Основной заранее заданный результат est64/eval128 не заменён этой диагностикой.

## Compute-for-accuracy

Descriptive eval envelope, допускающий смеси finite-est oracle и fixed-K
policies, даёт до11.8% NFE savings относительно independent. Около accuracy17%
оценка savings7.7%, около18% —9.4%; около19% выигрыш почти исчезает.
Это интерполяция по eval, без CI или гарантии выбора policy на новых данных;
NFE ratio не является измеренным ускорением latency.

## Scoring и следующий шаг

После перехода на локальный runtime последний процесс завершил465 536 новых
оценок примерно за1ч51мин, включая подготовку и итоговый анализ: около69.8
ответов/с в среднем против~17 до фикса. Готовые scores переиспользованы;
политика изоляции и scorer ID сохранились.

Статусы всех outputs: correct202820, wrong_answer589672,
execution_error379110, invalid_code7008, timeout712, missing_function326.
Проверенные вручную execution_error примеры содержат ошибки сгенерированного
кода (в частности, обращения к неопределённым переменным); это не диагностика
всех379110 случаев, но явного инфраструктурного отказа в них нет.

После проверки литературы приоритет следующего screen уточнён: сначала
сравнить температуры1/0.3/0.1 при K32/64/128 на legacy-dev subset с независимыми
rollouts. Опубликованные результаты DUO показывают большой эффект понижения
температуры. K16/256/512 остаются дополнительной проверкой диапазона, но рост
K при T1 сам по себе может дать мало. Более высокая fixed accuracy не
гарантирует большего oracle gap; его нужно измерять отдельно для каждого
recipe. После screen решать, увеличивать ли est и переходить ли к router.
Новые GPU запуски в рамках этого анализа не выполнялись.

## Воспроизводимость

Основной отчёт и графики: `outputs/text_duo_oracle/oracle/report.md`,
`plots/{legacy,new,combined}/k128/`. Дополнительное сравнение строится на
одних IDs и строго matched est64/eval128 для обоих model+sampler:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python \
  docs/analysis/analyze_duo_oracle.py
```

Выход: `outputs/text_duo_oracle/inspection/comparison.json`,
`duo_vs_mdlm.png`, `utility_gain_reliability.png`. Script проверяет hashes
utility tables, одинаковые IDs/costs/cohorts, исходный est MDLM, цель и стоимость
сохранённых policies. Policy не перевыбирается по eval; MDLM policies,
изначально оценённые на eval64, повторно оцениваются на сохранённом eval128.
В JSON записаны hashes inputs, script и описание bootstrap.


## Сопоставление с публикациями (проверено 2026-11-13)

Наш checkpoint — TinyGSM baseline из [релиза S-FLM](https://huggingface.co/jdeschena/s-flm),
250k training steps. В [S-FLM, Table2 и AppendixC.7](https://arxiv.org/html/2605.11125v4)
DUO имеет17.2% при1024NFE,T1; приT0.1 достигает примерно36%.
[RePlaid, Table12](https://arxiv.org/html/2605.18530) переоценивает официальные
TinyGSM checkpoints: DUO18.6% без temperature scaling и37.2% приlogit
температуре0.1,1024steps.

[Spherical Brownian Diffusion, Tables14/36](https://arxiv.org/html/2610.35101)
публикует для DUO T1 accuracy13.87/16.60/15.39% при32/64/128NFE и18.95% при1024.
Это single-run результаты на1319 GSM8K **test** questions. У нас dev2048 из
GSM8K **train**, eval128 усредняется для оценки single-attempt success rate.
Поэтому наши14.89/17.52/19.09% согласуются по масштабу сT1, но не являются
точной репликацией. Разрыв на128NFE составляет3.70п.п.; объяснение только
случайностью без matched-question проверки не установлено. Official test
остаётся закрытым для текущих exploratory экспериментов.

Эти публикации не дают оценки нашего question-adaptive oracle gain.
Слабый gap наT1 нельзя переносить наT0.1 без нового oracle experiment.
