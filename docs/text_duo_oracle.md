# DUO: точный stochastic oracle

Запуск на `mlspace4` из корня проекта:

```bash
bash scripts/run_duo_oracle.sh
```

Скрипт использует существующий backend venv, четыре видимых GPU (`0,1,2,3`),
по одной модели на GPU и 32 параллельных CPU scorer. Дополнительных установок нет.
Для другого интерпретатора можно задать `MDLM_PYTHON`; для числа scorer —
`MDLM_SCORING_WORKERS`. GPU-запуск выполняет пользователь.

Зафиксирован `jdeschena/s-flm/tinygsm/duo.ckpt`, revision
`3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9`; SHA-256 и размер лежат в
`docs/assets/duo_tinygsm_checkpoint.json`. Недостающие веса скачиваются атомарно,
существующие проверяются и не перезаписываются при несовпадении checksum.
Upstream checkout и библиотеки не изменяются.

Используется официальный DUO ancestral sampler: uniform diffusion,
time conditioning, mean parameterization, EMA, strict loading, context512,
T=1, top-p=1, float64 categorical sampling. Начальное состояние suffix —
uniform noise, а не MASK. Prefix, tokenizer и scorer те же, что раньше.
Hook backbone проверяет фактический NFE против upstream metadata.
В этой версии upstream ancestral делает ровно K forwards, включая финальный
переход к чистому состоянию. Отдельного K+1 denoise нет.

## Последовательность

1. Импорт защищённого frozen snapshot без переразбиения. Проверка train/dev/
   calibration и порядка legacy512 + new1536. Официальный test не читается.
2. Проверка/загрузка checkpoint; CPU tokenizer preflight на dev2048.
3. Smoke: 32 legacy-dev вопроса, K32/64/128, est1/eval1.
4. Screen: 128 legacy-dev вопросов, K16/32/64/128, est4/eval4.
   Accuracy и scoring statuses сохраняются в `screen/summary.json`.
   Сетка основного эксперимента по результатам screen автоматически не меняется.
5. Benchmark на одной GPU: batch32/64/128, warmup1 + 3 измерения для каждого K.
   Рекомендация сохраняется; collection batch остаётся 64. Если batch64 не
   проходит или NFE не совпадает с K, основной сбор не начинается.
6. Основной сбор: **dev2048 × K32/64/128 × (est64 + eval128)** =
   **1 179 648 новых ответов**. Независимые seeds для est/eval; фиксированные
   batch jobs, распределённые по четырём GPU без изменения RNG-потоков.
   Scoring Landlock/seccomp идёт параллельно генерации.
7. Oracle/independent выбираются по est, оцениваются по независимому eval
   на тех же вопросах. Caps32…128 шаг4, bootstrap5000 по вопросам, seed6101,
   отдельные отчёты legacy/new/combined, анализ устойчивости по est.

Ориентир по прежней скорости MDLM — около 11.2 часа основного GPU-сбора на
4 H100. Это **не измерение DUO**. DUO может быть медленнее: uniform ancestral
обновляет все позиции. Прогноз по реальному benchmark появится в
`outputs/text_duo_oracle/main_plan.json` до основного сбора. Это прогноз,
не ограничение wall time; автоматического сокращения est/eval или таймера нет.
Screen, benchmark, scoring и анализ добавляют время.

## Продолжение и восстановление отчёта

Та же команда продолжает прерванный запуск; завершённые shards и scores не
считаются заново. Изменение конфигурации/кода, определяющих эксперимент,
при resume отклоняется. Для другого исследования нужен другой output.
Старые MDLM/IDLM outputs не меняются и не используются как DUO labels.

Только CPU-проверка настроек и manifest (без скачивания/загрузки модели):

```bash
bash scripts/run_duo_oracle.sh outputs/text_duo_oracle --check-only
```

Восстановление таблиц, policies и графиков без модели:

```bash
bash scripts/run_duo_oracle.sh outputs/text_duo_oracle --analyze-only
```

Основные результаты: `oracle/report.md`, `oracle/analysis.json`,
`oracle/utility_table.npz`, `oracle/policies.npz`,
`oracle/plots/{legacy,new,combined}/k128/`.
Кривые: accuracy–NFE, gain, compute-for-accuracy/savings, allocations,
устойчивость к числу est. Обратные кривые описательные; NFE ratio не является
измеренным ускорением latency. Bootstrap условен на est-selected policies.
Router и train-генерации в этот запуск не входят.
