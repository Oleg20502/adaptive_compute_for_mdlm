# Параллельный скоринг и число CPU

Landlock scorer уже работает в отдельных процессах. ThreadPoolExecutor —
диспетчер: каждый активный поток запускает новый sandbox_runner, ждёт его и затем
берёт следующий output своего batch-shard. Код completion выполняется в отдельном
однопоточном Python-процессе с Landlock/seccomp/rlimits, deny-all filesystem и без
сети/fork. Один процесс используется ровно для одного completion. GIL диспетчера
не сериализует выполнение этих процессов. Внешний ProcessPool для самого
диспетчера не требуется.

В четырёх-GPU dataset run было всего8 slots: одновременно исполнялось не более8
completion на48 CPU. Повышение concurrency использует свободные ядра. Начальные
профили (нужно проверить throughput на конкретном узле):

| Узел | CPU cores | Scorer slots | Остаток CPU для generation/coordinator |
|---|---:|---:|---:|
| 1 H100 | 12 | 8 | 4 |
| 4 H100 | 48 | 32 | 16 |

Новые MDLM configs используют8 workers для одной H100 и32 для четырёх. Это
начальные настройки, не обещание линейного ускорения: startup Python, чтение
shared filesystem и нагрузка CPU тоже влияют.

## Ручка управления без смены protocol identity

```bash
# Одна H100 / 12 CPU:
export MDLM_SCORING_WORKERS=8
# Четыре H100 / 48 CPU:
export MDLM_SCORING_WORKERS=32
```

Переменная влияет только на dispatcher, имеет приоритет над config workers и
записывается в `scoring_runtime.json` и streaming `pipeline.json`. При продолжении
того же эксперимента тем же кодом можно изменить её значение без смены seeds,
batch jobs, scorer semantics или уже сохранённых scores. Например:

```bash
MDLM_SCORING_WORKERS=24 bash scripts/run_mdlm_stochastic_dataset.sh
```

Для отдельного скоринга готовых/частично оценённых raw outputs, без загрузки MDLM:

```bash
PYTHONPATH=src MDLM_SCORING_WORKERS=32 \
outputs/text_backend_validation/venv/bin/python -m adaptive_text score \
  --config outputs/text_mdlm_stochastic_dataset_s64/train_collection/config.resolved.json \
  --output outputs/text_mdlm_stochastic_dataset_s64/train_collection
```

Команда берёт writer lock; её нельзя одновременно запускать с другим writer
этого же collection. Готовые scores валидируются и пропускаются. После отдельного
скоринга при необходимости нужно выполнить финализацию study своим исходным
pipeline. Composite studies сохраняют строгие code hashes, поэтому обновление
кода не означает автоматическую совместимость их старого orchestration identity.
Raw collect/score identity остаётся прежней; генерации сохраняются.

Новые scorer IDs не включают workers. Для старых IDs, включавших workers,
проверяется fingerprint исходной metadata и равенство всех semantic settings,
после чего сохраняются прежний ID и прежняя metadata. Реальное число slots
хранится отдельно. Смена timeout, memory, sandbox, upstream scoring code и других
семантических параметров по-прежнему отклоняется. Старые score rows не
переписываются с новым ID.

## Измерение на сохранённых генерациях

Бенчмарк CPU-only, без модели, без записи в исходные sample/score shards.
Использует те же сохранённые outputs, тот же gold, scorer и изоляцию. Результаты
сравниваются с сохранёнными status/correct. Заново оценивает одинаковый набор
на каждом concurrency; это не проверка cache hits.

```bash
# 12 CPU, запускать без другой CPU-интенсивной задачи:
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python \
  -m adaptive_text.scoring_benchmark \
  --source outputs/text_mdlm_stochastic_dataset_s64/train_collection \
  --output outputs/scoring_benchmark_cpu12 \
  --workers 4,8,12 --samples 384 --repeats 2

# 48 CPU:
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python \
  -m adaptive_text.scoring_benchmark \
  --source outputs/text_mdlm_stochastic_dataset_s64/train_collection \
  --output outputs/scoring_benchmark_cpu48 \
  --workers 8,16,24,32,40 --samples 768 --repeats 2
```

Выход: `benchmark.json` и `report.md`; outputs/s, CPU seconds, оценка занятых ядер,
peak active slots, statuses, расхождения с исходными результатами. Рекомендация —
наименьшее число slots в пределах95% пикового throughput и без расхождений.
Это scoring-only recommendation: при одновременной генерации нужно оставить CPU
для GPU workers. Wall timeout чувствителен к CPU contention, поэтому расхождения
не замалчиваются и такой concurrency не рекомендуется автоматически.

Бенчмарк измеряет полный sandbox startup+execution на completion, но исключает
чтение/запись scores и dispatch loop основного pipeline. Для end-to-end оценки
смотрите `pipeline.json` и backlog. Большой поздний backlog также возможен из-за
смены K (multi-GPU scheduler ставит длинные K128 jobs раньше коротких K32), timeout samples и изменения нагрузки shared disk.

## Измерено на CPU12, 2026-11-11

384 сохранённых completion, два повтора, те же requests на каждом concurrency:

| Dispatcher | Slots | Median outputs/s |
|---|---:|---:|
| Threads | 4 | 12.91 |
| Threads | 8 | 16.99 |
| Threads | 12 | 16.61 |

Отдельное парное измерение8 slots на тех же384outputs: threads17.00outputs/s,
outer ProcessPool16.33outputs/s (включая создание pool). Диспетчер threads
занимал≈0.015CPU, поэтому GIL не является узким местом этого benchmark.
Все результаты совпали с сохранёнными status/correct (0 расхождений).
Смена dispatcher доступна в benchmark через `--dispatch processes`; рабочий
pipeline оставлен на threads, каждый completion по-прежнему выполняется в
отдельном изолированном процессе.

Данные: `outputs/scoring_benchmark_cpu12`,
`outputs/scoring_dispatch_cpu12_threads`, `outputs/scoring_dispatch_cpu12_processes`.
На48CPU benchmark пока не выполнен: mlspace4 недоступен.32slots — исходный профиль,
а не измеренный оптимум. Результаты CPU12 нельзя экстраполировать линейно на CPU48.
