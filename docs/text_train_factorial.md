# Train N × S: полный факториал на ~40 часов

Переиспользуем старую разметку train2048/S64 и строим четыре вложенных
таблицы: **2048×64, 2048×128, 4096×64, 4096×128**. Контроль исходный;
все первые 64 rollout и первые 2048 вопросов совпадают между таблицами.

## Запуск в tmux на mlspace

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-train-factorial \
  --config configs/text_train_factorial.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_train_factorial \
  --resume \
  2>&1 | tee -a outputs/text_train_factorial.log
```

Prepare без генерации/обучения: заменить команду на
`prepare-train-factorial`. Она проверяет checkpoint/upstream/данные/cache,
фиксирует все manifests и reservation, экспортирует исходную control-таблицу.

## Работа и стоимость

0. Короткое извлечение frozen DLM features всех новых train-вопросов до
   длинной генерации: проверяет загрузку модели и допустимую длину prefix.
1. `old_extra`: прежним 2048 train-вопросам ещё 64 rollout/K:
   **393216** новых генераций, ориентировочно 13 часов.
2. `new_questions`: новым 2048 train-вопросам 128 rollout/K:
   **786432** генерации, ориентировочно 26 часов.
3. Экспорт четырёх таблиц; S64 — первые 64 из S128, без дополнительного GPU.
4. Автоматическое обучение и оценка одинаковых BCE-голов на всех четырёх
   таблицах: fixed epoch200, lr=.001, AdamW decay=.001, batch128,
   seeds7101/7102/7103. Нет нового подбора loss/epoch или early stopping.

Итого **1179648 уникальных новых генераций**, около **39 часов + несколько
минут** на признаки/головы/оценку. Это экстраполяция прежней скорости,
не гарантия: длины новых вопросов и нагрузка могут изменить время. Счёт
содержит только новые ответы, исходные 393216 не генерируются и не скорятся.
Два persistent generator запускаются последовательно, по одному на этап;
scoring Landlock/seccomp идёт параллельно с генерацией, четыре worker.

## Разделение данных

Новые train2048 выбираются заранее в исходном seeded порядке:
**1952 неиспользованных из train4000 + 96 из оставшегося unused913**.
Остаётся 817 свободных вопросов. Оба dev-cohort (512+1536), calibration512
и официальный test не используются для train. Official test не открывается
и не копируется. Никакой перезагрузки/перемешивания GSM8K нет.

Исходные collections не изменяются. Старые labels проверяются по hashes,
ID и provenance; numeric control копируется в новый output. Backend получает
только example_id/question, gold доступен scorer. Сохраняются checkpoint,
generation settings, K32/64/128, batch64, context512, sampler и scorer.

Seeds: old_extra9101, new_questions9102, плюс независимые experiment/job seeds
обычного коллектора. Raw rollout_id0 old_extra соответствует **global
rollout64** старых вопросов. При экспорте old64 идут первыми, extra64
добавляются после них. У новых вопросов S64 — точный prefix S128.

## Анализ после разметки

Вся настройка обучения заранее зафиксирована. Larger N означает больше
optimizer updates при тех же 200 эпохах; равенство training compute не
утверждается. Deployment comparison всегда matched average inference NFE.
Каждая голова отдельно калибруется по прежнему gold-free calibration512.
Новые 1536 dev-вопросов используются для confirmation, legacy512 и
combined2048 сохраняются как дополнительные оценки. Новые rewards не
выбирают гиперпараметры. Independent utilities — прежний est512; смеси
сопоставлены с фактическим NFE каждой policy, включая один DLM feature pass.

Primary contrast на новых вопросах: **4096×64 минус 2048×128** — равная
дополнительная генерационная стоимость относительно исходного контроля.
Secondary: эффекты N при каждом S, эффекты S при каждом N и interaction.
Bootstrap парный по вопросам, условен на heads/calibration, seed variation
логируется отдельно. Secondary comparisons не имеют общей поправки.
Новый dev уже участвовал в исследовании; финальный official test не используется.

## Файлы и продолжение

- `preparation.json`, `reservation.json`, `questions.json`: identity, все
  входные hashes, списки train/dev/calibration, план этапов.
- `old_extra/`, `new_questions/`: raw samples/scores, worker.log,
  pipeline.json, проверенные `table.npz` и `stage_result.json`.
- `datasets/n2048_s64/`, `n2048_s128/`, `n4096_s64/`, `n4096_s128/`:
  `labels.npz` с outcomes/ids/costs, `questions.json`, `dataset.json` с hashes.
- `datasets.json`: какие таблицы уже готовы. 2048×128 готова после первого
  этапа, 4096-таблицы — после второго. Control доступен после prepare.
- `new_train_features/`: frozen prompt-only признаки новых вопросов.
- `heads/`: checkpoint/predictions/policies 12 голов.
- `analysis.json`, `report.md`, `per_question.npz`, `factorial.png`: результаты.
- `study.json`: текущая фаза и complete/error.

Для resume повторить команду. Завершённые этапы переиспользуются по verified
numeric snapshot и hashes collection/scoring; незавершённые продолжаются
обычным shard resume. Готовые головы также пропускаются. При изменении
кода/config использовать новый output; не обновлять код во время длинного
запуска. Исходные файлы не удаляются. Не запускать обычный prepare-data
в stage-каталогах: их splits подготовлены специальной процедурой.

Вариант только с генерацией: заранее `--set train_factorial.fit=false`
и отдельный output; схема данных остаётся той же. Текущий конфиг выполняет
полный pipeline. Head settings — обычные `router.*` параметры.
