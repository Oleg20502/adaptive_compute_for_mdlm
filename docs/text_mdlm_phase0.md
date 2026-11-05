# MDLM Phase 0: deterministic confidence sampling

Реализация от **6 ноября 2026 года**. GPU-запуски выполняет пользователь.
Код проверяется на CPU в conda `llm`; результаты настоящего MDLM появятся
после H100 smoke/screen. Наличие опубликованного checkpoint и tokenizer
подтверждено; загрузка модели на H100 в ходе этой реализации не выполнялась.

## Что запускаем

Frozen undistilled MDLM: `jdeschena/s-flm`, `tinygsm/mdlm.ckpt`.
Revision/SHA-256, размер и processed tokenizer hash закреплены в
[manifest](assets/mdlm_tinygsm_checkpoint.json). По умолчанию веса помещаются
в `outputs/text_backend_validation/weights/mdlm-tinygsm.ckpt`.
Если файла нет, составная команда скачает только этот pinned файл и проверит
hash до atomic rename и model load. Существующий неправильный файл не
перезаписывается. `--set mdlm.download_checkpoint=false` отключает скачивание.

Повторно используются вопросы и сохранённые split IDs из
`outputs/text_train_factorial/questions.json` и
`outputs/text_dev2048_eval128/cohorts.json`. Проверяются их hashes из прежних
preparation manifests, полное совпадение legacy dev и непересечение train,
calibration, legacy/new dev. Официальный test не читается. Новое перемешивание
GSM8K и старые IDLM rewards не используются.

Confidence decoder: argmax token, confidence=max probability, stable tie-break
по меньшему token ID/индексу позиции. Фиксируется `L//K` токенов за шаг,
первые `L%K` шагов получают ещё один. Suffix изначально полностью masked;
prefix и принятые токены сохраняются после каждого шага. Ранней остановки
по EOS и remasking нет. MASK запрещён, EOS/PAD остаются разрешёнными.
Confidence сравниваются в log-probability space, что сохраняет тот же порядок
и избегает exp underflow. Upstream post-processing должен быть `log_probs`.

Согласно [аудиту длин](mdlm_length_audit_2026-11-05.md), K32/64/128/256 подходят
всем вопросам. При K>L подготовка завершается ошибкой; никаких скрытых
пустых шагов или подмены512 на переменный effective K нет.

## Запуск на mlspace/H100

Новые библиотеки устанавливать не нужно: используется прежняя backend venv.
CLI можно запускать через `PYTHONPATH=src`, без переустановки проекта.
Команды выполняются из tmux, без nohup.

Первый рекомендуемый запуск — **screen**, уже включающий smoke и benchmark:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-mdlm-study \
  --config configs/text_mdlm.yaml --stage screen \
  --output outputs/text_mdlm_screen --resume \
  2>&1 | tee -a outputs/text_mdlm_screen.log
```

Порядок screen:

1. Импорт неизменных splits, pinned checkpoint, readiness audit и CPU length
   preflight **всех train/calibration/dev** до GPU model load.
2. На32 legacy вопросах — confidence и ancestral по одному output/K32/64/128.
   Проверяются actual NFE, prefix и final MASK. Для confidence дополнительно
   повторяются до8 вопросов/K с разными seeds, singleton и reversed batch.
   Same-batch seed dependence — ошибка; batch-composition differences отдельно
   записываются, не считаются полезными stochastic rollout.
3. Confidence benchmark batch32/64/128, warmup1, repeats3, K32/64/128/256.
   Сохраняется рекомендация по aggregate throughput на всех K. Batch основной
   collection остаётся64; автоматической смены batch/attention backend нет.
4. На128 legacy вопросах — по одному confidence output/K32/64/128/256:
   **512 основных генераций**, streaming scoring, retrospective oracle report.

Отдельный короткий smoke при необходимости: в той же команде заменить
`--stage screen` на `--stage smoke` и output на `outputs/text_mdlm_smoke`.
Он не включает benchmark и большой oracle. Screen с отдельным output
повторит свои smoke checks; shards между запусками автоматически не копируются.

После анализа screen — полноценный oracle на2048 dev вопросах:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-mdlm-study \
  --config configs/text_mdlm.yaml --stage oracle \
  --output outputs/text_mdlm_oracle --resume \
  2>&1 | tee -a outputs/text_mdlm_oracle.log
```

Основной oracle по умолчанию использует K32/64/128: **6144 генерации**.
Он не запускает обучение router или генерацию train. Это отдельный запуск;
screen не выбирает автоматически K по максимуму своего noisy gain.

Если после screen решим изменить сетку, к oracle-команде добавить, например,
`--set 'generation.budgets=[64,128,256]'`. Для изменения batch —
`--set generation.batch_size=128`. Оба изменения требуют нового output,
если collection уже началась. Default cap grid автоматически охватывает
от min до max K с шагом4; явно заданный нестандартный `allocation.budgets`
сохраняется и фильтруется по достижимому диапазону.

## Продолжение и артефакты

Повторить **ту же команду** с `--resume`. Пропускаются готовые generation
shards и проверенные score shards. Один persistent GPU generator работает
параллельно с4 ограниченными CPU scorer. Scoring failure сохраняет outputs;
после восстановления scorer готовые ответы пересчитывать не нужно.

Изменение model/config/data/generation code требует нового output.
Checkpoint, tokenizer, sampler recipe, precision, batch jobs, backend patches
и source hashes записываются. Точность при другой batch composition может
отличаться из-за floating point; это фиксируется smoke probe. Такие отличия
не превращают argmax в stochastic decoder и не обосновывают увеличение S.

В корне запуска:

- `study.json`, `config.resolved.json`, `frozen_data.json`: этап, настройки,
  источник и порядок splits; `preflight.json`: tokenizer hash и suffix lengths.
- `audit/audit.json`: готовность runtime/scorer.
- `smoke/confidence_argmax/`, `smoke/ancestral/`: shards и smoke checks;
  `reproducibility.json` внутри confidence smoke.
- `benchmark/benchmark.json`: throughput, memory, OOM statuses, рекомендация.
- `screen/` либо `oracle/`: основная collection и анализ.

В основной collection:

- `samples/`, `scores/`: raw outputs/tokens и scorer statuses.
- `collection.json`, `backend.json`, `scoring.json`, `pipeline.json`: identity,
  измеренные NFE, версии runtime и ход исполнения.
- `utility_table.npz/json`: rewards[question,K], costs, IDs, statuses, provenance.
- `policies.json`, `analysis.json`, `frontier.csv`, `report.md`.
- `plots/{combined,legacy,new}/`: frontier, accuracy_gain,
  compute_for_accuracy, compute_savings, allocations, diagnostics.
  New cohort отсутствует в smoke/screen, которые содержат только legacy IDs.

## Что означает deterministic oracle

У пары(question,K) один фиксированный исход0/1. `sampling.protocol=deterministic`
создаёт ровно один pool `deterministic`; `sampling.est=0`, `sampling.eval=0`.
Это не два независимо сгенерированных pool. Standard sampling сохраняет
прежний `sampling.protocol=stochastic` с независимыми est/eval.

Oracle и independent оптимизируются на одной когорте под mean NFE≤B.
Для binary oracle достаточно выбирать самые дешёвые переходы от ошибки
при минимальном K к правильному ответу; на границе бюджета допускается смесь.
Немонотонность rewards по K сохраняется. Лишний compute не тратится.
Gain сравнивается с лучшим independent при **фактическом среднем oracle NFE**,
не просто при nominal cap. В отчёте oracle — **retrospective perfect-information
ceiling**, не heldout качество обученной policy.

Bootstrap5000, основной seed6101; фактические seeds отдельных когорт сохранены
в analysis.json. В каждом повторе заново оптимизируются oracle/independent.
Сжатие в совместные binary patterns эквивалентно парному bootstrap по вопросам.
Primary caps48/64/80, сохраняются точечные CI и simultaneous CI этих caps.
Legacy512/new1536/combined2048 оцениваются раздельно; dev уже использовалась
в исследовании IDLM и не является финальным test.

Inverse curves — описательные empirical envelopes. Экстраполяции за
достижимую accuracy нет. Сохраняются attainment fractions bootstrap и
интервалы условно на достижимости; в графиках inverse bands показываются
при attainment≥95%. NFE savings и NFE ratio не являются измеренным latency speedup.

## Повторный анализ без модели/GPU

После скачивания **основной collection** целиком, включая data/samples/scores:

```bash
PYTHONPATH=src conda run -n llm python -m adaptive_text analyze-oracle \
  --config outputs/text_mdlm_oracle/oracle/config.resolved.json \
  --output outputs/text_mdlm_oracle/oracle
```

Загрузка checkpoint, CUDA и серверные абсолютные пути из config для этого
анализа не требуются. Повторный scoring на сервере: та же saved config/output,
команда `score` вместо `analyze-oracle`. Sandbox при этом сохраняется.

Все старые IDLM results остаются читаемыми для анализа. Новые source hashes
не совместимы с generation resume старых незавершённых collections;
автоматической миграции identities или перезаписи прежних результатов нет.
Toy-код и обязательные зависимости проекта не менялись.
