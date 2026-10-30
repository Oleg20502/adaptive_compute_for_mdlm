# Расширение dev до 2048 вопросов, eval=128

Из старого dev переиспользуются 512 вопросов и первые 128 eval-rollout/K.
Добавляются 1536 вопросов из существующего `unused`-пула GSM8K train:
**1536 × 3 × 128 = 589824 новых генерации**. Est не генерируется.
При прежней скорости H100 планировать около 20 часов; новые вопросы могут
отличаться по длине и времени scoring, поэтому это ориентир, не гарантия.

## Запуск на mlspace

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-dev-extension \
  --config configs/text_dev2048_eval128.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_dev2048_eval128 \
  --resume \
  2>&1 | tee -a outputs/text_dev2048_eval128.log
```

Запускать в tmux. Обновлять код или менять конфиг во время генерации не нужно.
Для продолжения после прерывания повторить ту же команду. План batch-заданий
фиксирован, готовые shards проверяются и переиспользуются. Один persistent
GPU worker и четыре ограниченных scorer работают одновременно; Landlock и
seccomp сохраняются. Небезопасного исполнения вне scorer нет.

Metadata-only проверка/подготовка той же командой, но вместо
`run-dev-extension` указать `prepare-dev-extension`. Она не загружает модель,
не генерирует ответы и не запускает scorer; проверяет hashes checkpoint,
upstream и данных, разделение вопросов, сохраняет manifests и резервирование.

## Откуда берутся новые вопросы

`--source-root` — завершённый **router study**, не Phase-0 collection.
Его `source.json` указывает на исходный `outputs/text_pilot`. Используется
уже сохранённый `data/unused.jsonl`, без повторного скачивания датасета,
перемешивания или изменения исходного seed/split. Порядок определяется
существовавшей до исследования seeded перестановкой.

На сервере исходные части: dev512, calibration512, train4000, unused2449.
Новые dev — первые 1536 из unused; остаётся 913 unused. Сохраняется весь
резерв train4000, а не только использованные для обучения 2048. Будущее
расширение train должно учитывать `reservation.json` и исключать оба dev
cohort и calibration. Для train4096 достаточно ещё 96 из оставшегося unused.
Official test не открывается и не копируется; наследуется только уже
существовавшая provenance-запись исходного manifest.

Исходные collections/manifests/features/labels не изменяются. Старые исходные
sample/score shards не копируются и не переоцениваются: берётся проверенный
числовой snapshot `dev.npz` из router study. Новые backend/generation settings
проверяются на соответствие frozen source, бюджеты K32/64/128, batch64.
Sampling seed нового collection — 8101. Backend получает только вопросы.

## Артефакты

- `preparation.json`: immutable рецепт, hashes, точные объёмы и collection cfg.
- `reservation.json`: ID обеих dev-групп, train, calibration и remaining unused.
- `cohorts.json`: старые/новые вопросы; `legacy_dev.npz`: точная копия старой таблицы.
- `new_eval/`: отдельная обычная collection, raw samples/scores, logs и pipeline.
- `eval.npz`: `outcomes[2048,3,128]`, `ids`, `costs`, `is_new[2048]`.
- `eval.json`: hashes итоговой таблицы, counts, новые statuses/flags, fixed-K accuracy.
- `report.md`: fixed-K accuracy отдельно на legacy512, new1536 и combined2048.
- `study.json`: общий статус завершённости.

Прогресс: `new_eval/pipeline.json`; GPU worker log: `new_eval/worker.log`.
После завершения проверяются полнота и scorer identity всех новых shards,
отсутствие mask/prefix violations и совпадение фактического NFE со старой
таблицей. Только после этих проверок экспортируется combined eval.

## Как интерпретировать расширенный dev

Старые 512 вопросов участвовали в выборе моделей. Поэтому для подтверждения
ранее выбранных методов primary evaluation следует делать на **new1536**,
а combined2048 использовать как дополнительную оценку. Метка `is_new`
сохраняет эту границу. Это не новый независимый набор из 2048 вопросов.

Новая таблица содержит только eval, не новые est/oracle labels. Нельзя
выбирать по ней K oracle, а затем оценивать oracle на тех же rollout.
Calibration и выбор моделей должны использовать прежние выделенные данные.
В этом запуске головы не переобучаются; feature extraction и переоценка
готовых policies на новых вопросах — отдельный следующий шаг.

Не следует запускать обычный `prepare-data` на `new_eval`: его manifests
сформированы специальной процедурой из зафиксированного unused-пула.
Для всех повторов использовать `run-dev-extension --resume`.
