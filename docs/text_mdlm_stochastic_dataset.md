# T=1 confidence: train S64 и dev eval128 на четырёх H100

Этот запуск готовит данные, но не обучает router. Заморожены MDLM,
confidence_categorical T=1, K=32/64/128, batch64, FP64 Gumbel noise и SDPA
из завершённого `outputs/text_mdlm_stochastic_oracle_k128`.
Официальный GSM8K test не читается; прежние train/dev/calibration IDs сохраняются.

## Запуск на mlspace4

```bash
ssh mlspace4
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_mdlm_stochastic_dataset.sh
```

Запускать в tmux. Установка зависимостей не нужна: используется
`outputs/text_backend_validation/venv/bin/python`. Файловая система общая с mlspace.
Агент может обновить checkout заранее; при самостоятельном обновлении используйте
`git pull --ff-only` до запуска, не во время генерации.

По умолчанию:

- Train4096 × K3 × S64: 786432 новых outputs в pool `est`.
- Dev2048: импорт старых est64/eval64; ещё 64 независимых eval на каждую ячейку
  (393216 новых outputs). Итоговый dev содержит est64/eval128.
- Старый dev est используется для oracle, а не как train или дополнительные eval.
- Всего 1179648 новых outputs, ориентировочно 44.8 GPU·часа, 11.2 часа на 4 H100
  при идеальном масштабировании; практический ориентир 12–14 часов.

CPU-only проверка splits, hashes, совместимости и длин (модель не загружается):

```bash
bash scripts/run_mdlm_stochastic_dataset.sh outputs/text_mdlm_stochastic_dataset_s64 --check-only
```

Продолжение после прерывания — той же основной командой. Уже готовые генерации
не пересчитываются, недостающий scoring продолжается. Код и источники должны
оставаться теми же. Число GPU можно изменить без изменения jobs, batch состава
и seeds, например продолжить на одной доступной карте:

```bash
bash scripts/run_mdlm_stochastic_dataset.sh outputs/text_mdlm_stochastic_dataset_s64 --devices 0
```

S и размеры выборок зафиксированы конфигом `configs/text_mdlm_stochastic_train.yaml`.
Для другого S используйте отдельный конфиг и output; автоматического дополнения
этого составного запуска пока нет.

## Как выполняется расчёт

Один coordinator держит writer lock, фиксирует общий manifest и запускает отдельный
persistent backend на каждой GPU. Задания — целые batch jobs; балансировка по
K × batch size. Каждый job сохраняет свой seed независимо от карты. DDP и обмен
тензорами между GPU не используются. Сначала параллельно считается train на всех
картах, затем dev extension на всех картах. CPU scoring идёт одновременно с
генерацией: восемь ограниченных Landlock/seccomp scorer-задач суммарно на сервер.

Каждый генератор проверяет metadata модели/библиотек/численного режима против
старого T1 eval и делает benchmark batch64 на всех K перед своими заданиями.
Результаты и GPU metadata сохраняются отдельно на каждом rank. Benchmark не
меняет batch size. Если один процесс падает, остальные принадлежащие этому
coordinator генераторы останавливаются; завершённые атомарные shards остаются.
Для scoring-only resume модель не загружается.

Из старого T1 источника разрешена только конкретная проверенная миграция кода,
добавлявшая temperature: при T=1 новая ветка масштабирования noise не выполняется.
Старые и новые hashes сохраняются; hashes не переписываются в исходном запуске.
На CPU проверена побитовая эквивалентность старого и нового T1 предложения токенов
и полного decoder на искусственных logits. Эквивалентность разных GPU сама по себе
не гарантируется; metadata и одинаковые batch jobs ограничивают различия.

Скорер остаётся прежним. Старый source читается под shared locks, его файлы не
перемещаются и не изменяются. Backend получает только вопрос и ID, без gold.

## Результаты и наблюдение

Основной каталог: `outputs/text_mdlm_stochastic_dataset_s64`.

- `train.npz`: `ids`, `costs`, бинарные `rewards[4096,3,64]`.
- `dev.npz`: `ids`, `costs`, `is_legacy`, `est[2048,3,64]`, `eval[2048,3,128]`;
  первые 64 eval в точности импортированы из старого T1 snapshot.
- `frozen_data.json`, `identity.json`, `plan.json`, `study.json`: splits, hashes,
  параметры, прогресс этапов и hashes готовых таблиц.
- `train_collection/` и `dev_extension/`: глобальные manifests, атомарные
  samples/scores, `labels.npz/json` и `pipeline.json` с количеством готовых shards.
- В каждом collection: `generators/rank0/worker.log` … `rank3/worker.log`,
  `backend.json`, `benchmark.json` по rank; `schedule.json` с распределением jobs.
- `run.log`: общий лог координатора.

```bash
tail -f outputs/text_mdlm_stochastic_dataset_s64/run.log
```

Все бинарные rollout сохраняются: можно исследовать S=1/2/4/8/16/32/64 без новой
генерации. Feature extraction и обучение/выбор router выполняются следующим
отдельным запуском. Совместимые frozen MDLM features из greedy эксперимента
можно будет переиспользовать после проверки hashes и IDs.
