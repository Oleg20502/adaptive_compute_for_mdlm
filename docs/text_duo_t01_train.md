# DUO T=0.1: train для роутера

Собираем labels на сохранённых train4096, S128, K8/16/32/64. Модель,
tokenizer, prompt, numerical settings, batch64 и scorer наследуются из
завершённого `outputs/text_duo_t01_oracle`; несовпадение generation sources,
checkpoint kind, rewards hash или backend metadata прерывает запуск.
Seed нового train pool — 10401. Нового разбиения и чтения official test нет.

Dev2048 est256/eval128 копируется из сохранённой utility-таблицы без новых
генераций. Исходный oracle study защищён shared writer locks на время запуска.
Не расширяйте его параллельно: frozen hashes источника входят в identity train.

На `mlspace4`, в tmux:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
git pull --ff-only
bash scripts/run_duo_t01_dataset.sh
```

Та же команда продолжает незавершённые generation/scoring shards. Новый output:
`outputs/text_duo_t01_train4096_s128`. Путь можно передать первым аргументом.
Устанавливать зависимости не требуется: используется существующий
`outputs/text_backend_validation/venv/bin/python`, при необходимости заменяемый
через `MDLM_PYTHON`.

Проверка данных, tokenizer и конфигурации без загрузки модели и скоринга:

```bash
bash scripts/run_duo_t01_dataset.sh outputs/text_duo_t01_train4096_s128 --check-only
```

Check-only сохраняет immutable preparation и plan; затем обычная команда
продолжает тот же output. После начала collection не меняйте код и параметры.
Неподдерживаемое изменение остановит resume, не перезапишет старые shards.

## Размер и время

Новых outputs: **4096 × 128 × 4 = 2 097 152**. Четыре persistent GPU workers,
32 параллельных scorer workers; каждый ответ оценивается в отдельном процессе
с Landlock/seccomp. Проверенный local runtime включён по умолчанию, чтобы
уменьшить NFS-задержки старта scorer. Ограничения безопасности сохраняются.

По последнему четырёх-H100 запуску, включая скоринг, экстраполяция составляет
**10.2 часа**; ориентир с запасом **10–13 часов**. Это оценка, не deadline;
нагрузка дисков/CPU и отличие train от dev могут изменить время. Новых eval
rollouts нет. Извлечение features и обучение роутеров не запускаются.

## Артефакты

- `train.npz`: `ids`, `costs`, `rewards[4096,4,128]`.
- `dev.npz`: исходные IDs/cohorts/costs, est256 и eval128 без изменений.
- `frozen_data.json`, `identity.json`, `config.resolved.json`, `plan.json`:
  provenance, settings и hashes.
- `train_collection/`: неизменяемые jobs/seeds, atomic sample/score shards,
  pipeline progress, backend metadata и benchmark каждого rank.
- `study.json`: итоговый статус и hashes финальных артефактов.

Полные rewards позволяют впоследствии сравнить nested S32/64/128 без повторной
генерации. Это train-label collection, не обучение роутера и не oracle-анализ.

CPU-проверки:

```bash
python -m pytest tests/test_text_duo_dataset.py \
  tests/test_text_multigpu_dataset.py tests/test_text_duo.py -q
```

Проверяются gold-free generator requests, неизменность source/dev, восстановление
после удаления sample и score shards, отказ при изменённых hashes/settings,
и регрессии DUO oracle/MDLM dataset pipeline.
