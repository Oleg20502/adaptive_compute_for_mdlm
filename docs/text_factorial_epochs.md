# Эпохи головы после расширения train

Команда `run-factorial-epochs` читает завершённый `run-train-factorial` и использует его крупнейшую таблицу: в основном эксперименте N4096 S128. Новые генерации, скоринг и извлечение признаков не выполняются. Исходные данные и предыдущие головы не меняются. Нужны сохранённые feature caches, поэтому запускать на сервере, где они уже есть.

Протокол: frozen DLM features, sigmoid-linear BCE head, прежние LR=.001, AdamW weight_decay=.001, batch128, seed7101/7102/7103. Одна траектория до400 эпох на seed, checkpoints50/100/200/400, early stopping выключен. Оцениваются именно веса заданной эпохи. Контроль200 должен побитово совпасть с соответствующими factorial-головами; иначе команда остановится. 100 эпох нового train соответствуют200 эпохам прежнего N2048 по числу обновлений.

Выбор эпохи фиксируется по среднему gain на прежнем dev-est512, по трём seed и бюджетам48/64/80, до чтения новых dev outcomes. Ничья разрешается в пользу ранней эпохи. Calibration512 остаётся отдельной и используется только для цены compute. Independent строится по прежнему est и сравнивается при фактическом среднем NFE, включая1 NFE на DLM features. Это сравнение gains над matched-independent; фактические NFE у разных голов могут различаться.

После фиксации выбора оцениваются все checkpoints на legacy512, new1536, combined2048 (eval128). Полные кривые — exploratory diagnostics; новая dev уже использовалась для исследования. Парный bootstrap5000 по вопросам условен на обученные головы и calibration. Помимо точечных95% CI сохраняются одновременные интервалы изменений относительно200 по сетке эпох внутри каждой когорты. Они не корректируют всю историю исследований. Официальный test не используется.

Запуск из tmux:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-factorial-epochs \
  --config configs/text_factorial_epochs.yaml \
  --source-root outputs/text_train_factorial \
  --output outputs/text_factorial_epochs \
  2>&1 | tee -a outputs/text_factorial_epochs.log
```

Ожидается несколько минут, разумно зарезервировать10–20 минут; GPU-время генерации не требуется. Бóльшая часть после обучения — CPU bootstrap/анализ. Это ориентир, не измеренный benchmark этого запуска.

Повторяется та же команда: законченные seed пропускаются после проверки hashes. Если seed прерван до сохранения всех checkpoints, его короткая траектория пересчитывается с начала; optimizer-state resume не используется. При изменении исходных файлов/настроек/кода требуется новый output.

Артефакты:

- `selection.json`: зафиксированный old-est выбор эпохи, все est-критерии.
- `checkpoints/seed_*/epoch_*/`: веса, legacy/new/calibration predictions, calibration policies, история BCE и train diagnostics по utility/разностям.
- `analysis.json`: cohort summaries, frontier каждого seed, dev diagnostics, парные/одновременные интервалы.
- `per_question.npz`: gain каждой эпохи/бюджета, усреднённый по seed; IDs и принадлежность к когортам.
- `report.md`, `epochs.png`: таблица и сравнение кривых по когортам.

Этот запуск меняет только длительность обучения. Regularization grid и MLP оставлены для отдельных сравнений.
