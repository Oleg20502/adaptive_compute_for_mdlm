# Диагностика роутера по эпохам

Первый follow-up после проверки длинного обучения: пункты 1–3 — траектория
обучения, utility/marginal-gain prediction и изменения решений. Это
exploratory development analysis; правило выбора checkpoint не меняется,
официальный test не используется.

## Запуск на mlspace

Из корня актуального checkout, в tmux:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-trajectory \
  --config configs/text_router_trajectory.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_router_trajectory \
  2>&1 | tee outputs/text_router_trajectory.log
```

Здесь `--source-root` — **завершённый router study**, содержащий verified
`labels/labels.npz`, `features/dlm/`, `dev.npz` и snapshots. Это отличается от
`run-router-study`, где source — коллекция Фазы 0.

Новые генерации, scoring, загрузка DLM и извлечение embeddings не выполняются.
Программа читает исходные файлы под shared lock, проверяет hashes,
раздельность вопросов и alignment IDs. Пишет только новый output.

Данные: 2048 train-вопросов, первые 64 rollout/K. Frozen DLM embeddings,
linear head, BCE, AdamW с прежними lr/weight decay/batch size. Seeds:
7101, 7102, 7103. Для каждой seed одна непрерывная траектория до 2000 эпох.
Checkpoint: 25, 50, 100, 200, 400, 800, 1200, 1600, 2000.

**Early stopping отключён специально**: оцениваем веса ровно на указанной
эпохе, а не лучший предыдущий checkpoint. Диагностическое сохранение не
изменяет RNG обучения. Каждая policy независимо калибруется на прежних
calibration-вопросах, без gold. Основные бюджеты: 48, 64, 80; DLM features
добавляют один NFE. Independent выбирается по dev-est и оценивается по
dev-eval при фактическом полном NFE соответствующей router policy.

Ожидаем несколько минут: обучение трёх маленьких голов примерно минуту,
затем bootstrap, диагностики и графики. Оценка времени анализа ориентировочная.

## Возобновление

Повторить ту же команду. Завершённая seed с полным набором checkpoints
переиспользуется после проверки hashes. Незавершённая seed переигрывается
с начала; это дешёво и сохраняет точную траекторию AdamW. Анализ выполняется
повторно. Смена config, source или кода требует нового output.

## Результаты

- `report.md`, `analysis.json`: gain по эпохам, paired bootstrap интервалы,
  отличие от baseline epoch=200. Интервалы условны на моделях/calibration,
  усредняют фиксированные seeds, resample по вопросам; не учитывают выбор
  лучшей эпохи и не являются финальной test-проверкой.
- `metrics.csv`: по seed/epoch/B — BCE, accuracy, matched independent,
  gain, фактический NFE, доли K, вероятность смены назначения.
- `transitions.csv`: переходы K относительно epoch=200, ожидаемое число
  вопросов и вклад каждого перехода в raw accuracy и средний NFE.
- `checkpoints/seed_*/epoch_*/`: веса, predictions dev/calibration, история
  обучения, policies и diagnostics. `per_question.npz` содержит реальные
  question IDs, allocations и per-question accuracy/gain для каждого B.
- `identity.json`, `environment.json`, `config.resolved.json`, `study.json`:
  provenance, hashes, версии и статус. Исходные snapshots не меняются.

Графики в `plots/`:

| Файл | Что показывает |
|---|---|
| `trajectory.png` | BCE, matched-compute gain, фактический NFE, доля переключений по эпохам |
| `utility_and_gain_errors.png` | Ошибки абсолютных utility и межбюджетных разностей |
| `marginal_gains.png` | Ошибки и ранжирование gain, наблюдаемый gain в квинтилях предсказаний |
| `allocations.png` | Доли K по эпохам для каждого B |
| `decision_boundaries.png` | Где меняются решения: квинтили margin исходного checkpoint |
| `switches.png` | Матрицы переходов K: epoch=200 → epoch=2000 |

Margin — разность двух лучших значений predicted utility − lambda×cost,
усреднённая по ветвям случайной policy. Чем меньше margin, тем ближе
решение к границе. В JSON сохраняются также raw accuracy changes по квинтилям.

Для смесей policies переходы неоднозначны. Используется общая uniform
случайная величина и монотонное сопряжение категорий K: одинаковые policies
не создают искусственных переключений. Counts могут быть дробными. Сумма
вкладов переходов объясняет raw разность accuracy и NFE; это **не**
matched-compute gain, поскольку итоговые бюджеты могут различаться.

Utility/gain errors и Spearman вычисляются относительно шумных dev-eval
оценок, а не истинных вероятностей успеха. Поэтому основной результат —
достигнутый gain при matched compute. Графики по development не дают права
выбрать лучшую эпоху и объявить её gain независимой оценкой.

При необходимости без перегенерации можно изменить checkpoints через
`--set 'router.trajectory_epochs=[50,100,200,400,800,2000]'`, используя новый
output. Команда не реализует пункт 4: validation-based выбор checkpoint.
