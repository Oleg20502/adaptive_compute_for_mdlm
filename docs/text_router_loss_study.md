# Контролируемая абляция loss sigmoid-linear router

Предыдущая direct-gain ridge регрессия меняла и цель, и класс функций.
Здесь сохраняется **одна sigmoid-linear utility head** с тремя выходами
u32/u64/u128 на frozen DLM features. Меняется только training objective;
регуляризация/epoch выбираются одним и тем же правилом для каждой семьи.

## Запуск на mlspace

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-loss-study \
  --config configs/text_router_loss_study.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_router_loss_study \
  2>&1 | tee -a outputs/text_router_loss_study.log
```

В tmux. Нужен CUDA-интерпретатор подготовленного venv. Модель DLM не
загружается: GPU используется только для маленьких голов. Нет генераций,
scoring или encoder forward. Labels и features уже сохранены.

Подготовка без обучения: та же команда с `prepare-router-loss-study`.
Она проверяет источники и сохраняет plan. Полный запуск затем повторяет
эти проверки. Ориентировочно **20–30 минут** при прежней скорости обучения
2000 эпох; время зависит от нагрузки и сохранения checkpoint.

## Данные и контроль

- Train: прежние 2048 вопросов, S=64/K.
- Selection: старые 512 dev-вопросов, только est=256.
- Calibration: прежние 512 вопросов, только predictions, без gold.
- Confirmation: новые 1536 вопросов, eval=128/K.
- Combined2048 — дополнительная метрика с ранее использованными legacy512.
- Features: train/dev/calibration из original router study; новые признаки
  из `outputs/text_router_reeval_dev2048/feature_cache/features/dlm`.
- Fixed BCE control: сохранённые веса epoch200, wd=.001, seeds7101/7102/7103
  из `outputs/text_router_regularization/variants/wd_0.001`.

Hashes и ID проверяются, encoder recipe старого/нового cache обязан совпадать.
Запуск не умеет молча извлекать отсутствующие признаки. Official test не
читается. Расширенные eval outcomes впервые открываются после записи
`frozen_selections.json`; их нет в fit/selection аргументах.

## Цели обучения

Для question i и бюджета K target — successes/S. L_BCE — средняя binomial
cross entropy, L_gain — средний MSE всех трёх разностей вероятностей:
32→64, 32→128, 64→128. Разности считаются ПОСЛЕ sigmoid.

| Семья | BCE weight | Gain weight |
|---|---:|---:|
| bce | 1 | 0 |
| bce_gain | 1 | 1 или 10 |
| gain_only | 0 | 1 |

Ни warm start с BCE, ни монотонность utilities не вводятся. Инициализация
для одного seed одинаковая во всех целях; порядок minibatches тоже совпадает.
AdamW: lr=.001, batch128, decay [.001,.01,.1], применяется к weights и bias,
как раньше. Масштабы loss различаются; одинаковый optimizer не означает
одинаковые градиенты или гарантированную сходимость всех целей.

Gain-only не идентифицирует абсолютный уровень utility по самим targets:
BCE этой головы может быть плохим при хорошем allocation. Нужны pair-MSE,
ranking/quality allocation; абсолютная калибровка не предполагается.

Seeds7101/7102/7103, checkpoints25/50/100/200/400/800/1200/1600/2000.
Early stopping выключен. **36 траекторий, 324 checkpoints**. Сохраняются
веса ровно на эпохе, не best-so-far. BCE в history остаётся диагностикой
даже у gain_only и не выбирает его checkpoint.

## Выбор и оценка

Для каждой семьи выбираем epoch/decay (и alpha внутри bce_gain) по
максимальному среднему routing gain на старом est, B48/64/80, с усреднением
трёх seeds. Вторичные правила — минимальный old-est pair-MSE; для BCE
также минимум old-est BCE. Точные ties: меньшие epoch, decay, alpha.

Основные сравнения: **bce_gain_routing − bce_routing** и
**gain_only_routing − bce_routing**. У них одновременные 95% интервалы,
покрывающие два заранее заданных contrast. Отдельно для практической оценки
все варианты сравниваются с fixed BCE200. Преимущество только над более
слабым настроенным BCE ещё не означает преимущество над fixed control.

New eval оценивается **только у зафиксированных выборов**, а не у всей
сетки. Полный grid с new-label metrics не создаётся. Calibration каждой
policy использует только прежние calibration predictions; фактический NFE
на новом cohort может отличаться от nominal B. Independent utilities
оцениваются по прежнему est512, смесь подбирается под фактический полный
NFE данной policy, с учётом дополнительного DLM feature forward.

Bootstrap по вопросам условен на обученных heads/seeds, выбранных правилах
и calibration, не повторяет model selection. Новые вопросы уже использованы
в предыдущих исследованиях, поэтому это development confirmation, не
официальный финальный test. MSE targets содержат rollout noise.

## Артефакты и продолжение

- `plan.json`, `identity.json`, `environment.json`, `study.json` — объёмы,
  hashes, версия кода/библиотек и статус.
- `variants/*/seed_*/epoch_*/` — weights, train/dev/calibration predictions,
  history, policies. Новые eval-labels здесь не используются.
- `frozen_selections.json`, `selection_grid.csv` — old-est scores и выбор.
- `analysis.json`, `report.md` — new/legacy/combined оценки только выбранных
  вариантов, fixed control и simultaneous primary intervals.
- `confirmation_per_question.npz` — gains по вопросам и бюджетам для всех
  зафиксированных правил с сохранёнными IDs/cohort mask.
- `selected_predictions.npz`, `selected_policies.json` — predictions и
  policies выбранных heads для воспроизведения оценки; seed spread в JSON.
- `plots/old_dev_curves.png`, `plots/loss_comparison.png` — old-only grid и
  confirmation сравнения.

Для resume повторить ту же команду. Завершённые траектории seeds проверяются
по hashes и пропускаются; незавершённая seed переигрывается с начала.
При изменении config/кода использовать новый output. Ручки:
`router.loss_mixed_alphas`, `router.regularization_weight_decays`,
`router.trajectory_epochs`, `router.epochs`, `router.seeds`,
`router.bootstrap`. Пути задаются `loss_eval_root`, `loss_new_features`,
`gain_reference`. Значения λ из ridge-regression сюда переносить нельзя.
