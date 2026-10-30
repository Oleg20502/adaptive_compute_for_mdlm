# Регуляризация linear router

Запуск на сохранённых labels/features первого router study. AdamW weight decay
сравнивается на сетке **0, .001, .01, .1, 1**: нулевая регуляризация,
исходное значение .001 и три более сильных. Другой loss не вводится.
Сохраняется применение AdamW decay ко всем параметрам, включая bias,
как в исходном эксперименте. Это decoupled weight decay, не коэффициент
добавленного L2-loss.

## Команда на mlspace

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-regularization \
  --config configs/text_router_regularization.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_router_regularization \
  2>&1 | tee outputs/text_router_regularization.log
```

Source — завершённый **router study**, не Phase-0 collection. Нужны его
`labels/labels.npz`, `labels/labels.json`, `features/dlm/`, `dev.npz`,
questions/source/config snapshots. Исходные файлы читаются под shared lock.
Не выполняются генерации, scoring, загрузка DLM или извлечение features.

Те же 2048 вопросов, S=64, DLM+linear, BCE, lr=.001, batch=128, seeds
7101/7102/7103. Для каждого decay одна траектория на seed, до 2000 эпох,
без early stopping. Checkpoints: 25,50,100,200,400,800,1200,1600,2000.
Всего 15 обучений, 135 checkpoints. Каждая policy калибруется независимо
на прежних calibration-вопросах. Основные B=48/64/80, дополнительный DLM
forward включён в стоимость.

По времени предыдущего запуска (~91 с на одно значение decay) ожидаем
**около 8–15 минут** вместе со сравнением и held-out анализом. Это оценка,
не замер полного sweep. Реальное время зависит от нагрузки сервера.

## Что сравнивается

Для каждого decay доступны все диагностики
[trajectory experiment](text_router_trajectory.md): gain, фактический NFE,
K allocations, utility/gain errors, ranking, decision boundaries и переходы.
Дополнительно сохраняются train gain-MSE, dev-eval gain-MSE и величина
контрастов весов выходных голов. В train/dev разное число rollout: сравнивать
следует динамику каждой ошибки, а не их абсолютные уровни между выборками.

Full-dev sweep описательный: выбирать его максимальную точку и считать её
независимой оценкой нельзя. Для сравнения правил выбора добавлены четыре
фиксированных question folds (seed=9144), одинаковые для всей сетки.

На каждой итерации:

1. Выбираем decay и epoch на остальных трёх четвертях вопросов, используя
   **только est**, с усреднением результатов трёх заранее заданных seeds.
2. Два правила: минимальный BCE либо максимальный средний matched-compute
   routing gain на B48/64/80. При точном равенстве предпочитается меньшее
   число эпох, затем меньший decay. Головы обучены только на исходном train;
   разбиение dev не запускает обучение и не меняет calibration.
3. Проверяем выбранную конфигурацию на оставшейся четверти, используя eval.
4. Independent utilities оцениваем **только на selection-вопросах по est**,
   смесь подбираем под фактический NFE policy на assessment-вопросах. Этот
   бюджет вычисляется из gold-free predictions, без utility assessment.
5. Сравниваем с фиксированным baseline: исходный decay=.001, epoch=200.

Этот crossfit baseline отличается от full-dev таблиц, где independent
использует est всех dev-вопросов. В crossfit сравнивать нужно правила между
собой и с его собственным baseline.

Eval не участвует в выборе ни эпохи, ни decay. Но dev уже использовался
в предыдущих исследованиях, поэтому crossfit остаётся development-анализом,
а не заменой официального test. Bootstrap resamples вопросы при фиксированных
моделях, folds, выборе и calibration, не повторяет процедуру выбора внутри
каждого bootstrap. Он не оценивает полную неопределённость model selection.

## Файлы и resume

- `report.md`, `analysis.json`, `comparison.csv`: сводка сетки и crossfit.
- `plots/regularization.png`: gain/BCE и train/dev marginal-gain MSE по эпохам.
- `crossfit.json`: выбор для каждого fold и правила, метрики и условные CI.
- `crossfit_per_question.npz`: per-question held-out gains по правилам.
- `folds.json`: ID вопросов и фиксированные assessment folds.
- `variants/wd_*/`: все checkpoints, метрики и графики trajectory-команды.
- `identity.json`, `environment.json`, `study.json`: provenance и статус.

Для продолжения повторить ту же команду. Завершённые seeds валидируются и
переиспользуются; незавершённая seed переигрывается с начала. Старые результаты
сохраняются. При изменении кода/config использовать новый output.

Ручки: `--set 'router.regularization_weight_decays=[0.001,0.01,0.1]'`,
`--set router.regularization_folds=4`, `router.trajectory_epochs`,
`router.bootstrap`, `router.seeds`, `router.device`. Сетка обязана включать
исходный decay, список epochs — 200. Остальные настройки обучения сохраняются,
чтобы эффект регуляризации не смешивался с изменением optimizer или данных.
