# Прямая регрессия межбюджетных разностей

Новый эксперимент на прежних frozen DLM features и labels. Сравниваем
исходный BCE router с двумя выходами d1=u64−u32 и d2=u128−u64. Относительные
scores для allocation: **[0,d1,d1+d2]**. Они не являются вероятностями;
sigmoid, clipping и ограничение неотрицательности gains не применяются.
Третья разность согласована точно по построению, consistency loss не нужен.

## Запуск на mlspace

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-gain-study \
  --config configs/text_router_direct_gain.yaml \
  --source-root outputs/text_router_study \
  --output outputs/text_router_direct_gain \
  2>&1 | tee outputs/text_router_direct_gain.log
```

Source — завершённый первоначальный router study с labels/features. Контроль
берётся из `router.gain_reference`, по умолчанию
`outputs/text_router_regularization/variants/wd_0.001`: **фиксированные веса
на эпохе 200**, три исходных seeds. Проверяются hashes и совпадение исходных
данных с reference. Усредняются метрики трёх policies контроля; predictions
не ансамблируются. Контроль не переобучается.

Используются 2048 train-вопросов, S=64/K, прежние dev est/eval и calibration.
Новых генераций, scoring, encoder loading и GPU-обучения нет. Ridge
решается детерминированно в float64 на CPU: случайных инициализаций и эпох
у него нет. Seeds задают фиксированный BCE control, folds и bootstrap.

## Loss и регуляризация

Пусть e1=predicted_d1−target_d1, e2=predicted_d2−target_d2. Target — разность
долей правильных обучающих rollout, а не бинарный ответ. Сравниваем:

- `adjacent`: mean_x [(e1²+e2²)/2] + λ ||W||²_F;
- `all_pairs`: mean_x [(e1²+e2²+(e1+e2)²)/3] + λ ||W||²_F.

Голова d=XW+b, bias не регуляризуется. λ имеет другой смысл и масштаб,
чем AdamW weight decay предыдущего опыта. Сетка:
**0, 1e−8, 1e−7, 1e−6, 1e−5, 1e−4, 1e−3, 1e−2, .1**. Всего 18 моделей.

Один eigensolve центрированной XᵀX/N используется для обоих loss и всех λ.
При λ=0 применяется псевдообратная с относительным cutoff=1e−12; bias
восстанавливается из средних. При λ>0 решается соответствующая ridge-задача.
При нулевой регуляризации обе цели имеют одинаковое least-squares решение
(с точностью численной арифметики). Третья пара не добавляет labels, но
меняет взвешивание ошибок и действие общей L2-регуляризации.

Каждый вариант калибрует policy отдельно на gold-free calibration. Costs
остаются K={32,64,128} плюс один DLM forward на признаки; общий offset
utility на выбор K не влияет. Основные B=48/64/80. Независимый baseline
подбирается при том же фактическом полном NFE/cost cap.

## Выбор и проверка

Те же четыре фиксированных question folds (seed 9144). На selection-вопросах
используются только est; на оставшейся четверти — eval. Проверяем правила:

- выбор λ внутри каждой семьи по MSE всех трёх пар либо по routing gain;
- совместный выбор семьи и λ по тем же двум критериям;
- фиксированный BCE control.

**Основное заранее заданное сравнение — `joint_routing` против BCE control.**
Остальные правила — диагностики. Критерий MSE одинаков для обеих семей:
средняя ошибка всех трёх разностей. При точном равенстве критерия выбирается
большее λ, затем имя семьи. Routing gain усредняется по B48/64/80.

Independent utilities оцениваются только по est selection-вопросов; смесь
подбирается под gold-free фактический NFE оцениваемой policy на assessment.
Held-out ответы не используются ни в выборе, ни в калибровке. Full-dev
кривые описательные и не служат независимой оценкой выбранного максимума.
Foldwise baseline может отличаться от full-dev из-за других вопросов для
оценки independent utilities.

Bootstrap resamples вопросы условно на моделях, calibration и уже выбранных
fold-конфигурациях. Он не повторяет выбор внутри bootstrap. Dev уже
участвовал в исследовании: даже crossfit не заменяет официальный test.
Прямая регрессия может переобучить шумные разности; улучшение не предполагается.
Меняются и loss, и класс функций: линейная регрессия gains отличается от
разности sigmoid двух линейных logits. Поэтому результат не будет чистой
абляцией только loss.

## Артефакты и resume

- `report.md`, `analysis.json`, `comparison.csv`: grid и held-out сравнения;
- `plots/direct_gain.png`: gain/MSE по λ и held-out отличия от BCE;
- `models/*/`: coef/intercept, train/dev/calibration relative scores,
  policies, ошибки и ranking разностей, per-question allocations/gain;
- `baseline/`: metrics, policies, per-question результаты BCE;
- `crossfit.json`, `crossfit_per_question.npz`, `folds.json`: все выборы и IDs;
- `identity.json`, `environment.json`, `study.json`: hashes, версии, статус.

В метриках есть доля relative scores с размахом >1 — диагностический признак
физически невозможных разностей вероятностей. Они не исправляются скрытым
clipping. Absolute BCE для relative scores не считается.

Повторить команду для resume. Готовые модели валидируются и переиспользуются;
незавершённые пересчитываются, анализ повторяется. При изменении кода/config
использовать новый output. Сетка меняется через
`--set 'router.gain_ridge_lambdas=[0.000001,0.00001,0.0001,0.001]'`.

Ожидаем несколько минут: один CPU eigensolve, 18 двухвыходных моделей,
calibration и LP/bootstraps. Это оценка до полного серверного запуска.
Runtime routed sampling для новой головы пока не входит в этот эксперимент;
качество измеряется на общей сохранённой dev-таблице.
