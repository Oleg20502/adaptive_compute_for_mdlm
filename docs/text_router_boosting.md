# CatBoost на замороженных IDLM-признаках

Источник — завершённый `outputs/text_train_factorial`: крупнейшая таблица N4096,S128,K32/64/128 и сохранённые DLM embeddings768. Новые данные, признаки, rollout и API-запросы не создаются. TinyGSM и расширение train остаются на паузе.

## Постановка

Основной вариант BCE: три независимых `CatBoostClassifier(loss_function="CrossEntropy")`, target каждого вопроса/K — число правильных ответов /128. Это тот же средний binomial BCE, что у linear при постоянномS. Labels не округляются и не размножаются в128 независимых строк. При инференсе sigmoid(raw margin) даёт вероятность для каждогоK.

Вторичная ветка gain: один `CatBoostRegressor(loss_function="MultiRMSE")` с двумя выходами d1=u64−u32,d2=u128−u64, общей структурой деревьев. Обучается сумма квадратов ошибок двух соседних разностей (MultiRMSE reports its square root). Routing scores=[0,d1,d1+d2]. Разность32→128 согласована автоматически. Нет sigmoid, clipping, неотрицательности или требования монотонности utility. BCE и ошибка абсолютных utility для этой ветки не интерпретируются. Ветка меняет и семейство предиктора, и loss, поэтому её преимущество нельзя приписывать только нелинейности.

Сетка: глубина2/4/6,L2=10/30,learning_rate=.03,border_count128,iterations1000, три seed7101/7102/7103. CPU8threads. Bayesian bootstrap/bagging_temperature1,random_strength1. Без early stopping и обращения к eval_set при fit. После одной траектории сохраняются предсказания на100/300/1000деревьев. Итого36 model-runs (72fit отдельных CatBoost-моделей),108 checkpoint-наборов predictions/policies. Глубина/регуляризация/число деревьев выбираются совместно, но одна конфигурация общая для трёх K и seed; нет независимого подбора лучшего checkpoint для каждой K.

Для каждой ветки отдельно выбирается максимум среднего routing gain по старому est512, трём seed и бюджетам48/64/80. При точном равенстве предпочитаются меньше деревьев, меньшая глубина, большийL2. Решение записывается в `selection.json` до чтения outcomes расширенной dev. Предсказания новых embeddings без outcomes при обучении разрешены. Новая dev не участвует в выборе. Utility MSE/BCE на старомest сохраняются как диагностика, но не создают дополнительные правила выбора.

Контроль — сохранённая sigmoid-linear BCE голова из крупнейшей factorial-таблицы, в основном запуске fixed epoch200, те же3seed. Новое обучение linear не требуется. Политики цены compute строятся на отдельной calibration512. Independent выбирается по старомуest и оценивается при фактическом среднем полном NFE каждой политики, включая1NFE на DLM features. Контрасты относятся к gains относительно matched-independent; raw accuracy разных роутеров при разных фактических NFE не является fixed-compute сравнением.

Первичный контраст: selected BCE boost минус linear на new1536eval128. Gain boost — вторичный. Legacy512/combined2048 — вторичные когорты. В report парные95%bootstrap CI по вопросам и дополнительные одновременные интервалы для двух веток внутри каждой когорты (5000повторов seed9143). Bootstrap условен на обученные головы/calibration. Официальный test не используется; new dev уже использовалась при разработке. Свежей независимой oracle-est таблицы на1536вопросах нет, доля восстановления oracle там не заявляется.

Проверяются исходные hashes, завершённость источников, IDs, encoder recipes и отсутствие train/dev/calibration пересечений. Predictions, CBM-модели и policies сохранены с hashes. Повторный запуск переиспользует законченные model-runs. Если прервана одна модель до завершения артефактов, она пересчитывается с начала; остальные не трогаются. Изменение конфигурации/входов/кода требует нового output. Выбор не пересчитывается по новым outcomes при повторном анализе.

## Окружение и запуск

Подготовлена отдельная `outputs/text_boosting_env` с CatBoost1.2.8, наследующая существующие библиотеки через system-site-packages. Исходная conda-среда не изменяется. Категориальных признаков нет; CatBoost здесь используется как регуляризованный ансамбль деревьев на плотных численных embeddings. PCA и новые признаки не добавлены.

В tmux на cloud (CPU, H100 не нужен):

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_boosting_env/bin/python -u -m adaptive_text run-router-boosting \
  --config configs/text_router_boosting.yaml \
  --source-root outputs/text_train_factorial \
  --output outputs/text_router_boosting \
  2>&1 | tee -a outputs/text_router_boosting.log
```

При необходимости уменьшить CPU-нагрузку: `--set boosting.threads=4` с новым output, если запуск уже начат. Время заранее не гарантируется: после каждого model-run выводится fit_seconds. Это существенно дешевле генерации labels; GPU не используется. Для повторного запуска команда та же, отдельный --resume не нужен.

## Артефакты

- `models/<family_depth_l2>/seed_*/`: полные1000-treeCBM модели, predictions и calibration policies для трёх checkpoints, train/old-est diagnostics и времяfit.
- `model_index.json`, `selection.json`: все конфигурации и зафиксированный выбор каждой ветки.
- `analysis.json`, `per_question.npz`: selected-family оценки по когортам, seed и бюджетам, парные интервалы, utility/gain diagnostics, распределенияK, per-question gains.
- `report.md`, `comparison.png`, `selection_curves.png`: итоговая таблица, new-dev сравнение с linear, диагностические кривые старогоest.
- `head_latency` в analysis: CPU median амортизированных ms/question для batch новойdev,5повторов после warmup. Для CatBoost время включает predict выбранного префикса деревьев и сборку scores; linear — NumPy forward. Исключены encoder, загрузка модели и генерация. Это не end-to-end request latency/speedup. Размер CBM относится к полным сохранённым1000деревьям, даже если выбрано меньше.

Все policies/числа можно восстановить из сохранённых predictions и таблиц; повторный запуск при завершённом train пересоздаёт анализ без fit. Числа latency могут меняться при повторном измерении; bootstrap/selection/quality остаются воспроизводимыми.
