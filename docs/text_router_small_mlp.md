# Маленькие MLP на сохранённом train4096 × S128

Команда `run-router-small-mlp` использует те же проверенные labels/features и linear-контроль, что завершённый CatBoost experiment. TinyGSM и расширение train остаются на паузе. Генератор не загружается, новых rollout, признаков, API-запросов или зависимостей нет. Нужен существующий полный factorial источник на сервере.

Архитектура: `LayerNorm(768) → Linear(768,h) → GELU → Dropout(0.1) → Linear(h,3) → sigmoid`. Это прежняя MLP-архитектура с меньшей шириной: h16 даёт13891 параметр,h32 —26243, вместо100355 уh128 (linear2307). LayerNorm обучаемый. Base IDLM остаётся frozen, features уже извлечены.

Обучение — тот же binomial BCE по soft targets successes/128, без L_gain. AdamW lr=.001,batch128; weight decay применяется ко всем параметрам как в существующем neural_fit. Сетка decay=.001/.01/.1; три прежних seed7101/7102/7103. Полные траектории до400эпох с checkpoints25/50/100/200/400, без early stopping и без восстановления best-state. Пять checkpoints — реальные состояния одной траектории. Предсказания в callback не изменяют training RNG. Итого18траекторий,90checkpoints.

Dropout фиксирован0.1, чтобы не добавлять ещё одно измерение поиска. Width128 на новом train и residual-архитектуры в этот запуск не входят. Оптимальный размер или регуляризация заранее не утверждаются.

## Выбор и оценка

Для каждого hidden size выбирается максимум среднего routing gain на старомest512 по трёмseed и бюджетам48/64/80. По тому же критерию выбирается один общий победитель среди обоихразмеров. Tie break: раньшеepoch,меньшеhead,большеdecay. Все решения записываются в неизменяемый `selection.json` **до чтения outcomes новой dev**. Old-est BCE/MSE — диагностика, не дополнительные правила выбора.

Основной контраст: global selected MLP против сохранённой linear BCE epoch200 на new1536dev,eval128/K. Отдельные победителиh16/h32 и legacy512/combined2048 — вторичные результаты. Общий selected совпадает с одним из width-winners и не является дополнительной независимо обученной моделью. Новаяdev уже использовалась для исследования; официальныйtest не используется.

Policies строятся на отдельной gold-free calibration512. Independent выбирается только по старомуest и сравнивается при фактическом среднем полномNFE каждой политики, включая1NFE на DLM features. Разница gains над matched-independent не является прямой разницей rawaccuracy двух heads при общем фиксированномNFE. Стоимость самой маленькой головы вNFE не включается; этот запуск не измеряет end-to-end latency.

Bootstrap5000,seed9143,парно по вопросам,условно на обученныеheads/calibration. Сохраняются обычные95%CI и дополнительные одновременные интервалы по selected-width контрастам внутри когорты; globalwinner дублирует одну из ширин и не расширяет множество уникальных сравнений. Это не поправка на всю историю исследования.

## Запуск на mlspace

Код/данные лежат в общем сcloud файловом пространстве. Основная конфигурация использует CUDA для обучения только голов. Зависимости уже есть в прежней среде:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-small-mlp \
  --config configs/text_router_small_mlp.yaml \
  --source-root outputs/text_train_factorial \
  --output outputs/text_router_small_mlp \
  2>&1 | tee -a outputs/text_router_small_mlp.log
```

В tmux,безnohup. Ориентир — минуты/десятки минут, это не измеренный benchmark полного запуска; после каждогоcheckpoint выводится прогресс. При прерывании повторить ту же команду. Законченные траектории проверяются поhashes и переиспользуются; частично завершённыйseed/config пересчитывается с начала. Optimizer-state resume не применяется. Новый config/код/inputs требует новогоoutput. До начала обучения проверяются исходные tables/features/control,ID alignment и отсутствиеtrain/dev/calibration overlap.

Для CPU можно задать `--set router.device=cpu` с отдельнымoutput. Основной запуск наGPU использует существующие функции neural_fit/predict; CatBoost не требуется, хотя общий read-only data loader и математические helpers переиспользованы. Toy-код не импортируется.

## Результаты

- `runs/h*_wd*/seed_*/epoch_*/`: numpy-weights безpickle,predictions(train/legacy/new/calibration),calibration policies,history,BCE и pairwiseMSE/Spearman diagnostics,число параметров.
- `model_index.json`, `selection.json`: конфигурации и все old-est criteria,выборпоразмерам и общийвыбор.
- `analysis.json`, `per_question.npz`: utility diagnostics выбранныхмоделей,accuracy/gain/NFE/K-fractions длякаждогобюджета/seed,парные иодновременныеCI,per-questiongain втрёхкогортах.
- `report.md`, `comparison.png`, `selection_curves.png`: сводка,сравнениесlinear икривыевыборапостаромуest.

Повторный запуск завершённого исследования пересоздаёт оценку/графики изсохранённыхчисел без обучения. Новыеdev-outcomes приэтом не влияют навыборpolicy. Поисковая сетка нановойdev не оценивается целиком: оцениваются зафиксированныеwidth-winners иglobalwinner.
