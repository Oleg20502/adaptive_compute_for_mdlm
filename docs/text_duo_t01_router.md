# DUO: три сетки роутера, первый forward при t=1

Первый запуск извлекает общие признаки, обучает головы и делает предварительную
табличную оценку. Он не запускает финальные routed-генерации S128.

## Запуск на четырёх H100

В tmux на `mlspace4`:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
git pull --ff-only
bash scripts/run_duo_t01_router.sh
```

Используется существующий `outputs/text_backend_validation/venv/bin/python`.
Новые зависимости не устанавливаются. Output: `outputs/text_duo_t01_router`.
Повтор той же команды продолжает запуск; логи отдельно у каждого rank.
CPU-проверка подготовки, без модели, признаков и обучения:

```bash
bash scripts/run_duo_t01_router.sh outputs/text_duo_t01_router --check-only
```

Режим `--check-only` закрепляет preparation и identity, поэтому менять настройки
после него нужно с новым output. Devices не входят в identity; batch jobs и RNG
seeds признаков фиксируются независимо от назначения rank. Не обновляйте код
посреди запуска. Частично записанный feature shard восстанавливается; повреждённый
завершённый shard вызывает ошибку. Незавершённая траектория головы воспроизводится
с начала и проверяет совпадение уже сохранённых weights, завершённые пропускаются.

## Данные и признаки

- Train4096/S128 из `outputs/text_duo_t01_train4096_s128`.
- Готовые dev2048 est256/eval128 и calibration512; официальный test не читается.
- Замороженные DUO T0.1, tokenizer, prefix, numerical settings — из train dataset.
- Три сетки: **8/16/32**, **8/16/32/64**, **16/32/64**. Берём нужные столбцы
  одних и тех же labels; baseline и oracle строятся для каждой сетки отдельно.

Признаки извлекаются из реального первого ancestral forward: sampler создаёт
uniform prior, фиксирует prefix, использует **t=1** и соответствующую
`sigma=-log(alpha(1))`. Pooling — среднее последних hidden states по токенам
вопроса, без BOS/separator/suffix, затем L2 normalization. Модель в eval mode,
EMA и strict loading проверяются существующим backend. Metadata каждой GPU
должны совпасть с backend metadata labels до извлечения признаков.

Используется четыре независимых начальных состояния на вопрос, batch64,
seed10501. Всего 26 624 sample-forwards, 416 batch jobs. Для всех трёх сеток
это один кеш. Resume не требует повторной загрузки модели, если все feature
shards готовы. Шарды содержат только признаки и IDs, не огромные token logits.

Каждая эпоха головы проходит все четыре feature-варианта с одинаковой средней
utility-целью вопроса. Это аугментации **4096 вопросов**, не 16 384 независимых
наблюдения. Такой вариант отличается от случайного выбора одной аугментации
на эпоху: число gradient updates в эпохе в четыре раза больше. Standardization
использует только train feature rows; веса вопросов одинаковы.

В future routed inference первый forward входит в выбранный K: его logits
можно использовать для первого перехода после выбора бюджета. Код feature
helper возвращает живой кеш состояния/logits/RNG до перехода; в этом запуске
кеш освобождается после получения признаков. Полное routed continuation и
его GPU smoke будут отдельным следующим этапом. **+1 NFE здесь не добавляется**
при описательной оценке того алгоритма, который будет переиспользовать forward.
Это не утверждение о замеренной latency: реального routed sampling пока нет.

## Sweep

По **60 neural-конфигураций на сетку**, три seeds7101/7102/7103:

- Linear: BCE, utility MSE, pairwise gain MSE, BCE+gain с alpha0.25/1/4,
  direct adjacent и direct all-pairs MSE; weight decay0.01/0.1.
- MLP hidden32/64: BCE, MSE, BCE+gain; dropout0/0.1/0.3,
  weight decay0.01/0.1. Дополнительно direct losses для hidden32,
  dropout0/0.3 и обоих weight decay.
- Checkpoints: 1/2/5/10/20/50/100/200 эпох. AdamW lr0.001, batch256.
- Signed ridge controls: adjacent/all-pairs, семь lambda от0 до1.

Всего **540 neural trajectories**, **4320 checkpoints** и 42 ridge controls.
Feature jobs и neural trajectories распределяются между четырьмя GPU.
Ridge, selection, LP oracle и bootstrap выполняются на CPU. Расходы на запись
checkpoints и CPU-анализ могут быть заметными; время полного sweep ещё не
измерено. Это не повтор длительной генерации 2 млн ответов.

Direct head предсказывает соседние разности; scores восстанавливаются как
`[0,d1,d1+d2,...]`. Нет sigmoid, требования монотонности или лишнего consistency
loss. All-pairs loss сравнивает все попарные разности восстановленных scores.
BCE использует среднюю долю correct по train S128 как soft target.

## Выбор и предварительная оценка

Общие selection caps **B20/24/28** лежат внутри диапазона всех трёх сеток.
Это отдельная настройка этого sweep, не прежние oracle primary B16/24/32/48;
средние gain между этими сводками нельзя сравнивать как одну метрику.

Для каждого seed и cap compute price калибруется по calibration512 predictions
без gold, overhead0. На legacy512 est256 усредняем matched-cost gain по caps,
seeds и четырём feature draws, выбираем конфигурацию/эпоху. Сохраняется общий
победитель и лучшие linear/MLP/ridge. Это отдельные seed-роутеры, не ensemble
и не выбор наиболее удачного seed. Выбор всех трёх сеток фиксируется до
оценки новых вопросов по eval.

Оценка: legacy512, new1536, combined2048; полный диапазон каждой сетки с шагом2.
Independent строит общую смесь K по legacy est means и сопоставляется с
фактическим mean NFE роутера. Finite-est oracle строится по est каждой когорты
и оценивается по eval. По 5000 paired bootstrap replicates вопросов; heads,
calibration и выбор условно фиксированы. Seeds и feature draws не считаются
независимыми вопросами.

**Это preliminary utility-table proxy.** Utility усреднена по sampler noise,
тогда как features и выбор K зависят от конкретного начального шума. Табличная
оценка не измеряет корреляцию выбранного K с успехом именно этой траектории.
После выбора голов нужен отдельный реальный routed eval dev2048/S128 для каждой
сетки и выбранного budget, с matched independent и переиспользованием forward.
До него не называем табличный gain окончательным качеством deployed router.

## Артефакты

В корне: identity/config/frozen_data, feature_plan, atomic feature_shards,
features.npz/ready, plan/study, rank logs. В каждой из трёх подпапок:

- `normalization.npz`, heads с weights/predictions/diagnostics/history;
- `selection.json`, `selected_routers.json` с calibration policies и hashes;
- `analysis.json`, bootstrap counts/gains, fixed-K и oracle curves;
- `legacy_frontier.png`, `new_frontier.png`, `combined_frontier.png`.

Агрегаты и графики восстанавливаются повтором команды из сохранённых features
и heads без повторной генерации ответов или feature forwards. Все исходные
датасеты читаются под shared lock и не изменяются.

CPU-проверки:

```bash
python -m pytest tests/test_text_duo_router.py tests/test_text_duo_dataset.py \
  tests/test_text_multigpu_dataset.py tests/test_text_duo.py \
  tests/test_text_stochastic_router.py tests/test_text_greedy_router_sweep.py -q
```

Полный mock smoke проверяет все три сетки, training/selection/eval, gold-free
requests, отсутствие +1 NFE, восстановление feature/head checkpoint и source
immutability. Искусственная torch-модель проверяет t1, sigma, uniform noise,
prefix clamping, один forward и seed reproducibility. Реальный H100 smoke
feature recipe выполняет пользователь запуском pipeline; агент GPU не запускает.
