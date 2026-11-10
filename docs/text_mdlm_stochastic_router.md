# Большой router sweep для stochastic MDLM, T=1

## Запуск

На `mlspace4`, в tmux:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_mdlm_stochastic_router.sh
```

По умолчанию используются четыре видимые GPU, Python
`outputs/text_backend_validation/venv/bin/python` и output
`outputs/text_mdlm_stochastic_router`. Переустановка среды не нужна.
MDLM не загружается, новая генерация и extraction не выполняются: используются
готовые `outputs/text_mdlm_stochastic_dataset_s64` и features из
`outputs/text_mdlm_router`. На GPU обучаются только маленькие головы.

Проверка входных файлов на CPU, без обучения:

```bash
bash scripts/run_mdlm_stochastic_router.sh outputs/text_mdlm_stochastic_router --check-only
```

Та же основная команда продолжает прерванный sweep. Полностью готовые траектории
пропускаются. Незавершённая траектория переигрывается с начала и проверяет совпадение
уже сохранённых весов. При этом данные не генерируются повторно.
Если число доступных карт изменилось, можно продолжить, например, на одной:

```bash
bash scripts/run_mdlm_stochastic_router.sh outputs/text_mdlm_stochastic_router --devices 0
```

Не меняйте код, библиотеки или гиперпараметры во время sweep; для другой сетки
нужны отдельные config/output. `MDLM_ROUTER_CONFIG` переопределяет путь к YAML.

## Данные и отбор

- Train4096, S64: soft utility targets — средние 64 бинарных исходов на каждом K.
- Legacy512, est64: отбор гиперпараметров и эпох, общих для трёх seeds.
- Calibration512: только predictions на вопросах, без gold, для настройки цены compute.
- New1536, eval128: оценка замороженного выбора. Отдельно сохраняются legacy и combined2048.
- Официальный test не используется. Dev уже участвовал в исследовании Phase0;
  выводы остаются development evidence.

Проверяются hashes labels/features, полный frozen snapshot, IDs и порядок,
checkpoint, tokenizer, prompt, numerical settings и формула pooling.
Features стандартизуются по среднему и SD только train4096. Эти параметры сохраняются
для инференса. Сама MDLM остаётся замороженной.

В `selection.json` фиксируются победители пяти семейств и общий победитель.
Критерий — средний gain на legacy est при B48/64/80, с учётом actual total NFE и
усреднением по трём заранее заданным seeds. Точные ничьи разрешаются более ранней
эпохой, меньшим числом параметров, затем ID варианта. Только после сохранения
selection загружается dev eval128. Это ограничивает подгонку к new1536, но не
устраняет переобучение отбора на legacy512 при большой сетке.

## Сетка

120 neural variants, каждый в трёх seeds: **360 траекторий**, 9 checkpoints
`1,2,5,10,20,50,100,200,400`, итого **3240 neural checkpoints**.
Дополнительно 16 детерминированных ridge-моделей. Всего 1096 конфигураций
«вариант + эпоха» для сравнения на legacy. Seeds не выбираются по качеству.

| Семейство | Настройки | Вариантов |
|---|---|---:|
| Linear utilities | BCE, MSE, pure gain, BCE+gain α=0.25/1/4; WD=0.001/0.01/0.1/1 | 24 |
| Linear direct gains | Adjacent / all-pairs MSE; те же 4 WD | 8 |
| MLP utilities | h=8/16/32/64; dropout=0/0.2/0.5; WD=0.01/0.1; BCE/MSE/BCE+gain α=1 | 72 |
| MLP direct gains | h=16/32; dropout=0/0.5; WD=0.01/0.1; adjacent/all-pairs | 16 |
| Ridge direct gains | Adjacent/all-pairs × 8 λ от 0 до 1 | 16 |

Linear — одно аффинное преобразование. MLP — LayerNorm → Linear → GELU → Dropout
→ Linear. Для neural heads: AdamW, learning rate 0.001, batch256. Все траектории
имеют фиксированные 400 эпох без early stopping; эпоха выбирается после обучения.
Dropout выключен при расчёте predictions и policy.

Для utility heads выход `p=σ(logits)` из трёх компонент:

- BCE: средняя binary cross entropy с soft labels.
- MSE: средняя `(p-u)²`.
- Gain: средняя squared error всех трёх попарных разностей utility.
- BCE+gain: BCE + α × gain.

Для direct heads выход — два signed числа `d1,d2`, без sigmoid. Targets —
`u64-u32`, `u128-u64`. Adjacent MSE усредняет две squared errors; all-pairs MSE
добавляет ошибку суммы `(d1+d2)-(u128-u32)` и усредняет три ошибки.
Относительные scores `[0,d1,d1+d2]` согласованы тождественно; отдельный consistency
loss и неотрицательность приростов не нужны. Это другой function class относительно
разности двух sigmoid utilities.

Ridge использует существующий float64 solver: mean specified pair MSE +
λ‖W‖², свободный intercept. Путь regularization считается без SGD/seeds.

## Policy и метрики

Одна и та же policy для всех голов: `argmax_K(score(x,K)-λK)`, цена λ подбирается
на calibration predictions. На границе допускается смесь двух цен. Признаковая
MDLM стоит **один дополнительный NFE**, поэтому сравнение при B64 означает
доступный sampling compute около 63. На dev средняя стоимость может дрейфовать
от calibration cap; сравниваем при фактическом compute.

Independent выбирает смесь K по фиксированным legacy-est средним и получает весь
бюджет без feature overhead. Oracle использует per-question est64 и оценивается на
eval128; это finite-est approximation, не binary perfect-information ceiling.

Сохраняются accuracy, matched-compute gain, K fractions, utility/pair MSE,
корреляции прогнозируемых и eval-приростов и eval gains по предсказанным квинтилям.
Для pair MSE есть оценка additive eval noise floor из бинарных rollout;
noise-corrected MSE может быть отрицательной из-за ошибки оценки, не обрезается.

5000 paired bootstrap повторов по вопросам, seed9143; independent заново
сопоставляется фактическому compute каждого bootstrap draw. Интервалы условны на
обученных моделях, seeds, отборе и calibration; seeds/rollouts не считаются
дополнительными вопросами. Три seed-router оцениваются отдельно с усреднением
метрик, это не ensemble predictions. Основная разность — средний gain по
B48/64/80. Обратные кривые compute-for-accuracy описательные; NFE ratio не latency speedup.

Сравнение в этом sweep — с independent того же T1 sampler. Сопоставление с greedy
и другими температурами требует отдельного сравнения после фиксации router.

## Артефакты

- `run.log`, `workers/rank*/worker.log`: общий прогресс и обучение на каждой GPU.
- `identity.json`, `plan.json`, `config.resolved.json`: полный протокол и hashes.
- `heads/<group>/seed_<seed>/epoch_<epoch>/`: weights, legacy/calibration
  predictions, train/legacy diagnostics и history. New predictions для всех
  1096 кандидатов не вычисляются.
- `selection.json`: полный ranking на legacy и замороженные победители.
- `selected_routers.json`: deployable weights references, calibration prices и seeds.
- `normalization.npz`: train-only преобразование features.
- `analysis.json`, `report.md`, `per_question.npz`, `selected_predictions.npz`,
  `bootstrap_*.npz`: восстановимые результаты.
- `plots/{legacy,new,combined}_frontier.png`: accuracy/NFE, matched gain,
  compute-for-accuracy.
- `plots/*_allocations_diagnostics.png`: выбранные K и сигнал прироста в квинтилях.
- `plots/selection_trajectories.png`: legacy gain/pair MSE в зависимости от эпох.

```bash
tail -f outputs/text_mdlm_stochastic_router/run.log
# Пример подробного лога:
tail -f outputs/text_mdlm_stochastic_router/workers/rank0/worker.log
```
