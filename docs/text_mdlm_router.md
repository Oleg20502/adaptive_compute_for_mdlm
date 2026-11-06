# Роутеры для greedy MDLM

Обучаются два независимых роутера: с действиями **K32/64/128** и
**K32/64/128/256**. MDLM и deterministic confidence decoder заморожены.
Для обеих веток один раз собираются train4096/S1 и признаки вопросов.
Настройки генерации, checkpoint, tokenizer и scorer наследуются из готового oracle.

## Запуск на mlspace в tmux

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-mdlm-router-study \
  --config configs/text_mdlm_router.yaml \
  --source-root outputs/text_mdlm_oracle_k256 \
  --output outputs/text_mdlm_router --resume \
  2>&1 | tee -a outputs/text_mdlm_router.log
```

Новые зависимости не нужны. Существующие oracle outputs не меняются.
GPU-запуск выполняет пользователь.

Из скорости завершённого dev2048 ожидаются **46–50 минут на новые labels**,
затем ориентировочно 5–15 минут на признаки, головы и оценку. Общий ориентир —
**около часа**; это экстраполяция прежних измерений на H100.

## Что выполняется

1. Проверяются hashes исходного oracle, checkpoint, tokenizer, decoder и IDs.
   Сохраняются прежние непересекающиеся train4096, calibration512, legacy512 и
   new1536. Official test не читается.
2. Вычисляются признаки замороженного MDLM: один forward, mean pooling последнего
   hidden по позициям вопроса и L2 normalization. Размерность — 768. Encoder получает
   только ID и вопрос; suffix заполнен MASK. Признаки кэшируются для всех splits.
   Encoder проверяется до длительного сбора train labels.
3. Генерируются **4096 × 4 = 16 384** greedy outputs, по одному на вопрос/K.
   Используются batch64, persistent generator, параллельный Landlock/seccomp scorer
   и атомарные shards. Для первой ветки берутся первые три колонки этой таблицы.
4. Обучаются **13 конфигураций × 2 сетки × 3 seed = 78 траекторий**, по 200 эпох.
   Сохраняются checkpoints на эпохах 10/25/50/100/200: всего 390 моделей.
   Early stopping и возврат к checkpoint с лучшим BCE отключены.
5. Отдельно для каждого набора K выбираются настройки и эпоха по legacy512:
   средний matched-compute gain по трём seed и бюджетам 48/64/80.
   Выбор записывается в `selection.json` до оценки на new1536.
6. На new1536 оцениваются выбранные linear, MLP, общий победитель,
   победители каждого семейства head/loss и фиксированный linear BCE control.
   Полная сетка кандидатов оценивается только на legacy.

## Варианты голов и losses

Linear: `768 → M`. MLP:
`LayerNorm → Linear(hidden) → GELU → Dropout → Linear(M)`.
После logits применяется sigmoid; M равен 3 или 4.
AdamW: learning rate 0.001, batch128; seeds 7101/7102/7103.
Головы используют float32 с highest matmul precision.

| Head | Loss | Настройки | Конфигураций |
|---|---|---|---:|
| Linear | BCE | weight decay 0.001/0.01/0.1 | 3 |
| Linear | Utility MSE, BCE+gain, gain-only | decay 0.01 | 3 |
| MLP | BCE | hidden16/32 × dropout0.1/0.5, decay0.1 | 4 |
| MLP32 | Utility MSE, BCE+gain, gain-only | dropout0.5, decay0.1 | 3 |

Пусть `p = sigmoid(logits)`, а `y ∈ {0,1}` — результат greedy decoder.

- **BCE:** средняя binary cross entropy по вопросам и K.
- **Utility MSE:** среднее `(p − y)²`.
- **Gain MSE:** среднее `((p_j − p_i) − (y_j − y_i))²` по всем парам `i < j`.
- **BCE+gain:** BCE + Gain MSE, коэффициент 1.
- **Gain-only:** только Gain MSE. Абсолютные p не считаются откалиброванными
  вероятностями; основные diagnostics — pair MSE и routing gain.

При трёх и четырёх выходах используются соответственно 3 и 6 пар.
Разности одних utility outputs транзитивны по построению.
Повторные генерации для получения labels здесь не нужны: decoder детерминирован.
Неопределённость переноса на другие вопросы сохраняется.

Фиксированный control — linear BCE, decay0.001, epoch200. При изменении сетки
он использует минимальный linear BCE decay и последний checkpoint.
Модели выбираются отдельно для каждого action set: сравниваются настроенные
процедуры, поэтому разница между ними включает различия выбранных настроек.

## Compute и статистика

Цена compute калибруется по predictions на отдельных calibration512 **без gold**.
Действие выбирается по `argmax[p_K(x) − lambda × K]`; между соседними ценами
допускается смесь для достижения cap. При ничьей выбирается меньший K.
**Один NFE на encoder включён в стоимость роутера.** Cap соблюдается на
calibration set; на dev фактический mean NFE может отличаться.

Общий comparator для обеих веток — independent с четырьмя действиями, выбранный
по средним legacy utilities. Он сопоставляется с фактическим полным mean NFE
каждой policy. Сейчас на legacy K256 хуже K128, поэтому independent совпадает
с трёхдействийным; код не предполагает этого заранее.

Выбор настроек: средний legacy gain по трём seed и caps48/64/80. Ничьи разрешаются
в пользу более ранней эпохи, меньшей головы, большей регуляризации и group ID.
New outcomes не используются для выбора настроек, эпохи или seed. Эти cohorts
уже анализировались в Phase0 и остаются development data; official test нужен
после фиксации метода.

5000 paired bootstrap повторов по вопросам, условно на обученных головах,
выборе и calibration. В каждом повторе пересчитывается actual mean cost и под
него заново подбирается independent смесь по **фиксированным legacy utilities**.
Переобучения голов и выбора лучшей конфигурации внутри bootstrap нет.
Counts сохраняются для воспроизводимости между сборками NumPy.

Три основных контраста на new1536:

1. Selected против tuned linear BCE без K256.
2. То же с K256.
3. Selected с K256 против selected без него.

Сохраняются обычные и simultaneous 95% CI для этих трёх сравнений.
Seed std показывает разброс трёх отдельных роутеров. Отчёт усредняет их качество,
а не predictions ансамбля. `default_seed=7101` заранее фиксирован для экспорта.
Oracle recovery — отношение point gain к retrospective oracle gain при
сопоставимом compute. Oracle знает бинарные outcomes и не оплачивает encoder.
Обратные compute-for-accuracy кривые — описательные point estimates с возможностью
использовать fixed K без encoder. NFE savings не означают измеренное ускорение latency.

## Результаты и продолжение

Основные файлы в output:

- `identity.json`, `config.resolved.json`, `study.json`, `environment.json`.
- `frozen_data.json`, `legacy_labels.npz`, `train_labels/labels.npz/json`,
  исходные `train_labels/samples` и `scores`.
- `features/dlm/features.npz`, `features/dlm/metadata.json`, `data_ready.json`.
- `heads/{k128,k256}/…`: weights, predictions, policies, history и hashes каждого
  checkpoint. Candidate predictions содержат train/legacy/calibration.
- `selection.json`: legacy scores всех кандидатов и зафиксированный выбор.
- `selected_routers.json`: два победителя, пути к weights, K, encoder identity,
  seed и calibrated policies для всех budgets.
- `selected_predictions.npz`, `selected_policies.json`, `per_question.npz`,
  `bootstrap_{legacy,new,combined}.npz`, `analysis.json`, `report.md`.
- `plots/`: frontier, gain, head_comparison, selection_curves, compute_for_accuracy,
  compute_savings, allocations, budget_transfer.

Продолжение — та же команда с `--resume`. Готовые labels/features/heads пропускаются.
Незавершённая training trajectory обучается заново; её уже сохранённые checkpoints
должны воспроизвестись. Изменение настроек или кода требует нового output.

Дополнительные эксперименты с головами могут использовать готовые labels/features:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-mdlm-router-study \
  --config configs/text_mdlm_router.yaml \
  --source-root outputs/text_mdlm_oracle_k256 \
  --set mdlm_router.cache_root=outputs/text_mdlm_router \
  --output outputs/text_mdlm_router_followup --resume
```

Нужные `mdlm_router.*` и `router.*` overrides задаются до первого запуска в новый
output. Кэш должен иметь совместимые N, source и encoder recipe; проверяются
hashes и IDs. Для меньшего первого сбора есть `--set mdlm_router.train_questions=2048`;
по умолчанию используются 4096. Настройки генерации наследуются из готового oracle.

Графики восстанавливаются из `analysis.json` функцией
`adaptive_text.mdlm_router_plots.plot` без DLM/GPU. Для inference используются
сохранённые weights, тот же frozen encoder, `adaptive_text.router.models.predict`
и calibrated policy из manifest.
