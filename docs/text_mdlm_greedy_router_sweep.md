# Расширенный greedy MDLM router sweep

Запуск на `mlspace4` в tmux:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_mdlm_greedy_router_sweep.sh
```

Две последовательные серии на четырёх GPU: `k128` и `k256`. В каждой те же
120 neural вариантов × 3 seeds, 9 checkpoints (1/2/5/10/20/50/100/200/400),
16 ridge-контролей, AdamW/lr0.001/batch256, что и в broad stochastic T1 sweep.
Сетка K3 и сетка K4 обучают отдельные головы на общей исходной таблице.

Всего: 720 neural траекторий, 6480 neural checkpoints и 32 ridge-модели.
Предыдущий stochastic sweep занял12мин на этом сервере; ориентир для двух greedy
sweep — 25–35мин, без гарантии времени. Только heads, повторная генерация и
загрузка базовой MDLM не нужны. Исходные greedy experiments не изменяются.

Источник: `outputs/text_mdlm_oracle_k256` (dev binary table),
`outputs/text_mdlm_router` (train4096 labels и все frozen features).
Проверяются hashes, IDs, неизменность splits, checkpoint, tokenizer, prompt,
attention/precision и pooling. Features стандартизуются по train4096, как в
stochastic sweep. Бинарная utility greedy является точным исходом выбранного
детерминированного decoder; фиктивные повторные rollout не добавляются.

Семейства: linear utilities BCE/MSE/gain/BCE+gain(α0.25/1/4), MLP h8/16/32/64
(dropout0/0.2/0.5), прямые signed adjacent/all-pairs gains и ridge. Для K4 direct
head выдаёт три соседних прироста; scores восстанавливаются cumsum с нулевым
первым score. All-pairs MSE включает все шесть пар, ridge решает ту же
регуляризованную objective в float64. Sigmoid используется только для utility heads.

Выбор variant/epoch усредняет gain по seeds на legacy512 и B48/64/80.
Calibration512 использует только predictions без gold. Новые dev labels читаются
только после selection.json. New1536 уже участвовал в предыдущих исследованиях;
это дальнейшая adaptive development validation, не новая независимая проверка.
Официальный test не используется.

Common independent имеет четыре действия для обеих сеток, fit по legacy512;
сравнения matched к фактическому mean NFE каждой policy, включая +1 feature NFE.
На dev бюджет может отличаться от cap на calibration. Oracle — бинарный
ретроспективный perfect-information ceiling, без feature overhead. Его определение
отличается от stochastic expected-utility oracle. Eval noise floor для greedy=0.
Bootstrap:5000 paired question draws, условно на моделях/выборе/calibration;
seed-average отдельных deployed policies, не ensemble predictions.

Выход: `outputs/text_mdlm_greedy_router_sweep/k128` и `/k256`:
weights/predictions по checkpoints, selection.json, analysis.json, report.md,
selected_routers.json, normalization.npz, paired bootstrap, per-question metrics,
accuracy/gain/inverse curves, allocations и learning curves. `k128.json/k256.json`
в корне фиксируют два конфига. Полная сетка — `configs/text_mdlm_greedy_router.yaml`.

Прогресс:

```bash
tail -f outputs/text_mdlm_greedy_router_sweep/k128.log
# После первой серии:
tail -f outputs/text_mdlm_greedy_router_sweep/k256.log
# Подробности обучения:
tail -f outputs/text_mdlm_greedy_router_sweep/k128/workers/rank0/worker.log
```

Продолжение — той же командой; готовые trajectories проверяются и пропускаются,
незавершённые воспроизводятся с проверкой уже сохранённых checkpoints.
Проверка CPU-only без обучения:

```bash
bash scripts/run_mdlm_greedy_router_sweep.sh outputs/text_mdlm_greedy_router_sweep --check-only
```

При другом числе карт добавьте `--devices 0` или `--devices 0,1`.
Один и тот же output требует прежней конфигурации/кода/версии torch; устройства
можно менять, численные режимы CPU/CUDA — только с новым output.

Shared training modules обобщены с трёх на четыре K и покрыты CPU-регрессиями.
Старые stochastic artifacts остаются пригодны для анализа; повторный запуск старого
sweep новым кодом требует нового output из-за изменения code hashes.
