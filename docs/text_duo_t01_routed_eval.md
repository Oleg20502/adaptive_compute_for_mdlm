# DUO: реальный routed eval на четырёх H100

Запуск проверяет три уже выбранные головы на **dev2048/S128**, с настоящим
выбором K после первого forward и продолжением той же траектории. Переобучения
и выбора новых гиперпараметров нет. Официальный test не используется.

В tmux на **mlspace4**:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
git pull --ff-only
bash scripts/run_duo_t01_routed_eval.sh
```

Существующий interpreter: `outputs/text_backend_validation/venv/bin/python`;
замена через `MDLM_PYTHON`. Зависимости не устанавливаются. Output:
`outputs/text_duo_t01_routed_eval`. После прерывания повторить ту же команду.
Незавершённые sample/score shards восстанавливаются, готовые проверяются.
Если осталось только scoring, модель не загружается.

CPU-проверка до старта (не загружает модель и не запускает генерации):

```bash
bash scripts/run_duo_t01_routed_eval.sh outputs/text_duo_t01_routed_eval --check-only
```

Она фиксирует preparation/identity. После начала не меняйте config/code;
для изменённого эксперимента нужен новый output.

## Что запускается

| Сетка | Зафиксированная голова |
|---|---|
| 8/16/32 | MLP64, BCE+gain, dropout0.3, wd0.1, epoch5, **seed7101** |
| 8/16/32/64 | Signed ridge all-pairs, lambda0.1 |
| 16/32/64 | Signed ridge all-pairs, lambda1 |

Seed7101 — первый заранее объявленный seed, не выбранный по новым outcomes.
Это одна отдельно используемая MLP, не ансамбль трёх seed heads. Старый proxy
содержит среднее трёх seeds; его нельзя ожидать побайтово или численно точно
воспроизвести этим single-seed deployment. Новые outcomes не меняют выбор головы.

Общие budgets: **B20/24/28**, т.е.9 точек. В каждой точке2048×128 router outputs
и столько же independent outputs. Итого **4 718 592** новых ответов. Batch64,
четыре persistent model workers в каждой фазе, 32 CPU scorer workers,
Landlock/seccomp и проверенный локальный scorer runtime включены.

Предварительная оценка: **21.85 часа** при60 scored outputs/s. Рабочий ориентир
**22–28 часов**, но regrouping, NFS/CPU contention, compilation и smoke могут
дать другое время. Это не измеренный benchmark нового runtime и не deadline.
Автоматически уменьшать S или останавливать запуск по времени код не будет.

## Реальный sampler и smoke

Первый forward — существующий feature helper: prefix + uniform prior,
t=1, соответствующая sigma, question-only hidden pooling. После применения
сохранённых normalization и head по прежней calibration policy выбирается K.

Затем batch разбивается по K. Для каждого поднабора копируются исходные xt,
prefix, lengths и первые logits. Upstream `sampler.step` получает обёртку модели,
возвращающую cached logits на первом вызове, затем настоящие forwards.
Формулы posterior, temperature0.1, float64 setting, сетка времени и финальный
noise-removal остаются upstream. Prefix проверяется после **каждого** перехода.

Измеряется один физический feature forward на sample и K−1 последующих;
проверяется weighted NFE всего batch, а для каждого ответа сохраняется actual K.
Никакого +1 feature NFE нет. Начальный шум общий между методами/сетками/budgets
при одинаковых question batches и rollout. Routing-price coin, assignment shuffle
и transition noise имеют отдельные явные seed streams. Порядок GPU не меняет jobs.
Изменение batch composition может менять численные результаты; jobs фиксированы.

Перед основной генерацией каждый GPU worker автоматически выполняет **smoke**:
на двух вопросах и K8/16/32/64 сравнивает cached continuation с некешированными
upstream шагами из того же xt и с тем же transition RNG. Требуются одинаковые
финальные tokens, K−1 дополнительных physical forwards в cached варианте и K
в uncached. Несовпадение останавливает запуск. Агент этот GPU smoke не запускал.

Собственные переходные RNG streams меняют соответствие численного seed ответу
относительно старой коллекции, сохраняя sampler distribution. Не требуется
побайтовое совпадение с прежними dev rollouts. Это новые независимые rollout
на той же когорте, кроме специально общих initial states методов этого запуска.

## Две фазы и independent

1. Все9 router stream: generation + scoring, atomic shards, итоговая таблица
   `routed/results.npz` с `reward[stream,question,rollout]` и такими же `nfe`.
2. По **фактическому расходу** router строится independent reference, затем
   выполняются его generation + scoring. Для смеси используются только прежние
   legacy est means, без новых правильностей и без индивидуальных features.

Для каждой точки и каждой когорты legacy/new MILP выбирает целые количества K,
максимизирующие est accuracy при **ровно том же суммарном NFE**, что у router.
Эти K случайно перемешиваются по question-rollout cells внутри когорты. Это
integer-optimal reference при заданном точном расходе, а не приблизительное
округление смеси. Для текущих данных marginal accuracy растёт по K; таблица
counts и ожидаемая utility сохраняются, чтобы проверить baseline.

Основная оценка **new1536** сравнивается со своим input-independent baseline.
Legacy512 тоже имеет свой matched baseline. **Combined2048 использует
cohort-stratified reference:** смесь может различаться между legacy/new,
поскольку их фактические router costs различаются. Это не одна общая
input-independent смесь на combined. Данное различие явно отмечено в report.

Фаза2 начинается после полного завершения router collection/scoring. Между
фазами модели загружаются заново. Это дополнительная загрузка, а не отдельная
загрузка модели на каждый budget. В каждой фазе GPU workers обрабатывают все
назначенные stream jobs с одной моделью.

## Метрики и ограничения

Отдельно legacy/new/combined: accuracy, actual mean NFE, gain pp, K allocation,
по5000 paired question bootstrap repeats. В исходных когортах NFE **точно равны**.
Bootstrap условен на frozen head/price, rollout и matched assignment design;
каждый bootstrap draw **не перестраивает** независимую смесь и потому может
иметь ненулевой NFE difference. Его интервал сохраняется рядом с gain CI.
Это CI парного сравнения данного эксперимента, не полная неопределённость
обучения/выбора и не заново rematched frontier CI в каждом повторе.

В report не называем NFE ratio измеренным ускорением. Сохраняемые batch timings
диагностические: independent проходит ту же initial-cache обёртку с лишним
неиспользованным feature pooling. Это не оптимизированный latency benchmark.
При обеих ветвях число model forwards остаётся ровноK.

Три budgets дают три реальные точки на сетку, а не плотную новую frontier.
По результатам можно отдельно решить, нужны ли точки B12/48 или дополнительный
seed MLP. Их outcomes сейчас не генерируются и не участвуют в выборе.

## Артефакты и восстановление

- `identity.json`, `bundles.json`, копии выбранных weights/normalization,
  frozen config/data, plan/study.
- `routed/`, `independent/`: manifests, generation/scoring shards, pipeline
  progress, results.npz/json, rank backend metadata и smoke results.
- `independent_assignments.npz`, `independent_plan.json`: exact counts,
  assignment seeds/provenance и hashes исходного routed table.
- `analysis.json`, bootstrap counts/gains и `*_actual_frontier.png`.

Повторный анализ готовых таблиц на CPU, без модели:

```bash
bash scripts/run_duo_t01_routed_eval.sh outputs/text_duo_t01_routed_eval --analyze-only
```

Небольшое расширение общего collection engine добавляет optional planner для
новых stream/pool names и variable per-row costs. Существующий default planner
и stochastic/toy поведение не менялись; новый finalizer не применяет ошибочно
старый scalar-per-K utility_table к routed outcomes.

CPU-проверки включают искусственную torch-модель (cached/uncached equality,
mixed K, RNG, prefix, physical NFE), exhaustive optimum integer mixtures,
полный mock three-grid pipeline, source immutability, gold-free requests,
generation/scoring resume, несовместимый resume и CPU report reconstruction.
