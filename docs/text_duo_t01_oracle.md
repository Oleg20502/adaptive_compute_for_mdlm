# DUO T0.1: oracle на K8/16/32/64

Запуск пользователь выполняет на **mlspace4**, в tmux, из корня проекта:

```bash
bash scripts/run_duo_t01_oracle.sh
```

Фиксированные настройки:

- Прежний frozen DUO TinyGSM checkpoint, revision/SHA из
  `docs/assets/duo_tinygsm_checkpoint.json`, strict loading и EMA.
- Официальный **ancestral sampler**, temperature0.1, top-p1,
  float64 categorical sampling, context512, прежний tokenizer/prompt/scorer.
  Upstream делит logits denoiser на температуру до преобразования в
  вероятности. Это остаётся стохастическим uniform-diffusion sampling.
- Прежние **dev2048**, legacy512 + new1536, без переразбиения или official test.
- **K8/16/32/64, est128/eval128**, независимые pools; seed10301.
- 4 H100, batch64, 32 CPU scorer. Локальный проверенный runtime включён.
- Основной сбор: **2 097 152 новых ответа**, 32 768 atomic shards.
- Router training и train labels в запуск не входят. Результаты T1 не меняются.

Конфиг: `configs/text_duo_t01_oracle.yaml`.
Output: `outputs/text_duo_t01_oracle`.
Старую YAML менять для этого запуска не нужно.

## Время и последовательность

Предыдущий DUO benchmark даёт ориентир **~7 часов генерации на4 H100**
для новой сетки и counts. При scoring throughput60 ответов/с CPU работа
занимает около9.7часа и идёт параллельно генерации. Ориентир на полный запуск
**10–13часов**, с зависимостью от NFS и загрузки узла. Это экстраполяция T1,
не уже измеренная скорость нового T0.1 режима.

**Жёсткого лимита времени нет.** Число rollout не уменьшается автоматически,
превышение15–20часов не останавливает расчёт.

1. Frozen data/checkpoint/tokenizer preflight.
2. Smoke32 legacy questions ×4K ×est1/eval1.
3. Screen128 legacy questions ×4K ×est4/eval4; та же сетка, без K128.
4. GPU benchmark batch32/64/128, warmup1 и3 измерения наK. Collection batch
   остаётся64; рекомендация не применяется автоматически.
5. CPU benchmark на копиях **2048 уже оценённых screen outputs**, с реальным
   `ScoringSession.process` и NFS read/write. Все score-shards должны совпасть
   с источником побайтово. Новые тексты для benchmark не генерируются.
6. Фиксация `main_plan.json`: измеренная генерация и scoring, консервативный
   прогноз со снижением измеренного scoring rate на20% и cap60 ответов/с.
   Сохраняется также прогноз с запасом; он не меняет fixed sampling counts.
7. Основной сбор с параллельным scorer, затем oracle/independent-анализ.

## Анализ и сохранённые результаты

Oracle выбирается по est, оценивается по независимому eval на тех же вопросах.
Independent оптимизирует общую смесь всех4K по est. Ограничение mean NFE≤B;
gain сравнивает одинаковую фактическую стоимость. Это finite-est oracle,
а не perfect-information ceiling и не обученный router.

Caps8…64 шаг2, основные **B16/24/32/48**. Paired bootstrap по вопросам:
5000 повторов, seed6101. Отдельные legacy/new/combined отчёты. Est-sensitivity
на1/2/4/8/16/32/64/128 и, после расширения,256 rollout.

`oracle/utility_table.npz` хранит IDs, measured costs, cohort mask и raw
бинарные rewards. Также сохраняются policies, bootstrap, числовые агрегаты и
графики frontier/gain/compute-for-accuracy/allocations/est stability в
`oracle/plots/{legacy,new,combined}/k64/`.

Scorer runtime/hash/версии видны в `oracle/scoring_runtime.json`.
Прерванный запуск продолжается той же командой; готовые shards проверяются и
пропускаются. После resume счётчик `scored` в run.log сначала может
занижать общий прогресс, пока идёт проверка старых файлов. Поле
`newly_scored_outputs` считает только новую работу.

CPU-only проверка конфигурации и frozen manifests, без модели:

```bash
bash scripts/run_duo_t01_oracle.sh outputs/text_duo_t01_oracle --check-only
```

Пересборка таблиц/графиков без GPU и без зависимости от текущей версии
orchestration identity:

```bash
bash scripts/run_duo_t01_oracle.sh outputs/text_duo_t01_oracle --analyze-only
```

## Если позже понадобится ещё128 est

После анализа можно явно увеличить est до256:

```bash
bash scripts/run_duo_t01_oracle.sh outputs/text_duo_t01_oracle --extend-est-to 256
```

Команда добавляет **1 048 576** новых est outputs (IDs rollout128…255).
Существующие est128 и eval128, их jobs/seeds, генерации и scores сохраняются.
Ориентир дополнительных GPU генераций~3.5часа на4H100, плюс возможный scoring
хвост. Конфиг оставляется с исходным est128. Намерение расширить pool фиксируется
в `active_est.json` и `extensions/`; после прерывания достаточно обычной команды
resume — она помнит активный est256. Уменьшение pool отклоняется. Bootstrap
по вопросам переиспользуется, policies/агрегаты перестраиваются из расширенной
таблицы. Исходный `main_plan.json` сохраняется, для расширения есть отдельный plan.
