# Перенос adaptive compute с IDLM на MDLM

Предложенный протокол от **4 ноября 2026 года**. Текущий IDLM статус и
отложенные идеи сохранены в [снимке](idlm_status_2026-11-04.md).
Ни новый sampler, ни эксперименты ниже пока не реализованы/не запущены.
Checkpoint проверен по публичным metadata; загрузка весов на H100 ещё
не проверена. Численные размеры следующих этапов — **Suggested**, а не
уже выполненная работа.

## 1. Основной checkpoint: опубликованный MDLM TinyGSM

Предлагается **недистиллированный MDLM из S-FLM**, не flow-модель S-FLM:

| Поле | Значение |
|---|---|
| Hugging Face repository | `jdeschena/s-flm` |
| Файл | `tinygsm/mdlm.ckpt` |
| Pinned repository revision | `3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9` |
| SHA-256 весов, LFS object | `251b4c935424622c13d75712cfefef0cae6829ad7bab6b712e009fc372bf1583` |
| Размер файла | 2 688 828 376 bytes; около2,69 GB, включая checkpoint state |
| Backend source | S-FLM `30def79976ca3b1cdcb5fcbfa0165524e44001de` + учтённые local patches |
| Архитектура по upstream config | `model=small`: hidden768, 12blocks, 12heads |
| Conditional context | 512 tokens, question prefix + Python solution suffix |
| Tokenizer | `HuggingFaceTB/SmolLM-135M`; его revision/content hash фиксировать при audit |
| Обучение по model card/recipe | TinyGSM, 250000steps |
| Режим evaluation | Strict checkpoint load, EMA; фактически подтвердить в smoke |

Machine-readable identity: [mdlm_tinygsm_checkpoint.json](assets/mdlm_tinygsm_checkpoint.json).
Pinned download URL:

```text
https://huggingface.co/jdeschena/s-flm/resolve/3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9/tinygsm/mdlm.ckpt
```

Наличие и training metadata подтверждаются
[model card S-FLM](https://huggingface.co/jdeschena/s-flm).
[Официальный evaluation script](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/scripts/sample/tinygsm/mdlm.sh)
использует именно этот файл на GSM8K с `algo=mdlm`, context512 и ancestral.
[IDLM README](https://github.com/David-cripto/IDLM#conditional-tinygsm-distillation)
прямо называет этот checkpoint учителем IDLM-MDLM TinyGSM.

Это удобная **teacher–student replication**: сохраняются задача, tokenizer,
архитектура и scoring, меняются веса и, в отдельной ветке, sampler.
Положительный результат покажет, что эффект не ограничен дистиллированным
checkpoint. Это ещё не независимое подтверждение на другой архитектуре,
других pretraining data или другой предметной области.

### Другие опубликованные варианты

| Вариант | Данные | Роль |
|---|---|---|
| S-FLM `tinygsm/mdlm.ckpt` | TinyGSM, conditional math/code | Основной выбор, сохраняет GSM8K |
| Original `kuleshov-group/mdlm-owt` | OpenWebText | Другая линия обучения; отдельная текстовая задача |
| S-FLM `owt/mdlm.ckpt` | OpenWebText | Резерв для generic text replication |

[Original MDLM checkpoint](https://huggingface.co/kuleshov-group/mdlm-owt)
имеет context1024, GPT-2 tokenizer и обучен на OpenWebText. У нас нет оснований
ожидать от него надёжных Python-решений GSM8K без adaptation. Его использование
потребует другого протокола задач/reward и дополнительной интеграции,
поэтому это следующий самостоятельный этап. Наличие S-FLM TinyGSM MDLM
снимает необходимость сейчас обучать MDLM с нуля.

## 2. Данные и предмет сравнения

Оставить **GSM8K с текущими зафиксированными question IDs/splits**:
train4096, calibration512, legacy dev512 + expanded dev1536.
Official test оставить для оценки после фиксации методов. Эта dev уже
использовалась при разработке IDLM; не называть её новым независимым test.

Вопросы/gold и scorer можно переиспользовать. Для каждого нового checkpoint
и sampler **заново генерируются rewards и utility tables**.
MDLM features тоже извлекаются заново; IDLM embeddings не являются MDLM
embeddings. У одного MDLM checkpoint prompt-only features можно разделить
между standard/confidence, если feature recipe полностью совпадает.
Router heads и targets разных samplers остаются раздельными.

Сохраняются prompt separator/BOS, context512, temperature1, top-p1,
числовые scoring semantics, Landlock/seccomp, явные seeds и независимые
est/eval pools. Нельзя менять одновременно checkpoint, prompt/scorer
и приписывать все изменения только модели.

## 3. Два sampler-протокола

### Confidence — первая основная ветка

В pinned S-FLM есть ancestral, но нет готового confidence sampler.
Нужен отдельный adapter. Предлагаемый первый вариант — confidence-ordered
irreversible unmasking, по механике близкий к
[low-confidence generation LLaDA](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py),
адаптированный к нашему MDLM/prefix; это не утверждение, что он является
официальным sampler из original MDLM или S-FLM.

Suggested точная механика:

1. Вопрос зафиксирован, весь оставшийся suffix до512 заполнен MASK.
2. На каждом шаге один denoiser forward получает текущую последовательность.
   Из распределения по обычным токенам в каждой masked position независимо
   выбирается **стохастический** token proposal при temperature1.
3. Confidence позиции — вероятность **выбранного proposal token** до
   sampling noise, а не probability argmax и не entropy.
4. Из masked suffix positions фиксируются top-m по confidence. Уже принятые
   токены и prefix не меняются; remasking, guidance и EOS boost выключены.
   При равных confidence применяется фиксированный position tie-break.
5. Число раскрытий заранее определяется длиной suffix и числом шагов:
   `base = L // K`, `remainder = L % K`; первые remainder шагов раскрывают
   base+1 токенов, остальные base. При L≥K это ровно K полезных forwards.
   Все позиции suffix, включая будущий padding/EOS, входят в L;
   ранняя остановка по EOS в первом протоколе выключена.
6. Точный schedule, probability processing, categorical sampler, tie-break,
   dtype и отсутствие MASK в proposals фиксируются в identity; prefix
   проверяется после каждого шага. Никакого скрытого cleanup forward.

Temperature0 и greedy proposals дали бы детерминированный алгоритм без
другого источника случайности. Многократные одинаковые ответы тогда не
образуют S независимых стохастических utility observations. Поэтому первым
берём temperature1; greedy — возможная отдельная ablation.

Upstream `configs/algo/mdlm.yaml` задаёт `time_conditioning: False`;
это надо подтвердить у загруженного checkpoint. В такой конфигурации новый
denoiser timestep не является обученной ручкой. Confidence-order меняет
распределение generation по сравнению с ancestral; точность sampling
исходного вероятностного распределения здесь **не заявляется**.

**Ограничение больших K.** Для необратимого раскрытия нет больше L полезных
шагов, если каждый шаг раскрывает ≥1 token. Предлагается сначала проверять
`L_i = 512 − prefix_length_i` по всем splits. При K>L_i не добавлять пустые
forwards ради номинального бюджета: либо отклонять такой main-grid до запуска,
либо явно использовать `K_eff=min(K,L_i)` с per-question cost support.
Для диагностического K512 допустим именно второй вариант. Его результаты
показывать по измеренному NFE, не подписывать как512 полезных шагов.
Текущая allocation принимает только общий vector costs[K]; для этого случая
нужно расширение на costs[x,K], а не подмена их средним.

### Standard — контроль и вторая основная ветка

Сохраняется pinned **ancestral MDLM**, тот же полный context, fixed prefix,
`steps_policy=full`, `noise_removal=ancestral`. Раскрытие позиций происходит
по ancestral reverse transition, без confidence ranking. Backbone hook
считает фактические forwards. Пропуск/caching одинаковых состояний не
добавляется незаметно: это меняет связь requested steps и measured NFE.

Standard smoke нужен сразу как проверка совместимости checkpoint с upstream;
большое исследование начинаем с confidence, как предложено пользователем.
Результаты двух samplers сопоставляются и каждый со своим independent,
и с общим лучшим input-independent baseline, если сравнивается вся система.
Последний может смешивать sampler/K; без него нельзя объявлять выигрыш
над всеми неадаптивными альтернативами.

Изменение confidence sampler относительно текущего IDLM standard confounds
эффект модели и sampler. Для чистого checkpoint contrast используется
**MDLM-standard против IDLM-standard**. При необходимости добавить IDLM-confidence
как отдельный будущий контроль; сейчас не запускать его автоматически.

## 4. Последовательность экспериментов

### A. Audit, smoke, benchmark

- Скачать только выбранный файл в новый путь, проверить SHA-256 до load.
  Проверить strict keys, architecture/tokenizer, EMA и time-conditioning.
- Сохранить upstream commit **и dirty diff/hash**, attention adapter,
  tokenizer content hash, resolved config и seeds. Не затирать прежние
  S-FLM patches или IDLM outputs; не менять серверную среду без необходимости.
- Проверить prefix, отсутствие MASK в финале, NFE hooks и stochastic outputs
  на32 legacy-dev вопросах, 1rollout/K, K32/64/128: confidence + standard.
  Это correctness smoke, не статистическое сравнение.
- Benchmark batch32/64/128 на H100; выбрать безопасный размер и измерить
  end-to-end generation+scoring throughput отдельно для каждого sampler/K.
  После этого фиксировать batch jobs и seeds для длинного запуска.

### B. Короткий K-screen: не сдвигать сетку заранее

128 заранее выбранных legacy-dev вопросов, **est8 + eval8** на каждый K.
Обязательная сетка32/64/128; диагностически256 и512 при корректном учёте L/NFE.
Если variable-cost adapter ещё не готов, confidence diagnostic ограничить
K≤минимальной L выбранных вопросов и явно указать недоступные точки;
не исключать длинные вопросы из основной выборки ради удобства сетки.
Independent est/eval нужны даже здесь, если строится exploratory oracle.

Проверить:

- single-sample accuracy и парные изменения32→64→128→большие K;
- доли empty/invalid code, execution failures/timeouts, оставшихся MASK;
- heterogeneity utility differences и exploratory oracle на independent eval;
- длины suffix, saturation confidence при K≥L, measured NFE/wall time;
- распределение oracle K, особенно решения во внутренних точках бюджета.

Восемь rollout дают только грубый screen. Если128→256 кажется важным, но
неопределённым, увеличить S на **тех же128** до32, а не сразу разметить4096.
Standard можно сначала проверить на этих128 с32/64/128/256/512;1024 —
дополнительная anchor только при продолжающемся росте, не default main action.

Предпочтение сохраняется за32/64/128. Более низкая MDLM accuracy сама по себе
не требует сдвига: важны валидность output, рабочие точки и полезность
allocation. Если accuracy близка к нулю/outputs неработоспособны и более
высокие K устойчиво исправляют ситуацию, выбрать, например,64/128/256 по
этому screen. Не оптимизировать сетку только по максимальному noisy gain.
Выбор фиксируется до следующего этапа; screen не считается его независимым
подтверждением на пересекающихся вопросах.

### C. MDLM confidence Phase 0: полноценный oracle

Legacy dev512, выбранные три K, **est128/eval128**, раздельные streams.
Сохранять вложенные est prefixes16/32/64/128, строить stability curves;
при продолжающемся росте/нестабильности добавить est256, сохранив eval.
Качество на eval не выбирает rollout subsets или oracle policy.

Primary — accuracy gain oracle над optimal independent при matched actual
mean NFE; при исходной сетке опорные caps48/64/80. Если сетка изменена,
переназначить caps заранее. Дополнительно frontier, compute-for-accuracy,
savings/NFE ratio, K allocations и utility-difference diagnostics.
Если oracle gap не подтверждается, уточнить S/сетку и outputs прежде, чем
генерировать большой train для роутера.

### D. MDLM confidence Phase 1: перенос фиксированного router recipe

После положительного Phase0:

- Target train4096/S128, те же GSM8K IDs, **новые MDLM rewards**.
  При желании stage2048/S64 даёт вложенный pilot; итоговый размер сохраняет
  сравнимость с текущим IDLM. Calibration512 без gold и dev2048/eval128.
  Результаты stageC переиспользовать, остальные1536 dev досчитать отдельно.
- MDLM last-hidden question-pooling/L2,768features, backbone frozen.
  Features извлечь/проверить до длинного label run; encoder cost1NFE.
- Основной фиксированный контроль: sigmoid-linear BCE, epoch200, lr.001,
  AdamW decay.001, batch128, seeds7101/7102/7103.
- Один заранее фиксированный nonlinear вариант:
  LayerNorm→Linear32→GELU→Dropout.5→Linear3→sigmoid,
  BCE, epoch100, decay.1, остальные training settings те же.
  Это проверка переноса ранее выбранной конфигурации, без нового sweep.
- Price calibration отдельно для каждой head; baseline matched к фактическому
  полному mean NFE с encoder overhead. Отдельно seeds и paired question CI.
- Не повторять сразу все loss/boosting/epoch эксперименты. Если nonlinear
  рецепт не переносится, сначала проверить train/dev diagnostics и labels.

На expanded1536 есть eval, но oracleest появится только после отдельного
сбора. Oracle recovery сначала заявляется лишь на512 с обоими pools.

### E. MDLM standard: аналогичный протокол

После confidence — собственные utilities, oracle и router для standard,
те же questions и независимые streams. Сетка выбирается по его K-screen:
не вынуждать standard пользоваться сеткой confidence, если это заведомо
плохие рабочие точки. Сравнение samplers строится в overlapping quality/cost
диапазоне, с указанием разных action sets. Самостоятельное обучение MDLM
рассматривать только при провале опубликованного checkpoint/audit.

## 5. Метрики и ограничения интерпретации

Для rewards r∈{0,1}: `u_hat[x,K]=mean_s r[x,K,s]`.
Allocation: максимум mean utility при mean measured cost≤B.
Independent выбирает одну смесь по est для всех вопросов; oracle разрешает
свою смесь каждому вопросу. Eval rewards не участвуют в выборе policy.

Bootstrap минимум2000, для основных сравнений5000 парных повторов по вопросам.
Указывать, условны ли интервалы на фиксированных policies или включают
повторный fit oracle по resampled est. Для сравнения heads считать разности
их gains, а не интерпретировать отдельно перекрытие CI. Не объявлять seeds
дополнительными вопросами. Для небольшого заранее объявленного набора
основных contrasts сохранять также simultaneous intervals.

Обратные кривые — descriptive convex envelope сохранённых policies, без
экстраполяции за достижимое качество. NFE savings не называть latency speedup.
Если confidence даёт input-dependent NFE, oracle cost constraint использует
**c[x,K]**, independent — mean_x c[x,K] для fit и фактический cost на eval;
общий K-vector уже недостаточен. Разное число masked tokens не должно
незаметно давать одному методу преимущество в cost accounting.

## 6. Практическая стоимость и требуемые изменения кода

Оценивать бюджет по `Q × (S_est + S_eval) × sum_K NFE_K`, а время — по
измеренному benchmark каждогоK. Для reference32/64/128 при прежней IDLM
скорости8,34samples/s, сопоставимом batch и такой же пропорции K:

| Этап | Генераций | Грубая IDLM-экстраполяция |
|---|---:|---:|
| Oracle512, est128+eval128 | 393216 | ≈13ч |
| Train4096/S128 целиком | 1572864 | ≈52ч |
| Дополнительные dev1536/eval128 | 589824 | ≈20ч |

Полный confidence цикл — около85ч без повторного подсчёта legacy eval,
если скорость совпадёт. Это **не измеренное время MDLM/confidence** и не
команда на запуск. При сдвиге32/64/128→64/128/256 sequence NFE удваивается;
реальное время может отличаться из-за token sampling/top-k/scoring и batch.
Поэтому сначала короткий screen и oracle, а не весь train одной ставкой.

До длинного запуска предстоит:

1. Новый checkpoint manifest/config, download/hash audit; никаких новых
   imports из toy и автоматической переустановки model libraries.
2. Отдельный confidence adapter с тестами proposal sampling, reveal counts,
   prefix clamping, stochasticity, MASK exclusion и measured NFE.
3. Явный sampler selector вместо текущего hardcoded ancestral guard;
   sampler settings/source hash должны входить в resume identity.
   Старые IDLM configs/results сохраняют прежнюю механику и identity.
4. Length audit; при поддержке K>L — per-question cost в utility export,
   LP, router calibration/evaluation, reports и bootstrap. Проверить на
   таблицах с известным optimum; не ограничиваться backend счётчиком.
5. Новые output roots для model/sampler, переиспользование только совместимых
   questions/scorer/features; CPU fixtures/resume tests и H100 smoke/benchmark.
6. Подготовить пользователю команды запуска по этапам. В этом документировании
   GPU training/generation, скачивание весов и API-аудит не запускались.
