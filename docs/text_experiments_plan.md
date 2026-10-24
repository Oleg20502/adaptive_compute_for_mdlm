# Практический план текстовых экспериментов

Статус: предложение для обсуждения, не спецификация уже реализованных команд.
Числа ниже — стартовые настройки; объём дорогих запусков уточняется после
измерения throughput. Базовые документы: [исследование](research.md),
[записка о тексте](text_experiments.md) и
[исходный proposal](compute_where_it_helps_adaptive_idlm_research_proposal.pdf).

## 1. Что проверяем

Для замороженного conditional DLM выбираем число шагов **до генерации**, по
тексту задачи. На один запрос выдаём одно решение. Основной вопрос: можно ли
повысить вероятность правильного ответа относительно лучшей независимой от
запроса смеси бюджетов при той же средней стоимости?

Сначала проверяем oracle gap на тексте; результат toy не гарантирует его наличия.
Затем проверяем, предсказывается ли этот gap на новых задачах. Не обучаем DLM,
не меняем sampler одновременно с K, не добавляем online stopping.

## 2. Первый backend и проверенные особенности upstream

Предлагаемый backend: `kekchpek/idlm-mdlm-tynigsm`, один checkpoint для всех K.
Это промежуточный масштаб: около 168M параметров, контекст 512 токенов,
обучение на TinyGSM, опубликованная оценка на GSM8K. Model card указывает
accuracy 12.81%, 14.94%, 19.86% для K=32,64,128. Указанные числа — ориентиры,
не критерий успешности нашего эксперимента. EMA backbone сохранён в
`model.safetensors`; также доступен Lightning checkpoint.
Источник: [model card](https://huggingface.co/kekchpek/idlm-mdlm-tynigsm).

[IDLM README](https://github.com/David-cripto/IDLM) направляет conditional
evaluation в S-FLM. В его
[рецепте запуска](https://github.com/jdeschena/s-flm/blob/main/scripts/sample/tinygsm/mdlm.sh)
используются `mode=gsm8k_eval`, `algo=mdlm`, `model=small`,
`model.length=512`, `sampler=ancestral`, `sampler.steps=K` и tokenizer
`HuggingFaceTB/SmolLM-135M`. Нельзя просто перенести unconditional CLI IDLM.

В текущем
[scorer](https://github.com/jdeschena/s-flm/blob/main/sandbox_gsm8k.py)
из ответа извлекается Python-код и вызывается `simple_math_problem()`.
Числовой результат сравнивается с gold; для float допускается абсолютное
отклонение 1e-3. Это генерация программных решений, а не обычный natural-language
CoT benchmark. Сохраняем scoring semantics, включая правила извлечения и ошибки.
Ограниченные builtins и timeout upstream не являются изоляцией ОС: исполнять
сгенерированный код следует в отдельном ограниченном окружении без доступа
к данным пользователя, с лимитами времени/памяти. Конкретный способ зависит от
доступности контейнеров на сервере и проверяется до scoring.

Это аудит опубликованного кода, не подтверждение работоспособности checkpoint
на нашей H100. При реализации закрепляем версии upstream и весов.

## 3. Этап A: адаптер, воспроизводимость и скорость

### A1. Окружение и загрузка

- На `mlspace` проверить torch/CUDA, FlashAttention, Lightning/Hydra,
  зависимости upstream и загрузку весов. Сохранить версии и commit hashes.
- Начать с существующей `ammarchenko_looplm`. Не запускать слепое обновление
  requirements: при конфликте использовать отдельную среду для text backend.
  Наш проект устанавливать editable с `--no-deps`.
- Зафиксировать EMA, tokenizer/revision, BOS/EOS/PAD/MASK, separator и шаблон
  задачи. Gold не должен попадать в генерируемый prefix.
- Проверить strict loading и соответствие конфигурации checkpoint. Выбирать
  Lightning или safetensors по воспроизводимому пути upstream, не писать
  собственную конверсию весов без необходимости.

### A2. Smoke test

32 заранее выбранных development-вопроса, K={32,64,128}, два независимых
rollout на ячейку: всего 192 генерации. Проверить вручную несколько результатов.

Проверки: prefix остаётся неизменным; декодируется только область решения;
выходы различаются между seed; scorer корректно обрабатывает правильный
контрольный пример, неправильный ответ, ошибку синтаксиса и timeout; resume
не теряет и не дублирует записи. Проверить batch size 1 и выбранный рабочий
batch: распределение не должно меняться из-за padding/clamping. Побитовое
совпадение результатов при изменении batching не предполагается автоматически.

Вызовы backbone считаем отдельно от номинального K и сверяем с metadata
sampler. Не предполагаем наличие дополнительного cleanup pass заранее:
проверяем фактический путь. Отдельно фиксируем `steps_policy` и длину контекста.

### A3. Профилирование H100

- Одна резидентная модель, последовательные GPU jobs, генерации сгруппированы
  по K. Сначала batch 1/2/4/8/16/32, затем выше при наличии памяти.
- Измерить samples/s, GPU memory, время batch после warmup, mean NFE/sample
  для каждого K; время загрузки и compilation учитывать отдельно.
- Сначала воспроизвести upstream precision. BF16/TF32/compile применять
  по отдельности, проверяя качество и численную корректность.
- Не переносить toy batch size: при длине 512 и словаре около 49K велики
  промежуточные тензоры logits/probabilities, даже если веса малы.
- Scoring вынести в CPU workers, чтобы GPU не ждал исполнения программ.
  При необходимости использовать CPU узел `cloud` и общее файловое пространство.
  Сохранять генерации до scoring, чтобы не пересэмплировать при сбое scorer.

Результат: отчёт воспроизводимости, несколько примеров и оценка времени
следующего запуска: `sum_K(number_of_completions_K / measured_samples_per_second_K)`.
До этого обещать число GPU-часов необоснованно.

## 4. Данные и разделение ролей

Основной предлагаемый вариант после аудита provenance:

| Набор | Предлагаемый объём | Роль |
| --- | ---: | --- |
| Router train из GSM8K train | 2–4 тысячи вопросов | Utility labels и обучение позднее |
| Development из GSM8K train | 512 | Pilot, oracle gap, выбор сетки и router hyperparameters |
| Calibration из GSM8K train | 512 | Фиксация lambda и независимой baseline policy |
| GSM8K test | Весь официальный test | Финальная оценка после заморозки решений |

Это непересекающиеся **вопросы**, не разные генерации одних вопросов.
До утверждения разбивки проверить происхождение TinyGSM, возможные совпадения
с GSM8K train/test и опубликованные preprocessing. Сходство train-распределений
не равно прямой утечке test, но неизвестную степень пересечения нельзя назвать
доказанной чистотой. Сохранять manifest IDs, нормализованные hashes и seed split.
Проверить, что формат GSM8K train совместим с тем же conditional template.
Не требуется генерировать gold Python-программы для router: достаточно вопроса
и исходного числового gold для scorer.

Если GSM8K train не годится после аудита, альтернатива — выделенный TinyGSM pool
с явным указанием, что его новизна относительно обучения base DLM неизвестна,
и отдельной проверкой переноса на GSM8K. Это отдельная конфигурация, не тихая
подмена основного эксперимента.

**Разрешение конфликта reproduction/test.** До финала воспроизводим технический
протокол и проверяем качество на development. Опубликованные GSM8K test числа
не должны становиться целью подбора параметров. Полный прогон test делаем после
фиксации протокола. Если потребуется именно ранняя репликация опубликованной
test accuracy с последующим исправлением решений по её результатам, такой
test перестаёт быть нетронутым: понадобится другой финальный holdout.

## 5. Этап B: сбор oracle-таблицы

Начальная сетка K={32,64,128}. K=16, промежуточные и более высокие K добавляем
после pilot, если это меняет полезный quality–compute диапазон. Плотная сетка
сразу увеличит стоимость и шум выбора лучшего действия.

Для каждого вопроса и K храним два независимых набора генераций:

- `est`: оценка вероятности правильного ответа и построение policy;
- `eval`: измерение качества уже выбранной policy.

Seed формируется из `(master_seed, split, question_id, K, pool, rollout_id)`.
Одинаковый integer seed для разных K не гарантирует сопоставимость траекторий.

| Запуск | Вопросов | S_est | S_eval | Число генераций при трёх K |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 256 | 4 | 4 | 6,144 |
| Основная dev oracle-таблица | 512 | 16 | 16 | 49,152 |
| Проверка устойчивости при необходимости | Те же 512 | 32–64 | 16–32 | Только дополнительные rollout |

Pilot — подмножество development; его данные можно дополнять до основного
объёма. Все промежуточные результаты остаются exploratory. Выбор K, числа
rollout и анализов по development не даёт права считать его финальным test.

Если c(K)=K, основной сбор требует `512 * 32 * (32+64+128) = 3,670,016`
sequence-NFE. Это сумма по решениям, не число GPU kernel launches; batching
меняет wall time. Длину, scorer и прочие настройки нельзя менять между K.

При correctness p=0.15 стандартная ошибка оценки по 16 rollout равна примерно
0.089; ошибка разности двух независимых таких оценок — около 0.126. Поэтому
S=16 не даёт точной utility каждого вопроса. Показываем learning curves
oracle gap по S_est=4,8,16 и при необходимости 32/64 на независимом eval pool.
Если oracle слаб, сначала отделяем отсутствие эффекта от недостатка данных.

Логировать на каждую генерацию: ID вопроса и split, prompt/token IDs или их
восстановимую версию, K и фактический NFE, pool/seed, output, extracted answer,
correctness, failure reason, длины, timing, ссылки на model/sampler/scorer configs.
Invalid output и timeout — ошибки по протоколу, не повод пересэмплировать до
успеха. Инфраструктурные сбои отдельно отмечаются и восстанавливаются с тем же
идентификатором задания.

## 6. Этап C: oracle и matched-budget сравнения

Основная utility: `u_iK = P(correct | question_i, K)`, оценка — доля правильных
ответов. Это ожидаемая accuracy одного решения, не pass@S и не best-of-S.
Много rollout нужны для измерения, а не для выдачи нескольких ответов пользователю.

Строим policies на est pool:

1. Fixed K для каждого доступного K.
2. Independent: оптимальная общая смесь q(K), не зависящая от вопроса.
   Решаем max sum_K q_K mean_i(u_iK) при sum q=1 и sum q_K c_K <= B.
   Смесь может использовать несоседние K; просто случайная равномерная смесь
   недостаточно сильная baseline.
3. Oracle approximation: `argmax_K [u_est_iK - lambda*c_K]`, с рандомизацией
   на границе при необходимости. Для малой таблицы проверить эквивалентность LP.

Каждую policy оценить как `mean_i sum_K pi_iK * u_eval_iK`. В том числе
independent должен выбираться по est, не оптимизироваться по eval. При этом
показать фиксированные K и неопределённость самой оценки independent envelope.
Finite-sample oracle approximation может оказаться хуже independent на eval:
это не математическое опровержение идеального oracle и не сертифицированная
верхняя граница. Не показывать est-on-est выигрыш как основной результат.

Используем ограничение **<= B**, lambda >= 0. Текстовая accuracy может падать
при росте K; не заставляем policy тратить лишний бюджет. Сравниваем качество
при одинаковом cost cap и показываем фактический достигнутый compute.
В существующем toy optimizer для этого есть `exact=False`; нельзя случайно
унаследовать default `exact=True`.

Начально c_K — измеренный NFE при фиксированном полном контексте. Если cost
зависит от вопроса/случайного выхода, простой вектор c_K недостаточен:
нужны оценка стоимости до выбора действия и соответствующее обобщение
allocation. Не использовать будущую стоимость eval rollout для выбора K.

95% CI: bootstrap вопросов с сохранением внутри вопроса всех K/rollout,
а не bootstrap отдельных completion как новых независимых задач. Отдельно
оценить устойчивость к независимым est seeds и росту S_est. Интервалы качества
фиксированной noisy policy не устраняют ошибку оценки истинного oracle.
Для разброса marginal gain не путать sampling noise с heterogeneity:
сравнить оценки gain на независимых половинах est, распределения и выигрыш
групп, сформированных на одной половине и измеренных на другой.

Минимальные результаты:

- Accuracy vs mean actual NFE: fixed, independent, oracle approximation, CI.
- Минимальный compute для заданной accuracy на достижимом диапазоне,
  `1 - C_oracle(A)/C_independent(A)` и speedup `C_independent(A)/C_oracle(A)`.
- Абсолютный accuracy gain в процентных пунктах; при желании относительное
  снижение error `(A_oracle-A_independent)/(1-A_independent)`.
- Распределения marginal gains, P(K|B), invalid/timeout/truncation rates.
- Oracle gap vs число rollout; несколько заранее выбранных B внутри диапазона.

Inverse frontier строить по ожидаемым рандомизированным policies; шумную eval
кривую не делать монотонной молча. Не экстраполировать за достижимое качество
и не выбирать на test наиболее выгодную точку для единственного headline.

Решение о роутере: устойчив ли положительный gap на полезной части frontier,
каковы CI, абсолютный эффект и цена измерения? Численный порог успеха пока
не согласован. При шумном результате увеличиваем S/число вопросов адресно;
при устойчиво малом gap обсуждаем другой backend, а не усложняем router.

## 7. Этап D: обучаемый router после подтверждения gap

Начальные baselines: длина/простые текстовые признаки; TF-IDF + linear
multi-output predictor; frozen text encoder + небольшой MLP. Основной
первый router — последний вариант, encoder выбираем после измерения его
стоимости. Не считать embedding от DLM бесплатным: если нужен denoiser pass,
его надо включить в стоимость.

Router предсказывает M logits вероятности правильного ответа. Для ячейки с
a успехами из S rollout используем binomial negative log likelihood,
эквивалентный BCE с soft target a/S и весом S. Gold используется только для
targets; вход — вопрос без решения. Монотонность по K не навязываем.

Сначала собрать labels для 1,024 router-train вопросов с 8 rollout/K,
построить learning curve по числу вопросов; расширять до 2–4 тысяч и 16
rollout/K по необходимости. Это отдельные вопросы от dev oracle и calibration.
Frozen embeddings кэшировать для обучения, но в runtime overhead учитывать
получение embedding нового вопроса. Проверить три seed обучения.

После выбора encoder/head/loss на development:

- Calibration prompts определяют lambda для нескольких B без test labels.
  При фиксированном c_K для самой lambda нужны только predicted utilities,
  не новые DLM generation. Для выбора q(K) independent нужны calibration labels
  или заранее зафиксированные dev estimates.
- Lambda и policies заморозить. На новых test prompts: encoder -> utility
  vector -> выбор K -> одна DLM generation. Не нужно вычислять остальные K.
- На test сначала оценить замороженные deployable policies. Если нужен test
  oracle, отдельно собрать est/eval pools: он использует gold для диагностической
  policy и явно помечается privileged. Не использовать его для настройки router,
  lambda или выбора reported B.
- Полная test K-таблица позволяет оценить много frozen policies по одним
  независимым rollout; дополнительно нужны настоящие routed runs для latency.
  Не принимать latency всей offline K-таблицы за runtime cost router.
- Показать достигнутый бюджет на test, его отклонение от B, долю oracle gap,
  которую удалось вернуть, и end-to-end стоимость encoder + генерации.
  Если oracle denominator близок к нулю, доля неинформативна.

Difficulty-only predictor (например, P(correct|K_min)) с threshold allocation
и отдельный action classifier на 2–3 B — следующие сравнительные baselines.
Их thresholds также настраивать на dev/calibration. Gain predictor и loss
на decision boundaries — последующие ablations, не обязательная первая версия.

## 8. План организации кода и артефактов

Предлагается отдельный text namespace/CLI, сохранив `mdlm-toy`:

- `backends/sflm`: загрузка, conditional sampling, NFE, upstream config.
- `datasets`: immutable split manifests, prompt template, provenance.
- `collect`: resumable jobs `(question_id,K,pool,rollout_id)`, GPU batching.
- `score`: отдельные CPU workers и сохранение статусов.
- `utilities/oracle`: counts, independent/oracle policies, CI, plots.
- `router`: features, обучение, calibration, frozen routed evaluation.

Переиспользовать allocation/общие идеи plotting и конфиги где подходит,
но не toy-specific x-grid, TV/pair metrics и analytic targets. Не импортировать
тяжёлый backend для запуска toy CLI. Для больших таблиц использовать
Lagrangian sweep вместо плотной LP матрицы по всем router-train вопросам.

Предлагаемые конфиги: `text_smoke`, `text_pilot`, `text_oracle`, затем
`text_router`. Будущие операции CLI: `audit`, `prepare-data`, `benchmark`,
`collect`, `score`, `analyze-oracle`, позднее `train-router`, `calibrate`,
`evaluate-routed`. Эти команды **ещё не реализованы**; точные имена решим
при интеграции. Один монолитный run-study до первого успешного пилота не нужен.

Структура запуска: `manifest.json`, resolved config, `samples/*.jsonl`,
scoring records, utility counts, policy artifacts, aggregate tables,
plots и краткий report. Запись incremental/atomic, resume по полному job key;
смена checkpoint/template/sampler/scorer создаёт другой experiment ID.
Большие logits и промежуточные denoising states по умолчанию не сохранять.

На CPU ноутбука проверить схемы, scheduler/resume, scoring fixtures,
allocation и запрет утечки labels на маленьком mock backend; реальный CUDA
backend проверять на H100. Нужны содержательные проверки NFE, независимости
est/eval, отсутствия gold в prefix и matched-cost policy.

## 9. Когда переходить к большим моделям

После технически успешного текстового oracle pilot сделать отдельный выбор
следующего backend. При убедительном результате на 168M не требуется сначала
перебирать все ablations малого router: сильную модель можно проверить на
oracle subset параллельно по исследовательскому плану, но отдельным запуском.

IDLM-Duo — репликация внутри семейства, а не доказательство масштабирования
на многомиллиардные модели. Для сильной модели нужен released checkpoint,
корректный conditional evaluation, несколько K на одних весах, ненулевая
accuracy и измеренная вместимость/скорость на одной H100. Название и размеры
выбирать после проверки доступного кода и весов, не обещать заранее поддержку
моделей из proposal. Затем перенести неизменный oracle протокол и оценить
объём labels заново. Online revision, сравнение с confidence-based stopping
и обучение/дистилляция base DLM остаются отдельными расширениями.

Первый пакет реализации для обсуждения: этап A, manifests/splits, сбор est/eval
rollout, scorer, oracle/independent analysis и четыре ключевых графика.
Обучаемый router и второй backend в этот пакет не входят.
