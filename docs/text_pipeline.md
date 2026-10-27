# Текстовый oracle pipeline

`adaptive_text` — самостоятельный пакет без импортов из toy-кода. Он собирает
генерации замороженного IDLM, оценивает correctness и сравнивает fixed K,
оптимальную independent mixture и finite-sample oracle. Обучение router сюда
не входит. Исследовательский контекст: [text_experiments.md](text_experiments.md).

## Быстрая проверка на CPU

Из корня проекта, без установки или изменения библиотек:

```sh
conda run -n llm env PYTHONPATH=src python -m adaptive_text run-oracle-study \
  --config configs/text_smoke.yaml --output outputs/text_smoke
```

Здесь backend и scorer — mock; никакой сгенерированный код на хосте не
исполняется. Все графики помечены MOCK и не являются научными результатами.
После установки проекта `python -m adaptive_text` эквивалентен `mdlm-text`:

```sh
python -m pip install --no-deps --no-build-isolation -e .
```

Обязательные зависимости проекта не расширены. Для скачивания официального
датасета отдельно нужен `datasets`; локальный JSON/JSONL обходится без него.

## Backend: подготовка и проверка

Conditional inference следует
[официальному S-FLM recipe](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/scripts/sample/tinygsm/mdlm.sh)
и [IDLM model card](https://huggingface.co/kekchpek/idlm-mdlm-tynigsm).
Закреплённый S-FLM commit: `30def79976ca3b1cdcb5fcbfa0165524e44001de`.

Нужны checkout этого commit и официальный **Lightning** файл
`idlm-mdlm-tynigsm.ckpt`. Safetensors не поддерживается этим адаптером:
для него upstream потребовался бы другой путь загрузки. Не переименовывать
его в `.ckpt`. Текущая реализация использует strict loading и EMA.

Backend работает в отдельном Python-процессе. Задайте `backend.python` для
среды с CUDA и зависимостями S-FLM. Устанавливать/чинить пакет FA2 не требуется:
адаптер предоставляет эквивалентный split-half RoPE на PyTorch и сохраняет SDPA.
Изменения действуют только в backend-процессе: upstream и conda не патчатся.
Не устанавливайте весь
upstream training requirements поверх существующего CUDA stack. При
недостающих зависимостях используйте отдельную среду или venv с
`--system-site-packages`; Torch в исходной conda-среде менять не нужно.
Совместимость сторонних зависимостей проверяет реальный smoke, а `audit`
проверяет импорты выбранного адаптера, наличие весов и настоящее включение
Landlock/seccomp в disposable child, но не загружает саму модель.

`backend.attention=sdpa` — основной режим. `backend.sdpa_backend=flash_math`
разрешает встроенные Torch Flash/math kernels и исключает cuDNN SDPA, который
на проверенной H100 падает с `No valid execution plans built`.
Другие явные варианты: `auto`, `math`. Они записываются в resolved config.
RoPE сохраняет split-half порядок, позиции, V без вращения и fp32 промежуточные
вычисления для FP16/BF16, как upstream packed kernel. Побитовое совпадение
разных kernels не предполагается.

Необязательный `backend.attention=fa3` подключает пользовательскую сборку через
`backend.fa3_path`: это build-директория, содержащая `vllm_flash_attn3/`.
Например, `/home/jovyan/ovkashurin/LoopLM/vllm-flash-attn3-torch211-cu130/build/torch211-cxx11-cu130-x86_64-linux`.
Для MDLM переключается именно full-attention path; маски и RoPE те же.
Hash адаптера и FA3 build сохраняются. SDPA/FA3 сравнивать как отдельные запуски.

В `configs/text_pilot.yaml` или через `--set` задайте:

- `backend.upstream_root`: абсолютный путь к S-FLM checkout;
- `backend.checkpoint`: абсолютный путь к Lightning checkpoint;
- `backend.python`: interpreter с upstream dependencies;
- `generation.batch_size`: выбрать по benchmark;
- при необходимости `scoring.upstream_scorer`: путь к официальному scorer.

Пример в bash из корня проекта:

```sh
TEXT_ARGS=(
  --config configs/text_pilot.yaml
  --output outputs/text_pilot
  --set backend.upstream_root=/path/to/s-flm
  --set backend.checkpoint=/path/to/idlm-mdlm-tynigsm.ckpt
  --set backend.python=/path/to/backend-env/bin/python
  --set scoring.python=/path/to/scoring-env/bin/python
)
python -m adaptive_text audit "${TEXT_ARGS[@]}"
python -m adaptive_text prepare-data "${TEXT_ARGS[@]}"
python -m adaptive_text benchmark "${TEXT_ARGS[@]}"
```

`audit` сохраняет `audit.json`; exit code 2 означает отсутствие generation
или scoring prerequisites. Неготовый scorer не запрещает отдельный `collect`.
`benchmark` исключает загрузку/warmup из throughput, проверяет batch sizes
1,2,4,8,16,32 для каждого K и записывает OOM как результат конкретной точки.
Это throughput batch, не latency одного пользовательского запроса.
Первый benchmark тоже требует загрузки модели и может включать длительный
compile/warmup upstream kernels.

Важная деталь pinned upstream: separator в YAML — **буквальные backslash+n**,
а не newline. Он сохранён в конфигах и проверяется адаптером. Полный контекст
512 включает prefix; слишком длинный prompt вызывает явную ошибку.
Температура, top-p, float64 sampler и precision логируются. Режим `upstream`
не добавляет собственного autocast; `bf16` — отдельный явный эксперимент.
Счётчик actual NFE измеряет вызовы backbone и сверяется с sampler metadata.

## Данные

По умолчанию `gsm8k` загружает `openai/gsm8k`, config `main`. Из официального
train детерминированно выделяются dev=512, calibration=512, router-train=4000;
остаток сохраняется как unused. Official test сохраняется отдельно и в pilot
не выбирается. Revision и HF dataset fingerprints записываются в manifest;
для закреплённого snapshot можно задать `data.revision` commit-ом датасета.

Для локальных файлов:

```yaml
data:
  source: local
  path: /path/to/train.jsonl
  test_path: /path/to/test.jsonl
```

Пример строки: `{"id":"q1","question":"...","answer":"... #### 42"}`.
Поддерживаются также `prompt`, `gold_answer`, `response_ground_truth`.
Проверяются дубликаты нормализованных вопросов во всех partitions, включая
test. Найденные совпадения приводят к ошибке и `duplicate_report.json`;
автоматического удаления/переразбиения нет. Это проверка точных совпадений,
не сертификат отсутствия semantic overlap или загрязнения обучения base DLM.

Manifests неизменяемы: при изменении исходных данных/split settings используйте
другой output. Backend получает только question и ID, без gold solution.

## Сбор, продолжение и расширение

Перед основным pilot удобно выполнить реальный маленький smoke:

```sh
python -m adaptive_text collect "${TEXT_ARGS[@]}" \
  --set data.questions=4 --set sampling.est=1 --set sampling.eval=1
```

Затем расширить его до настроек pilot, сохраняя остальные generation settings:

```sh
python -m adaptive_text collect "${TEXT_ARGS[@]}" --resume
```

Или выполнить весь цикл после подготовки scorer:

```sh
python -m adaptive_text run-oracle-study "${TEXT_ARGS[@]}" --resume
```

Если коллекции ещё нет, `--resume` разрешён. Без него существующая коллекция
не перезаписывается. Для pilot -> oracle можно в той же директории увеличить
`data.questions=512`, `sampling.est=16`, `sampling.eval=16`.
Уменьшать эти числа в существующей коллекции нельзя.

Batch manifest сохраняет состав batch, K, pool, rollout и seed. Повторный
запуск пропускает завершённые shards. Незавершённый batch повторяется с тем
же seed. Рост таблицы не меняет существующие batches. Изменение batch size,
K-сетки, weights, upstream исходников или generation-кода требует нового output.
При изменении batching результат не обязан сохраняться побитово. Одновременно
в output допускается один writer.

Каждая генерация сохраняет token IDs, decoded output, lengths, actual NFE,
batch time/memory и идентификаторы задания. Logits и промежуточные состояния
по умолчанию не пишутся. Повреждённый готовый shard вызывает ошибку вместо
молчаливого пересэмплирования. Worker stdout/stderr сохраняется в `worker.log`.

## Изолированный scoring

### Параллельная работа в run-oracle-study

По умолчанию `run-oracle-study` начинает CPU-scoring готовых shards ещё во
время GPU-генерации. Один persistent backend process загружает модель один раз;
основной процесс отправляет атомарно сохранённые shards в ограниченный pool
из `scoring.workers` потоков. Сгенерированные программы по-прежнему исполняются
только в отдельных sandbox-процессах, без gold в backend requests.
Отдельные команды `collect` и `score` сохраняют прежнее поведение.

Настройки scheduling находятся отдельно от scorer identity:

```yaml
pipeline:
  parallel_scoring: true
  poll_seconds: 1.0
  progress_seconds: 30.0
```

Для последовательного режима: `--set pipeline.parallel_scoring=false`.
Количество scoring workers задаётся прежним `scoring.workers`; его изменение
меняет scorer identity, поэтому не менять его в существующем эксперименте.

Консоль и `pipeline.json` показывают состояние generation/scoring, число
готовых и проверенных shards/outputs, backlog, активные CPU-задания и скорость
нового scoring. `backlog_eta_seconds` — грубая оценка времени обработки текущей
очереди по средней скорости с начала запуска; это не ETA всего эксперимента.
Во время загрузки модели и проверки кэша показатель может быть неинформативен.
`worker.log` содержит журнал generation worker.

Общая `.writer.lock` удерживается до конца анализа. Внутренние потоки используют
один подготовленный immutable manifest; внешний collect/score/analyze на тот же
output получит ошибку блокировки. Анализ запускается только после успешного
завершения producer и проверки всех score shards.

Если generator завершился с ошибкой, scorer обрабатывает уже готовые shards,
затем команда возвращает ошибку без анализа. При ошибке scoring новые CPU-задания
останавливаются, generator продолжает сохранять ответы, а команда завершается
с ошибкой после его окончания. Изоляция не ослабляется. `Ctrl-C`/`SIGTERM`
останавливают принадлежащий runner процесс генерации; Landlock scoring
прекращается между outputs после завершения текущего ограниченного вызова.
После отключения сервера состояние восстанавливается из файлов, а не из tmux.

Для продолжения используется та же команда с `--resume`. Готовые sample/score
shards проверяются и переиспользуются. При отсутствии недостающих генераций
модель не загружается. Generation modules и source fingerprints не изменены;
реальные Landlock/Docker scorer identities также совместимы с прежними runs.
Mock scorer хеширует весь scoring.py: старые mock runs требуют нового output.

Для обновления серверного checkout выполнять следующие команды после окончания
текущих процессов. Запускать из корня репозитория: прежняя standalone-копия
`outputs/text_backend_validation/adaptive_text` автоматически не обновляется.

```sh
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
git pull --ff-only
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-oracle-study \
  --config outputs/text_pilot/config.resolved.json --output outputs/text_pilot --resume
```

Saved resolved config сохраняет фактические размеры коллекции; новые defaults
добавляют scheduling settings. Для расширения добавить обычные `--set` overrides.
Повторный запуск полностью готовой коллекции только проверит данные и обновит
анализ. Этот режим уменьшает CPU-хвост на GPU-сервере с idle timeout, но не
гарантирует хвост короче timeout при медленном/сломавшемся scoring.

### Sandbox

Основной серверный executor — `landlock`, Docker не требуется. Для Linux
x86_64/aarch64 необходимы Landlock ABI >=3 и libseccomp. На mlspace проверены
ABI 4 и libseccomp.so.2; root, установка daemon и изменения mounts не нужны.

Каждый ответ обрабатывает **новый отдельный процесс**. До исполнения решения:

- загружаются доверенные upstream helpers/NumPy/math и читается вход;
- проверяется отсутствие фоновых threads; очищается environment;
- закрываются все fd кроме stdin/stdout/stderr;
- Landlock запрещает все file read/write/exec/create/remove/rename/truncate;
- seccomp включает syscall allowlist: open, сеть, fork/clone, exec, ptrace,
  process_vm и сигналы другим процессам не разрешены;
- выставляются no_new_privs, запрет dump, CPU/address-space limits.

После проверки действующих ограничений child отправляет подтверждение.
Родитель независимо ограничивает wall time и stdout/stderr, убивает только
свой worker в отдельной session. Никакого kill по UID/имени процесса нет.
Worker получает данные через pipe, не через общие файлы. Исходные каталоги,
права и mounts коллег не меняются. Landlock не применяется к parent/collector.

Если confinement не включился, scoring завершается инфраструктурной ошибкой
**до допуска сгенерированного кода**. Fallback на обычный exec отсутствует.
Это процессная изоляция с общим Linux kernel, не VM security boundary.

Параметры: `scoring.python` (отдельный CPU interpreter с NumPy),
`timeout=5`, `memory_mb=512`, `output_bytes=65536`, `startup_timeout=30`, `workers=2`.
Memory — RLIMIT_AS адресного пространства; worker без CUDA/Torch. Startup
лимит отдельно от execution timeout. Предельно большой вывод/авария execution
дают execution_error; превышение wall time — timeout.

```sh
python -m adaptive_text score "${TEXT_ARGS[@]}"
```

Режим Docker сохранён как альтернативный executor. Для него сначала собрать image:

```sh
docker build -t adaptive-text-scorer:1 containers/text-scorer
python -m adaptive_text score "${TEXT_ARGS[@]}"
```

Scorer вызывает helpers **из указанного upstream `sandbox_gsm8k.py`**.
Hash этого файла, runner и фактический Docker image ID фиксируются.
Контейнер запускается без сети, read-only, непривилегированным пользователем,
без capabilities, с лимитами CPU/memory/PID. На хост не монтируются датасеты,
домашний каталог или веса — только runner и upstream scorer read-only.
Каждый ответ исполняется в отдельном child process с timeout.

Scoring statuses: correct, wrong_answer, invalid_code, missing_function,
timeout, execution_error. Только correct даёт reward=1. Ошибки генерации не
пересэмплируются. Сбой запуска контейнера считается инфраструктурной ошибкой
и останавливает scoring, сохраняя все outputs.

Вложенный Docker на mlspace не используется: серверный контейнер имеет
общие mounts, которые нельзя считать disposable. Backend Python/CUDA
не требуются на scoring машине. При переносе данных
нужно сохранить `collection.json`, `data`, `samples` и указать доступный
`scoring.upstream_scorer`. Во избежание изменения scoring semantics использовать
тот же закреплённый upstream файл.

## Анализ и смысл метрик

```sh
python -m adaptive_text analyze-oracle "${TEXT_ARGS[@]}"
```

Для анализа не нужны CUDA, S-FLM imports и Docker. Нужны samples, scores,
collection/scoring manifests. Из config для перестроения анализа используется
раздел allocation; фактические K/числа rollout берутся из collection manifest.

`u_est(x,K)` — доля правильных ответов в est pool. По ней строятся policies.
`u_eval(x,K)` — независимая оценка качества. Для policy pi:

`accuracy = mean_x sum_K pi(K|x) * u_eval(x,K)`.

Это ожидаемый pass@1, а не best-of-S. Independent выбирает общую q(K) с
максимальной est accuracy при средней стоимости <=B; смесь может использовать
несоседние K. Oracle выбирает отдельную смесь для каждого вопроса по est.
Разрешено не тратить весь cap, если лишнее compute не повышает utility.

Все K должны иметь фиксированный actual NFE на всех вопросах/rollout. Если
это неверно, анализ явно останавливается: оценивать переменную стоимость
через будущие eval outcomes и затем выбирать policy нельзя.

95% CI — paired bootstrap вопросов с сохранением всех K и rollout внутри
вопроса. Policies при bootstrap фиксированы. Это uncertainty измерения
конечновыборочной policy, **не CI для истинного oracle**. `oracle_stability`
показывает результат при разном количестве est rollout с неизменным eval pool.
Oracle approximation на eval может проиграть independent из-за шума est.

Для compute-for-accuracy находится минимальный NFE смеси уже измеренных
policy points; extrapolation отсутствует. Это **descriptive eval envelope**,
не способ выбирать deployment policy по test gold. Фактические шумные точки
сохраняются отдельно; монотонность не навязывается им молча.

Compute savings: `1 - C_oracle(A)/C_independent(A)`.
Speedup: `C_independent(A)/C_oracle(A)`. Scorer, загрузка модели и router
overhead не входят в DLM NFE. Router пока отсутствует.

Основные артефакты:

- `data/manifest.json`, `config.resolved.json`, `collection.json`, `backend.json`;
- `samples/*.jsonl`, `scores/*.jsonl`, `scoring.json`;
- `utility_counts.json`, `policies.json`, `analysis.json`, `frontier.csv`, `report.md`;
- `plots/frontier.png`, `compute_for_accuracy.png`, `compute_gain.png`,
  `oracle_stability.png`, `diagnostics.png`.

## Проверки

```sh
conda run -n llm env MPLCONFIGDIR=.cache/matplotlib \
  python -m pytest tests/test_text*.py -q
```

Тесты проверяют gold isolation, независимость выбора policy от eval labels,
LP на известных примерах, nonadjacent mixtures, cost caps, interrupted resume,
дополнение таблиц, incomplete/corrupt shards, scoring fixtures и Docker boundary.
CPU tests не заменяют actual H100 checkpoint smoke или контейнерный integration
test; ограничения реальной проверки записываются отдельно.

Проверка 2026-10-24: полный H100 SDPA + Landlock pipeline прошёл на 4 вопросах
GSM8K train при K=32/64/128 (24 генерации), с actual NFE=K, без изменённых prefix
и без оставшихся MASK. Это технический smoke, не оценка accuracy/oracle gap.
На Linux также прошли реальные sandbox-тесты: file read/write/delete/rename,
сеть, exec, signal, independent wall timeout, output cap, upstream scorer
fixtures (math/print/invalid/timeout/memory exhaustion). На macOS Linux tests
пропускаются; они не заменяются mock-проверкой безопасности.
Итоговый локальный suite: 95 passed, 14 Linux-only skipped. На сервере
20 attention/sandbox integration checks прошли без пропусков. Необязательный
FA3 режим отдельно прошёл model/scoring smoke на одном вопросе при K=32.
Audit готового pilot-конфига: generation ready=True, scoring ready=True.

## Готовый запуск на mlspace

После обновления кода проекта, из его корня:

```sh
PYTHONPATH=src python -m adaptive_text audit \
  --config configs/text_mlspace_pilot.yaml --output outputs/text_pilot
PYTHONPATH=src python -m adaptive_text run-oracle-study \
  --config configs/text_mlspace_pilot.yaml --output outputs/text_pilot --resume
```

Этот конфиг использует уже подготовленные checkout, checkpoint и отдельный
venv в `outputs/text_backend_validation/` на сервере. Исходная conda-среда
`ammarchenko_looplm` не менялась. После [измерений 2026-10-25](performance_text_h100.md)
конфиг использует batch=64 и 4 scorer workers; полный pilot ожидается за
25–30 минут на свободной H100. Старые batch=2 коллекции продолжать с их
исходным конфигом; для смены batch нужен новый output. Для oracle-объёма
в том же output увеличить
`data.questions=512`, `sampling.est=16`, `sampling.eval=16`.

Проверочная копия пакета и этого конфига уже переданы в отдельную директорию
сервера. Её можно запустить до обновления основного checkout:

```sh
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm/outputs/text_backend_validation
PYTHONPATH=. venv/bin/python -m adaptive_text run-oracle-study \
  --config text_mlspace_pilot.yaml --output ../text_pilot --resume
```

Этот запуск соберёт 256 * 3 * (4+4) = 6,144 решения. Полный pilot автоматически
при реализации не запускался. Старые технические smoke directories не нужно
очищать или переиспользовать: код/adapter fingerprint изменился, новый pilot
должен иметь отдельный output.
