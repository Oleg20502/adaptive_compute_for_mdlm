# Кандидаты для переноса adaptive budget: проверка 2026-11-12

Задача: расширить MDLM/IDLM эксперименты на готовые TinyGSM checkpoints с
conditional question→Python-code generation и GSM8K scoring. Наши base models
обучены на TinyGSM, router — на защищённых GSM8K train splits. Совпадение benchmark
GSM8K само по себе не означает совпадения base training corpus.

Проверены официальные model cards, release repositories, scripts и Hugging Face
API. Веса не скачивались, не десериализовались, GPU smoke не выполнялся.
API inventory: [JSON](assets/model_candidates_2026-11-12.json). В нём текущие
revisions, имена файлов, размеры и заявленные LFS SHA-256. Это не замена локальной
checksum-проверке после скачивания.

## Ближайшие кандидаты

Все пути ниже, кроме IDLM-Duo, относятся к HF `jdeschena/s-flm`, revision
`3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9` — тому же pinned revision, откуда взят
наш MDLM. [Model card](https://huggingface.co/jdeschena/s-flm),
[official README](https://github.com/jdeschena/s-flm).

| Кандидат | Checkpoint | Смысл эксперимента |
|---|---|---|
| DUO | `tinygsm/duo.ckpt` | Другая discrete diffusion: uniform-state, допускает пересмотр токенов |
| IDLM-Duo | `kekchpek/idlm-duo-tynigsm`, `idlm-duo-tynigsm.ckpt` или EMA `model.safetensors` | Сравнение teacher/student: MDLM→IDLM-MDLM и DUO→IDLM-Duo |
| S-FLM, SphereArch | `tinygsm/sfm/sphere_arch_truncated_adaptive_no_renorm.ckpt` | Continuous spherical flow; основная версия S-FLM |
| S-FLM, DiT | `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt` | Удобный bridge: смена continuous transport без SphereArch |
| FLM | `tinygsm/flm/default.ckpt`, `tinygsm/flm/caps.ckpt` | Continuous flow в one-hot пространстве; низкий приоритет по quality floor |
| CANDI | `tinygsm/candi/lr3e-4.ckpt`, `tinygsm/candi/lr1e-3.ckpt` | Hybrid discrete/continuous baseline; низкий приоритет по quality floor |

Релиз S-FLM указывает TinyGSM,250k training steps и SmolLM-135M tokenizer.
Последнее — tokenizer, не утверждение, что backbone является pretrained SmolLM.
В статье общий основной backbone12layers/12heads/hidden768; IDLM-Duo card указывает
167928865 parameters, context512 и vocabulary49153.
[IDLM-Duo card](https://huggingface.co/kekchpek/idlm-duo-tynigsm).

DUO SHA-256: `b068484958c5e31d95ecd2717aa65a98782749acccfd5f00cee46015d9679f8f`.
SphereArch SHA-256: `f015e6113f02b500d4a1210bf5d6eb64fcf92d15b5660962c635041a1cd18b63`.
IDLM-Duo revision: `9d20070c741c61baf81ff5caea0c7fbe2e9e8426`;
Lightning SHA-256: `d80b360e9362eb2f99ab4b127d1d83f39453382538aa91c0b94f5ca501c9bb01`.

[Официальный DUO eval script](https://github.com/jdeschena/s-flm/blob/main/scripts/sample/tinygsm/duo.sh)
использует `algo=duo-base`, ancestral sampler, context512.
[SphereArch script](https://github.com/jdeschena/s-flm/blob/main/scripts/sample/tinygsm/sfm_sphere_arch_truncated_adaptive_no_renorm.sh)
использует `algo=sfm`, `sampler=sfm`, exact/sample velocity и top-k velocity option.
В имени S-FLM `adaptive` означает noise schedule, а не обученный per-question
router allocation, который исследуется здесь.

Оба algo time-conditioned; текущий строгий MDLM loader/feature Encoder с требованием
`time_conditioning=False` не является готовым backend для них. Потребуются отдельные
load profiles и согласованный noise/time state для question-only features. Наш
confidence sampler MDLM не переносится на uniform diffusion или continuous latents
без нового определения. Для первой проверки берём official sampler.

### Почему FLM/CANDI не в первой очереди

В [S-FLM paper, §4.2/Table2](https://arxiv.org/html/2605.11125v1#S4.SS2)
на GSM8K test при T1 и1024steps: FLM0.3%, CANDI0.2%, SphereArch S-FLM12.4%
с exact velocity и18.0% с top-1 velocity. Авторы также сообщают <1% FLM/CANDI
при оптимизированных schedules. Это опубликованные режимы, а не наши измерения;
другой sampler может изменить quality. До большого сбора нужен дешёвый quality
screen. OWT checkpoints из оригинального FLM repo не удовлетворяют TinyGSM
требованию; нужны именно TinyGSM retrain checkpoints из S-FLM.

## Дополнительные подтверждённые релизы

### MDLM-MMD

- [Official branch README](https://github.com/yandex-research/dlm-mmd/tree/mdlm-mmd),
  [raw README](https://raw.githubusercontent.com/yandex-research/dlm-mmd/mdlm-mmd/README.md).
- HF `yresearch/MDLM-MMD-TinyGSM`, `model.ckpt`, revision
  `2d822472911d432cc1cdc22f3ef1a74424b946e0`.
- Инициализация из нашего TinyGSM MDLM `jdeschena/s-flm/tinygsm/mdlm.ckpt`,
  post-training на TinyGSM; тот же SmolLM tokenizer, prepared corpus
  `yresearch/tinygsm-smollm`.
- Авторы сообщают ≈54% GSM8K test accuracy при≈49 mean forwards с confidence-threshold
  decoding. Это не matched сравнение с нашим dev и не обещание результата нашего sampler.
- Сильный контроль: перенос router на post-trained checkpoint. При threshold
  decoding cost зависит от вопроса; либо отдельная variable-cost постановка,
  либо fixed-budget sampler с предварительным новым quality screen. Нельзя считать
  threshold значением K или silently переносить reported49NFE на фиксированные49steps.

### ELF / ELF-MMD / ELF-MMD+IRD

- [Official branch README](https://github.com/yandex-research/dlm-mmd/tree/elf-mmd),
  [raw README](https://raw.githubusercontent.com/yandex-research/dlm-mmd/elf-mmd/README.md).
- HF `yresearch/ELF-MMD-TinyGSM`, revision
  `4a0cc714d67d0091f8c2c11008f2259cd016f773`.
- Проверены файлы `ELF-{B,M}/{elf,elf-mmd,elf-mmd-ird}/ckpt.pt`, `eval_config.yml`,
  `latent_stats.pt`, `metadata.json`. Релиз включает и base ELF TinyGSM.
- Latent conditional model, GPT-2 encoder/tokenization, preprocessing TinyGSM иной.
  Существующие текстовые IDs/splits/scorer можно сохранить; tokenization, prompt
  conditioning, decoder и latent normalization требуют отдельного adapter.
- README: ELF-MMD accuracy8/16/32/64steps =27.49/34.16/34.28/35.24%; +IRD =
  32.46/35.62/35.97/36.30%. Это авторский eval, не наши dev results.
- Интересная проверка continuous семейства с заметным качеством. Начальная сетка
  K8/16/32 — гипотеза для screen; возможно K4/8/16 даст больший динамический диапазон.
  Проверить дополнительный encoder/decoder compute и counting actual NFE.
- Same raw corpus != identical tokenized examples: filtering/length limits отличаются.

### BlockGen

- [Official repo](https://github.com/jdeschena/blockgen), HF `jdeschena/blockgen`,
  revision `46f962b8e0386a7d0a8a055e68a4bf9078904e9f`.
- Реальные EMA safetensors/config files подтверждены для
  `blockgen/single_block_size/16/tinygsm/{absorb,uniform}` и32,
  а также multi-block-size mixtures16/32.
- TinyGSM, SmolLM tokenizer,250ksteps. Новый blockwise/AR+diffusion протокол;
  сложнее интеграция и учёт стоимости: шаги на блок != total per-question NFE.
- Полезен позже для проверки beyond full-sequence diffusion, не самый быстрый
  следующий oracle experiment.

### FMLM+ / Posterior Refinement

- [Official repo](https://github.com/MananAg007/posterior-refinement) публикует
  TinyGSM training/eval scripts и ссылку на Google Drive `tinygsm.ckpt`.
- Наличие ссылки подтверждено, содержимое Google Drive folder и checksum не
  удалось проверить веб-инструментом; файл не скачивался. Более слабая степень
  верификации, чем у HF checkpoints выше.
- Refinement позволяет пересматривать predictions; дополнителен к continuous flow
  и few-step distillation. Нужно замерять реальные forwards по rounds/flow steps,
  а не принимать один внешний refinement round за один NFE.

## Рекомендуемый порядок

1. **DUO + IDLM-Duo**: минимально расширяют существующий experimental scaffold и
   дают вторую teacher/student пару. DUO teacher сначала проходит oracle screen.
2. **S-FLM SphereArch**, при необходимости DiT как bridge/ablation: другой механизм
   генерации при той же raw training distribution и familiar tokenization.
3. **MDLM-MMD** как сильный post-trained контроль; отдельно решить cost protocol.
4. **ELF-B/ELF-B-MMD** как более самостоятельное continuous-family обобщение.
5. FLM/CANDI — дешёвый negative/quality-floor screen, BlockGen/FMLM+ — следующая волна.

Для первых screen достаточно128–256 legacy dev вопросов, малых независимых pools
и широкой exploratory сетки. DUO кандидатK16/32/64/128, S-FLM8/16/32/64;
точки не фиксируются до actual NFE/quality screen. Нельзя заранее гарантировать,
что прежняя K32/64/128 даёт информативную frontier.

Нужны новые generation/utility tables и обучение router heads для каждого
checkpoint. Переиспользуются frozen question IDs/splits и scorer; собственные
features меняются вместе с моделью. Общий frozen encoder можно проверить
отдельно как перенос features, явно сохраняя его стоимость.

Для cross-model сравнения отчёт показывает gain против собственного independent
при matched actual compute; raw NFE не гарантирует одинаковый FLOPs/latency у
разных backbone/latent representations. Base training запускать не требуется.
