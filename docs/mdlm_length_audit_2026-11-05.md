# Длины GSM8K перед MDLM confidence sampling

CPU-аудит от 5 ноября 2026 года. Tokenizer точно совпал по content hash с сохранённым backend; prefix IDs проверены на 768 существующих генерациях IDLM. Official test не читался.

L = 512 − (1 BOS + question tokens + separator tokens). Это ёмкость masked suffix, включая будущие EOS/PAD, а не длина полезного Python-кода.

| Split | N | min L | p5 | median | mean | p95 | max L | L<128 | L<256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train4096 | 4096 | 315 | 408 | 453 | 448.46 | 476 | 497 | 0 | 0 |
| calibration512 | 512 | 358 | 406.1 | 453 | 449.07 | 476.45 | 487 | 0 | 0 |
| dev_legacy512 | 512 | 353 | 413 | 455 | 451.38 | 477 | 486 | 0 | 0 |
| dev_new1536 | 1536 | 286 | 407 | 452 | 448.45 | 477 | 491 | 0 | 0 |
| dev2048 | 2048 | 286 | 407.35 | 453 | 449.18 | 477 | 491 | 0 | 0 |
| unused817 | 817 | 364 | 408.8 | 453 | 448.84 | 475 | 490 | 0 | 0 |
| official_train7473 | 7473 | 286 | 408 | 453 | 448.74 | 476 | 497 | 0 | 0 |

## Эталонные решения GSM8K

Это сохранённые текстовые рассуждения GSM8K, не Python-решения TinyGSM. Длины измерены по строкам gold_answer как они хранятся, без добавления special tokens. Gold использован только в этом описательном CPU-анализе.

| Split | Median | p95 | max | Длиннее suffix |
|---|---:|---:|---:|---:|
| train4096 | 113 | 230.25 | 454 | 2 / 4096 |
| calibration512 | 110 | 236.45 | 381 | 1 / 512 |
| dev2048 | 113 | 231 | 433 | 0 / 2048 |
| official_train7473 | 113 | 232 | 454 | 4 / 7473 |

## Сохранённые генерации IDLM

Только eval rollout0 исходного text_pilot, до первого EOS (EOS не включён); без EOS длина цензурирована границей suffix. Это существующий standard IDLM, не MDLM и не confidence. Генерации не пересчитывались и программы не исполнялись.

| K | Вопросов | Median до EOS | p95 | Без EOS |
|---|---:|---:|---:|---:|
| 32 | 256 | 123 | 224.5 | 11 |
| 64 | 256 | 117.5 | 188.5 | 2 |
| 128 | 256 | 117 | 194 | 3 |

![Length distributions](assets/mdlm_length_audit/lengths.png)

Воспроизведение из корня репозитория: `python docs/analysis/audit_mdlm_lengths.py`. Нужны сохранённый tokenizer_export.json, исходные data/samples, NumPy, tokenizers и Matplotlib. Числа/hashes: summary.json; сырые длины без вопросов/gold: per_question.csv и idlm_output_lengths.csv.

## Вывод для сетки K

- K32/64/128 и256 допустимы у всех7473 вопросов без пустых шагов.
- Общий предел гарантированно непустых reveal steps по этому набору —286.
- При K512 с K_eff=min(K,L) все вопросы насыщаются; mean cost на dev2048
  будет449,18 NFE, а не512. Эту точку нельзя смешивать с постоянным cost512.
- В текущем протоколе раскрывается весь suffix, ранняя остановка по EOS
  выключена. Длины gold/программ не задают фактическую длину decode buffer
  и не используются для выбора числа масок на inference.
- Сначала deterministic confidence: argmax token, confidence=max probability,
  фиксированный tie-break, один output/question/K. Увеличивать нужно число
  вопросов, а не число повторений идентичного greedy output.

[Обновлённый план](mdlm_replication_plan.md) описывает deterministic oracle
как retrospective perfect-information ceiling; он отличается от прежнего
stochastic est/eval протокола. Одной генерации достаточно для binary utility,
но вопросная generalization uncertainty сохраняется.

## Воспроизводимость

Скрипт: [audit_mdlm_lengths.py](analysis/audit_mdlm_lengths.py).
Экспорт точного существующего tokenizer без model load:
[export_cached_text_tokenizer.py](analysis/export_cached_text_tokenizer.py).
На сервере экспорт выполняется в прежней backend venv с HF_HUB_OFFLINE=1
и TRANSFORMERS_OFFLINE=1; он проверяет fingerprint по saved backend.json.
JSON экспорта сохраняется локально в outputs/mdlm_length_audit/tokenizer_export.json.
Анализ затем работает локально в conda llm без сети и GPU.

[Числа, hashes и provenance](assets/mdlm_length_audit/summary.json).
Per-question CSV лежат в outputs/mdlm_length_audit; текста вопросов/gold в них нет.
Никаких весов не загружали, генераций/API-запросов не выполняли,
серверные исходные файлы не изменяли.
