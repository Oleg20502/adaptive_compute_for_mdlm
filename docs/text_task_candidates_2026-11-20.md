# Задачи кроме GSM8K: проверка источников 2026-11-20

Проверены официальные статьи, repositories, model/dataset cards. Веса не
скачивались, GPU smoke новых моделей не выполнялся. Ни одна новая задача этим
документом не утверждается автоматически; ниже кандидаты и рекомендации.

Важно различать base training corpus, downstream evaluation и router training.
Наши маленькие модели обучались на TinyGSM; GSM8K — benchmark и источник
router splits. Оценка Dream на HumanEval не означает обучение на HumanEval test.

## Где обучались небольшие модели и какие есть релизы

| Семейство | Другая подтверждённая область | Релиз/источник |
|---|---|---|
| MDLM | LM1B, OpenWebText, language modeling | [MDLM repository](https://github.com/kuleshov-group/mdlm), HF `kuleshov-group/mdlm-owt` |
| IDLM, именно inverse-distilled | OWT; отдельные conditional TinyGSM варианты | [Official README](https://github.com/David-cripto/IDLM): `kekchpek/idlm-mdlm`, `kekchpek/idlm-duo`, `kekchpek/idlm-dcd` — OWT |
| DUO | LM1B и OWT в статье; public OWT base/distilled checkpoints | [Paper](https://arxiv.org/html/2506.10892v1), [repository](https://github.com/s-sahoo/duo) |
| S-FLM / FLM и retrained MDLM/DUO | OWT помимо TinyGSM | [OWT weights inventory](https://huggingface.co/jdeschena/s-flm/tree/main/owt): `mdlm.ckpt`, `duo.ckpt`, `flm.ckpt`, `sfm.ckpt` |
| S-FLM и baselines на Sudoku | Synthetic9×9, training/evaluation scripts | [Official README](https://github.com/jdeschena/s-flm) прямо говорит: released Sudoku checkpoints **нет** |

IDLM OWT статья использует GenPPL под GPT-2 Large и entropy:
[paper](https://arxiv.org/html/2602.19066v1). Нельзя путать этот IDLM с новой
отдельной моделью I-DLM/Introspective Diffusion, которую также выдаёт поиск.

OWT — удобный путь сохранить небольшие архитектуры и сравнить teacher/student,
но безусловная генерация не задаёт prompt x для нашего prompt-router. Возможное
новое исследование: фиксированный prefix → continuation. Это адаптация протокола,
не готовый опубликованный conditional benchmark каждого OWT checkpoint.

В DUO и MDLM встречаются zero-shot perplexity datasets вроде WikiText/AG News.
Это не свидетельство отдельного обучения классификатора или instruction model
на этих задачах. Likelihood/NELBO evaluation также не заменяет качество samples
при разных K. K при оценке likelihood может означать число оценок интеграла,
а не inference budget генерации.

## Готовые большие checkpoints

- [Dream-v0-Base-7B](https://huggingface.co/Dream-org/Dream-v0-Base-7B),
  [Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B).
  [Official evaluation recipes](https://github.com/DreamLM/Dream#evaluation)
  разделяют likelihood-based MC задачи, generation math/code/BBH и planning.
- [Dream-Coder-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-Coder-v0-Instruct-7B),
  [official code](https://github.com/DreamLM/Dream-Coder): специализированный code
  model, public adaptation/SFT/RL recipes и evaluation, включая LiveCodeBench.
- [DiffuCoder-7B-Instruct](https://huggingface.co/apple/DiffuCoder-7B-Instruct),
  [official code](https://github.com/apple-aiml-research/ml-diffucoder): code model,
  есть Base/Instruct/cpGRPO. Sampler exposes generation length, steps и temperature.
- [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct),
  [official eval details](https://github.com/ML-GSAI/LLaDA/blob/main/EVAL.md):
  MATH, HumanEval, MBPP, IFEval и общие reasoning benchmarks.

Это проверка наличия релизов, не готовые pinned manifests. После выбора нужны
revision, SHA-256, exact sampler/code и воспроизводимый quality-vs-NFE screen.
Для проверки *задач* на одном backbone разумно сначала взять general Dream Base
для Countdown и code; специализированную code модель добавить отдельно.

## Кандидаты задач

### Code generation: основной новый домен

Reward — единица, если один сгенерированный ответ проходит все заданные tests.
Utility — вероятность успеха одного ответа, т.е. pass@1 по rollout. Число rollout
для оценки utility не является pass@S и не должно увеличивать deployment budget
за счёт best-of-S selection. [EvalPlus](https://github.com/evalplus/evalplus)
даёт усиленные HumanEval+/MBPP+ tests.

Для router train нужны отдельные тысячи задач с tests: например,
[APPS](https://huggingface.co/datasets/codeparrot/apps) train5000 или
[TACO](https://huggingface.co/datasets/BAAI/TACO) train25443. Это кандидаты, не
проверенный набор: фильтровать missing tests, слишком длинные/сложные задачи,
различать stdin/stdout и function-call интерфейсы. Нужен reference-solution audit
scorer. Не обучать router на HumanEval/MBPP test. Проверять cross-dataset дубли
и известные пересечения с base/post-training corpus; их полное отсутствие не
гарантируется открытым происхождением данных.

Плюс — настоящая новая область при прежней бинарной utility постановке.
Минус — длинные ответы, более дорогой7B inference и выполнение многих tests.
Наш Landlock/seccomp infrastructure полезен, но GSM8K scorer не совместим
автоматически: нужен отдельный корректный code-test runner.

### Countdown: быстрый контролируемый oracle

[Official Dream planning script](https://github.com/DreamLM/Dream/blob/main/eval/eval_dream_gen_planning.sh)
использует Dream Base, cd4, max_new_tokens32, steps32 и temperature0.
[Evaluator](https://github.com/DreamLM/Dream/blob/main/eval/eval_planning.py)
задаёт four numbers→target и eight few-shot examples. Это оценка готового
general model, не отдельный task-trained checkpoint.

Для нового router dataset можно генерировать собственные задачи, проверять
решаемость exact solver и score выражения по arithmetic constraints и
использованию исходных чисел. Не использовать произвольный eval. Разбить
уникальные canonical number-multiset/target задачи до augmentations.
Difficulty features/strata: количество чисел, минимальная глубина решения,
необходимость деления/отрицательных промежуточных результатов. Не путать это
с proof of adaptive gap: сначала oracle.

Короткий output и дешёвый verifier делают пилот удобным. Но это всё ещё
арифметическое planning; code даст более сильное свидетельство нового домена.

### Sudoku

У Dream официальный planning benchmark — **4×4**, не9×9:
[exact evaluator](https://github.com/DreamLM/Dream/blob/main/eval/eval_planning.py),
[verifier](https://github.com/DreamLM/Dream/blob/main/eval/sudoku_metric.py).
Verifier проверяет строки, столбцы, подблоки и сохранность clues, а не только
совпадение с одним gold решением. Official generation canvas24 tokens.

Можно синтезировать train/dev, контролировать clues и solver difficulty.
Нужно проверять uniqueness при заявленной единственности, дубликаты и
symmetry leakage. Не смешивать результаты с9×9 S-FLM протоколом. Для4×4
сначала проверить saturation; готовность Dream к9×9 из этих результатов не следует.

### MATH

У Dream/LLaDA есть generation evaluation на MATH. Это проверка переноса на
другую математическую сложность, но не такой сильный domain change, как code.
Train router на train pool; MATH-500 оставить для финального test, а не пытаться
сделать из него тысячи независимых train задач. Symbolic equivalence scorer
и answer extraction требуют fixtures; exact string comparison недостаточно.

### OpenWebText continuation

Предлагаемый x — prefix, y — фиксированной длины continuation. Reward можно
определить через среднюю log-prob под отдельным AR evaluator, условленным на
prefix. Нельзя усреднять per-example PPL как линейную utility: оптимизировать
per-token log-score/NLL, а PPL получать преобразованием агрегата. Отдельно
проверять diversity, повторы и conditional coherence: evaluator likelihood
можно улучшить шаблонными/повторяющимися samples. Эти ограничения делают кейс
менее чистым, чем задачи с проверяемой правильностью.

### Simplification/paraphrase/summarization

[DiffuSeq](https://github.com/Shark-NLP/DiffuSeq): Wiki-alignment/Wiki-Auto,
QQP, Quasar-T question generation, Commonsense Conversation. README содержит
авторские Google Drive ссылки на checkpoints; сами файлы не проверены.
[TESS paper](https://aclanthology.org/2024.eacl-long.144/): summarization CNN/DM,
paraphrase, simplification и question generation; code доступен, готовые веса
по просмотренному README не подтверждены.

Мягкие rewards вроде sentence-level ROUGE-L/SARI/BERTScore поддерживают наш
utility-table/LP подход, но меняют научную интерпретацию. Corpus BLEU нельзя
просто разложить в среднее sentence BLEU. ROUGE не гарантирует factuality;
LLM judge добавляет другой источник ошибки. Сначала зафиксировать metric,
затем oracle gap; начинать с MBR/best-of-many decoding не стоит.

## Рекомендуемая последовательность — предложение

1. Один pinned **Dream-v0-Base-7B**, первые screens на Countdown и code,
   проверка official prompt/scorer до сбора больших labels.
2. Countdown — быстрый oracle на свежих synthetic задачах. Code — основной
   candidate для убедительного переноса за пределы math word problems.
3. При ненулевом oracle gap учить отдельные task routers, затем реальные
   routed measurements с matched independent. Не переносить автоматически
   готовые GSM8K head weights на новые задачи.
4. При необходимости усилить code case Dream-Coder/DiffuCoder; OWT continuation
   оставить отдельной веткой для сравнения малых MDLM/IDLM/DUO архитектур.

Начать со screen128–256 задач и нескольких K. Для короткого Countdown возможна
пробная сетка4/8/16/32; для24-token Sudoku4×4 —4/8/16/24. Это гипотезы для
screen, не зафиксированные final grids. Для code сначала проверить32/64/128/256
при фиксированном canvas и измерить quality floor и actual NFE.

При temperature0 и полностью детерминированном decoder повторные S не нужны:
одна ячейка даёт один outcome. При stochastic sampling снова отдельные est/eval
rollouts. Точно измерять model forwards, включая CFG/extra forwards, фиксировать
block size, length, temperature и prompt. На переменных длинах нужен контроль
length/compute strata и latency/FLOPs помимо NFE. Не переносить время наших
малых TinyGSM моделей на7B по одной только сетке K.
