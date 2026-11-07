# Stochastic confidence MDLM: сначала oracle, затем router

Этот запуск собирает только dev2048 oracle experiment. Train labels и обучение
роутера будут отдельным следующим этапом. Используются прежние protected
GSM8K IDs, checkpoint MDLM, EMA, tokenizer, prompt, context512 и Landlock/seccomp
scorer из завершённого `outputs/text_mdlm_oracle_k256`. Этот source-root задаёт
прежние splits/checkpoint и не добавляет K256 в новый запуск. Official test не читается.

## Запуск на mlspace в tmux

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-mdlm-stochastic-study \
  --config configs/text_mdlm_stochastic.yaml \
  --source-root outputs/text_mdlm_oracle_k256 \
  --output outputs/text_mdlm_stochastic_oracle_k128 --resume \
  2>&1 | tee -a outputs/text_mdlm_stochastic_oracle_k128.log
```

Новые dependencies не нужны. GPU-запуск выполняет пользователь.
Для отдельного короткого smoke/benchmark без основной генерации можно добавить
`--stage smoke`. Затем та же команда без этого параметра продолжит сбор.
Продолжение после прерывания — повторить исходную команду с `--resume`.

## Sampler

`generation.sampler=confidence_categorical`, `sampling.protocol=stochastic`.
Это наша отдельная адаптация confidence decoding поверх frozen upstream MDLM.
Она не является ancestral sampler и не заявляет точного восстановления
исходного autoregressive/joint data distribution.

1. Фиксированный prefix; весь suffix до512 первоначально MASK.
2. На каждом шаге один denoiser forward. Для каждой masked position заново
   предлагается token из categorical распределения модели при temperature1,
   top-p1. MASK исключён, EOS/PAD и прочие upstream tokens разрешены.
3. Sampling реализован Gumbel-max `log p − log Exp(1)` в float64.
   Чанки по1024 masked positions ограничивают временную память. Chunk size
   записан в generation identity: изменение может менять RNG stream.
4. Confidence — исходная log probability **сэмплированного** token. Это не
   максимум probability и не зашумлённый Gumbel score. Среди masked positions
   фиксируются самые уверенные. При равенстве confidence — меньший индекс позиции.
5. Квоты прежние: `L // K`, первые `L % K` шагов получают ещё один token.
   Принятые tokens больше не меняются. Remasking и ранней остановки по EOS нет.
6. Проверяются prefix/committed tokens, отсутствие финальных MASK и ровноK
   измеренных backbone calls. K>L отклоняется до большого запуска.

Такое сочетание categorical proposals и unperturbed sampled-token confidence
соответствует механике low-confidence decoding в
[LLaDA generate.py, pinned revision](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py#L159-L181).
Batch prefix, численная реализация sampling и проверки здесь собственные;
побитовая эквивалентность LLaDA не заявляется.

Одинаковые jobs/seed должны воспроизводиться на том же окружении. Другие seeds
дают независимые потоки proposals; конкретный ответ может совпасть. Batch jobs
фиксируются в manifest. Изменение batch composition не обязано сохранять output.
Детерминированное выполнение kernels не превращает categorical sampler в greedy.

## Объём и планирование 52 часов

K32/64/128, dev2048, независимые pools est/eval. В YAML64/64 заданы как
**верхние границы**, а не обещание уложиться с ними в52часа: categorical sampling
дороже greedy, и его H100 throughput до запуска неизвестен.

Команда последовательно выполняет:

1. Проверку frozen manifest/checkpoint/tokenizer и длин всех protected splits.
2. Smoke64 legacy questions ×3K ×est1/eval1 с параллельным scoring.
3. Benchmark **фиксированного batch64**: warmup1, repeats3 на каждомK.
4. Same-job seed probe: один seed дважды, другой seed отдельно; NFE/prefix/MASK.
5. Фиксацию `main_plan.json` до основной генерации. Выбирается наибольшее
   одинаковое S для est/eval, кратное8 и не выше64, по прогнозу времени52часа.
   Учитываются10% запас и30мин reserve. Выбор не зависит от accuracy.
6. Основной сбор2048 ×3K ×2S outputs и анализ сетки K32/64/128.

Например, S64 —786 432 outputs, S48 —589 824, S32 —393 216.
План использует `2 × ceil(2048/64) × sum(batch_seconds[K])` на единицуS.
Batch и attention автоматически не меняются. При OOM основная генерация
не начинается; batch можно изменить в новом output.

Прогноз не является гарантией deadline: competing load, filesystem и scorer
могут изменить throughput. Команда не обрывает неполную таблицу по таймеру.
Если требуется больше64 rollout и время позволяет, верхние границы можно
заранее изменить через `--set sampling.est=128 --set sampling.eval=128`.
Параметры target/reserve/safety и кратность находятся в `stochastic_mdlm.*`.
После записи plan и начала main эти настройки не меняются при resume.

## Анализ

Сохраняются бинарные результаты **каждого независимого rollout**. Utility —
mean success probability по est; frozen oracle policy строится по этим оценкам,
а качество измеряется только на eval. Это finite-sample oracle approximation,
не perfect-information ceiling детерминированного experiment.

Для legacy512, new1536 и combined2048 отдельно строятся результаты:

- Fixed-K accuracy с question-bootstrap CI.
- Oracle allocation только для K32/64/128.
- Independent с тремя действиями, оптимизированный по est.
- Gain при cap, равном **фактическому** mean NFE oracle. Если лучший independent
  не расходует весь cap, его меньшая actual cost явно сохраняется.
- Est-size sensitivity1/2/4/8/16/32/48/64 и фактическогоS на caps48/64/80.
- Compute-for-accuracy, NFE savings/ratio, allocations и marginal gain diagnostics.

Oracle: SciPy LP, mean cost≤B, с предпочтением меньшей стоимости среди
selection-optimal решений. Основные сравнения на caps48/64/80; дополнительно
кривые32…128 с шагом4.
5000 paired bootstrap по вопросам условно на est-selected oracle policies.
В каждом повторе independent смесь заново сопоставляется с actual mean cost
oracle по фиксированным est means. Это не интервалы для неизвестного true oracle и не учёт всех эффектов selection.
Разные pools не заменяют protected splits будущего router.
Обратные кривые описательные, строятся из eval outcomes; NFE ratio не называется
измеренным latency speedup. Priors/greedy labels не подмешиваются в stochastic data.

## Артефакты

Корень: `study.json`, `config.resolved.json`, `frozen_data.json`, `identity.json`,
`main_plan.json`, `audit/`, `preflight.json`, `smoke/`, `benchmark/`, `probe/`.

`oracle/`:

- `collection.json`, `config.resolved.json`, `backend.json`, `pipeline.json`,
  `scoring.json`, atomic `samples/` и `scores/`.
- `utility_table.npz/json`: IDs, measured costs, cohort mask, est/eval rewards
  размерности question×K×rollout и SHA/provenance.
- `policies.npz`, `per_question.npz`, `bootstrap_gains.npz`,
  `bootstrap_{legacy,new,combined}.npz`.
- `analysis.json`, `report.md`, графики в `plots/{legacy,new,combined}/k128`.

Таблицу и анализ можно пересоздать из shards без загрузки модели:

```bash
PYTHONPATH=src outputs/text_backend_validation/venv/bin/python -m adaptive_text analyze-oracle \
  --config outputs/text_mdlm_stochastic_oracle_k128/oracle/config.resolved.json \
  --output outputs/text_mdlm_stochastic_oracle_k128/oracle
```

Повторный scoring сохранённых outputs аналогично выполняется командой `score`
с тем же resolved config. Готовые generation shards при resume не пересчитываются;
при scoring-only resume модель не загружается. Результаты greedy остаются отдельно.
Ранее завершённый greedy labels/features cache пригоден для head-only followups
без требования совпадения текущего generation code; для новых greedy labels
строгая проверка соответствия decoder исходному oracle сохраняется.
