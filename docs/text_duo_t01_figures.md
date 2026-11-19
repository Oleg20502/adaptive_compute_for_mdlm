# DUO T=0.1: графики выбранных роутеров

Реальный routed eval dev2048/S128, первый forward входит в K.
Ниже та же серия графиков, что для IDLM/MDLM, для трёх сеток K.

## New1536 — основная оценка

| График | K8/16/32 | K8/16/32/64 | K16/32/64 |
|---|---|---|---|
| Accuracy vs mean NFE | [PNG](assets/text_duo_t01_figures/k8_16_32/new/accuracy_vs_mean_nfe.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/accuracy_vs_mean_nfe.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/accuracy_vs_mean_nfe.png) |
| Accuracy gain, п.п. | [PNG](assets/text_duo_t01_figures/k8_16_32/new/accuracy_gain_pp.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/accuracy_gain_pp.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/accuracy_gain_pp.png) |
| Accuracy gain, % | [PNG](assets/text_duo_t01_figures/k8_16_32/new/accuracy_gain_percent.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/accuracy_gain_percent.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/accuracy_gain_percent.png) |
| Compute for accuracy | [PNG](assets/text_duo_t01_figures/k8_16_32/new/compute_for_accuracy.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/compute_for_accuracy.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/compute_for_accuracy.png) |
| Compute gain: savings и NFE ratio | [PNG](assets/text_duo_t01_figures/k8_16_32/new/compute_gain.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/compute_gain.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/compute_gain.png) |
| Распределение K | [PNG](assets/text_duo_t01_figures/k8_16_32/new/new_allocations.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/new/new_allocations.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/new/new_allocations.png) |

## Combined2048

| График | K8/16/32 | K8/16/32/64 | K16/32/64 |
|---|---|---|---|
| Accuracy vs mean NFE | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/accuracy_vs_mean_nfe.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/accuracy_vs_mean_nfe.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/accuracy_vs_mean_nfe.png) |
| Accuracy gain, п.п. | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/accuracy_gain_pp.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/accuracy_gain_pp.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/accuracy_gain_pp.png) |
| Accuracy gain, % | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/accuracy_gain_percent.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/accuracy_gain_percent.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/accuracy_gain_percent.png) |
| Compute for accuracy | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/compute_for_accuracy.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/compute_for_accuracy.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/compute_for_accuracy.png) |
| Compute gain | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/compute_gain.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/compute_gain.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/compute_gain.png) |
| Отдельный allocation panel | [PNG](assets/text_duo_t01_figures/k8_16_32/combined/combined_allocations.png) | [PNG](assets/text_duo_t01_figures/k8_16_32_64/combined/combined_allocations.png) | [PNG](assets/text_duo_t01_figures/k16_32_64/combined/combined_allocations.png) |

Для каждого PNG рядом сохранён **PDF с тем же именем** для экспорта.

## Как читать

- Router и independent — **реальные новые S128 генерации**, три nominal caps
  B20/24/28. На оси x фактический mean NFE; connecting lines не добавляют точек.
- Oracle — **отдельная таблица est256/eval128**, finite-est approximation,
  а не новые routed-генерации или истинный perfect-information ceiling.
  Его gain относится к table-independent; реальный router gain — к newly
  generated matched independent. Разные наборы rollout явно обозначены.
- **Зелёная штрихпунктирная линия — Router proxy.** Это прежняя плотная
  табличная оценка выбранной головы: решения по четырём feature draws
  оцениваются средней utility вопроса для каждого K, без условной вероятности
  успеха при конкретном начальном suffix. Признаки сами могут зависеть от
  suffix; proxy-упрощение относится к оценке outcomes, не к удалению suffix
  из входа головы. Proxy gain считается относительно table-independent.
  Для K8/16/32 усредняются три отдельно обученных seed heads, тогда как actual
  использует seed7101; для двух ridge-сеток этого различия нет. Proxy показан
  на пяти графиках качества/compute; allocation panel остаётся распределением
  фактических генераций, поскольку proxy сам по себе не новый sampler.
- На accuracy-графике дополнительные fixed-K и dotted independent тоже из
  старой таблицы. Oracle CI здесь не дорисовываются из другого протокола.
- `accuracy_gain_percent = 100 × (accuracy_router / accuracy_independent − 1)`.
  Это относительное улучшение accuracy, не снижение доли ошибок.
- Router CI — paired bootstrap по вопросам, условный на heads/rollout/assignment;
  independent не rematched заново в каждом draw, как указано в основном отчёте.
- Combined actual baseline — cohort-stratified по legacy/new; table baseline
  использует общую legacy-fitted смесь. Это дополнительное отличие источников.
- Обратные кривые — описательные convex mixtures измеренных policies. Target
  range ограничен пересечением достижимых accuracy методов; у actual семей
  **нет подмешанных fixed-K fallbacks из старой таблицы** и нет экстраполяции.
  Для inverse/savings CI не строились. Oracle inverse сравнивает отдельный
  table reference с actual independent, а не одинаковые rollout.
- `compute_gain` слева показывает `100 × (1 − NFE_method/NFE_independent)`,
  справа `NFE_independent/NFE_method`. Это не measured latency speedup.
- Allocation — доли **реальных генераций**, не уникальных вопросов: один вопрос
  может получать разные K из-за начального шума и price-mixture coin.

Источник и результаты: [отчёт actual eval](text_duo_t01_actual_results.md).

Воспроизведение на CPU:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=2 python \
  docs/analysis/build_duo_router_report.py
```

Исходные таблицы, bootstrap и выбранные модели сохраняются в outputs.
Скрипт дополнительно пишет CSV, `results.json` и README каждого набора в
`outputs/text_duo_t01_routed_eval/plots/final_series/<grid>/<cohort>`;
JSON содержит hashes inputs/script. Обратная интерполяция проверяется против
SciPy LP в трёх точках каждого метода. Новые GPU-запуски не требуются.
