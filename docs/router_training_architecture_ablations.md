# Абляции архитектуры и обучения роутера: IDLM и MDLM

**Сводка на 25 ноября 2026 года.** Отчёт объединяет завершённые исследования
на GSM8K: IDLM-MDLM TinyGSM, MDLM с deterministic confidence и MDLM со
stochastic confidence T=1. Числа сверены с сохранёнными `analysis.json`,
`selection.json`, `report.md` и независимыми review-разборами. Нового обучения,
генераций или model selection при подготовке отчёта не выполнялось.

OWT-MDLM в этот отчёт не входит: для него пока исследован oracle, обучаемый
роутер и его архитектурные абляции ещё не проверялись. Toy и DUO здесь также
не рассматриваются.

## 1. Основные результаты

1. **IDLM:** linear + sigmoid + BCE остаётся сильным простым контролем.
   Длинное обучение, direct-gain regression, gain loss и CatBoost не дали
   подтверждённого улучшения над ним. Маленькая MLP с сильным dropout и смесь
   linear/MLP конкурентны, но их превосходство над linear не установлено с
   учётом погрешности и многократных сравнений.
2. **MDLM stochastic confidence T=1:** небольшая MLP действительно улучшила
   результат относительно выбранного линейного utility-router. На new1536
   средний gain составил **2,311 п.п. против 1,669 п.п.**; парная разность
   **+0,642 п.п., 95% CI [+0,251; +1,049]**. Это сравнение выбранных
   pipelines внутри sweep, а не изолированный эффект одного hidden layer.
3. **MDLM greedy confidence:** результаты сильнее зависят от протокола и
   выбора на небольшой legacy-выборке. Ранний linear MSE даёт около
   **1,67 п.п.**, выбранный ridge в расширенной K4-серии — **1,37 п.п.**
   Расширение sweep не установило новый лучший метод относительно раннего
   контроля; оно одновременно меняло preprocessing и настройки обучения.
4. **Абсолютная точность utility не определяет качество routing.** Есть
   повторяющиеся примеры, когда BCE или train MSE снижаются, а allocation
   ухудшается. Диагностика разностей utility, их ранжирования и итогового
   matched-compute gain необходима.
5. **Универсальной лучшей головы не найдено.** Linear хорошо работает для
   IDLM, MLP полезна для stochastic MDLM, ridge конкурентен в MDLM. По этим
   данным нельзя объявить один loss или тип головы лучшим для всех sampler.

## 2. Как читать сравнения

### 2.1. Общая постановка

Backbone заморожен. Роутер получает вопрос, но не gold, готовое решение или
результат конкретного будущего rollout. Основные признаки — 768-мерный вектор:
mean pooling question-позиций последнего hidden representation DLM на входе
«вопрос + masked suffix», затем L2-нормировка.

На inference feature extraction в этих GSM8K-сериях стоит **один отдельный
DLM forward**. Он включён в стоимость роутера:

\[
C_{\mathrm{router}}(x)=1+K(x).
\]

Его переиспользование как первого sampling forward в приведённых сравнениях
не предполагается. Для E5 из раннего IDLM-опыта encoder latency измерялась
отдельно и не переводилась в эквивалентный NFE.

Для utilities \(\hat u_K(x)\) или относительных scores используется одна policy:

\[
\pi(x;\lambda)\in\arg\max_K[\hat u_K(x)-\lambda K].
\]

Цена compute и при необходимости смесь policies калибруются на отдельной
calibration512 по predictions, без calibration gold.

Independent — оптимальная смесь K, не зависящая от вопроса. Её utility
оценивается по selection/est, а качество — по eval. Основная метрика:

\[
G(B)=100\,[A_{\mathrm{router}}(B)
          -A_{\mathrm{independent}}(C_{\mathrm{router}}(B))].
\]

Числа в таблицах — **процентные пункты accuracy**, обычно среднее по nominal
caps **48/64/80** и заранее заданным training seeds **7101/7102/7103**.
Фактический mean NFE на dev может отличаться от calibration cap; independent
сопоставляется именно с фактической стоимостью, включая feature forward.
Разность gains двух голов поэтому не равна прямой разности их raw accuracy
при одном фиксированном NFE.

Три seed-head оцениваются как отдельные deployed policies с усреднением
метрик. Это не ensemble predictions; исключение — явно обозначенное
смешивание linear и MLP.

### 2.2. Данные и неопределённость

- Весь исследованный GSM8K pool происходит из official train. Official test
  не использовался. После расширения роли: train 4096, calibration512,
  dev2048 = legacy512 + new1536; ещё 817 вопросов оставались вне этих ролей.
- Для поздних сравнений основной confirmation cohort — **new1536**.
  Но эти вопросы уже многократно участвовали в разработке, поэтому это
  development evidence, а не окончательный независимый test.
- Гиперпараметры поздних исследований выбирались по legacy-est до чтения
  new outcomes соответствующего запуска. Это снижает прямую подгонку к
  new1536, но не устраняет selection bias всей истории экспериментов.
- В основных финальных сравнениях используются 5000 парных bootstrap draws
  по вопросам, seed9143. Seeds и rollout не считаются новыми вопросами.
  Интервалы условны на обученных heads, выбранных настройках и calibration;
  они не включают всю неопределённость обучения и многократного поиска.
- Ни пересечение CI двух методов, ни отсутствие значимой разности не
  доказывают эквивалентность. Для выводов о превосходстве важны парные
  contrasts, а не сравнение двух отдельных CI.

В IDLM на new1536 есть eval128, но нет независимой oracle-est таблицы.
Долю oracle gap на этой когорте не оцениваем. В stochastic MDLM oracle
использует независимые est64/eval128; в greedy oracle — ретроспективный
perfect-information ceiling по детерминированным бинарным исходам.
Эти oracle definitions различаются.

## 3. Какие головы и losses проверялись

| Голова / цель | Реализация | Что проверяет |
|---|---|---|
| Linear utility | Linear(768,M) + независимые sigmoid | Достаточность линейного отображения признаков в utility |
| MLP utility | LayerNorm → Linear → GELU → Dropout → Linear, затем sigmoid | Пользу небольшой нелинейности и её регуляризации |
| Direct neural gains | Linear/MLP с M−1 signed outputs, без sigmoid | Прямой прогноз относительной пользы K |
| Ridge gains | Регуляризованная линейная регрессия разностей, float64 | Direct gains без SGD и stochastic initialization |
| CatBoost utility | Для IDLM три отдельные soft-label BCE модели | Деревья вместо neural head |
| CatBoost gains | Для IDLM общие деревья с двумя gain outputs | Бустинг непосредственно по разностям |
| Probability blend | Одна общая смесь linear/MLP predictions | Дополняют ли ошибки двух сохранённых голов друг друга |

При M=3 linear utility имеет **2307** параметров, direct linear/ridge —
**1538**. MLP utility h32 имеет **26 243** параметра с учётом LayerNorm.
При M=4 utility/direct linear имеют 3076/2307 параметров соответственно.

Для soft labels \(y_{i,K}=c_{i,K}/S\) utility BCE — нормированный binomial
NLL. При одинаковом S это обычная средняя BCE. Utility MSE вычисляется
после sigmoid. Общий gain-loss реализован как

\[
L_{\mathrm{gain}}=
\frac{1}{N\binom{M}{2}}\sum_i\sum_{a<b}
[(\hat u_b-\hat u_a)-(y_b-y_a)]^2.
\]

Проверялись BCE, MSE, pure gain и \(L_{\mathrm{BCE}}+\alpha L_{\mathrm{gain}}\).
У pure gain общий уровень utility не идентифицируется: плохая калибровка
абсолютных вероятностей сама по себе не означает плохую policy.

Direct head предсказывает соседние signed gains \(d_j\). Относительные
scores восстанавливаются как \([0,d_1,d_1+d_2,\ldots]\). Для трёх K:

\[
L_{\mathrm{adj}}=(e_1^2+e_2^2)/2,\qquad
L_{\mathrm{all}}=(e_1^2+e_2^2+(e_1+e_2)^2)/3.
\]

Для четырёх K all-pairs включает все шесть пар. Согласованность разностей
обеспечена cumsum; отдельный consistency loss не нужен. Неотрицательность
приростов и монотонность по K не навязываются. Ridge добавляет L2 к
коэффициентам, со свободным intercept. Его λ не равен AdamW weight decay.

## 4. IDLM: результаты абляций

Generator — frozen **IDLM-MDLM TinyGSM**, standard ancestral, T=1,
K=32/64/128, context512. Подробный зафиксированный snapshot и SHA весов:
[статус IDLM](idlm_status_2026-11-04.md).

### 4.1. Представление вопроса и первая MLP

Начальный train —2048 вопросов, S64/K. После расширения dev сохранённые
модели переоценены без обучения и повторной calibration. На new1536/eval128:

| Frozen вариант | Mean gain, п.п. |
|---|---:|
| DLM features + linear BCE, fixed epoch 200 | 0.882 |
| DLM features + исходная MLP128 | 0.807 |
| E5-small-v2 features + linear | 0.274 |
| Difficulty-only predictor | 0.552 |
| Числовые признаки | 0.390 |
| TF-IDF | 0.285 |

DLM features дают существенно больше сигнала, чем проверенные текстовые и
простые baselines. Исходная MLP128 linear не улучшила. Это не изолированный
тест всей архитектурной выразительности: encoder, preprocessing и optimizer
могут требовать разных настроек.

Источник: [переоценка 380 frozen моделей](../outputs/text_router_reeval_dev2048/report.md).

### 4.2. Число эпох: улучшение BCE не гарантирует улучшение routing

На train 2048/S64 fixed-epoch linear BCE проверен до 2000 эпох. Ниже **legacy512**,
а не new1536; числа нельзя напрямую смешивать с таблицей выше.

| Epoch | Mean gain, п.п. | Dev BCE |
|---:|---:|---:|
| 50 | 0.740 | 0.4270 |
| 100 | 0.887 | 0.4057 |
| 200 | 0.921 | 0.3934 |
| 400 | 0.916 | 0.3897 |
| 800 | 0.852 | 0.3887 |
| 2000 | 0.729 | 0.3885 |

После 200 абсолютная utility error ещё уменьшается, но ошибки разностей на
train и dev расходятся. Между 200 и 2000 dev gain-MSE растёт примерно на 10%
для 32→64/32→128 и на 30% для 64→128; Spearman последней пары падает
**0.394→0.282**. Train gain-MSE при этом снижается.

Разность gain2000−200: −0.193 п.п., pointwise CI [−0.378; −0.019].
Одновременный интервал по всей сетке эпох включает 0. Поэтому точную лучшую
эпоху не объявляем, но простое продление до 2000 не показало резерва качества.

Источники: [trajectory review](../outputs/text_router_trajectory_review/conclusions.md),
[ранняя extended-head проверка](../outputs/text_router_study_review/long_heads_conclusions.md).

### 4.3. Weight decay

На той же малой train-таблице проверены AdamW decay0/.001/.01/.1/1,
три seeds и девять checkpoints —135 checkpoints.

| Decay | Gain epoch 200 | Gain epoch 400 | Gain epoch 2000 |
|---:|---:|---:|---:|
| 0 | 0.921 | 0.916 | 0.728 |
| .001 | 0.921 | 0.916 | 0.729 |
| .01 | 0.922 | 0.915 | 0.753 |
| .1 | 0.897 | 0.911 | 0.856 |
| 1 | 0.787 | 0.776 | 0.769 |

Сильнее decay ограничивает позднее переобучение. Но recovery позднего
checkpoint не означает улучшения над ранним контролем: .1/2000 против
.001/200 даёт −0.065 п.п., CI [−0.173; +0.040].

Источник: [regularization review](../outputs/text_router_regularization_review/conclusions.md).

### 4.4. Direct gains и контролируемая смена loss

Сначала проверены 18 ridge-моделей: adjacent/all-pairs ×9 λ от 0 до.1.
В crossfit-сравнении на legacy основной joint-routing выбор дал 0.853 п.п.
против 0.914 у BCE-control; Δ=−0.061, CI [−0.192; +0.067].
После переоценки на new1536 all-pairs, выбранный по pair-MSE, дал 0.922 п.п.
против 0.882 у fixed BCE200: Δ=+0.040, CI [−0.031; +0.110]. Улучшение не
установлено. Без L2 direct regression заметно переобучалась.

Затем проведён более чистый loss experiment: одна sigmoid-linear архитектура,
train 2048/S64, одинаковые optimizer, seeds, batching и calibration. Сетка:
BCE, BCE+gain α1/10, gain-only; decay.001/.01/.1; девять checkpoints до 2000.
Всего 324 checkpoints.

| Цель, выбор по legacy routing gain | Decay | Epoch | New gain, п.п. |
|---|---:|---:|---:|
| BCE | .1 | 400 | 0.847 |
| BCE+gain, α1 | .01 | 200 | 0.835 |
| Gain-only | .1 | 200 | 0.828 |
| Прежний fixed BCE-control | .001 | 200 | 0.882 |

Primary contrasts к BCE, выбранному тем же правилом:

- BCE+gain: −0.012 п.п., simultaneous CI [−0.082; +0.057].
- Gain-only: −0.018 п.п., simultaneous CI [−0.088; +0.051].

Gain-oriented objective лучше подгоняет train-разности, но перенос не
улучшает. При этом gain-only сохраняет большую часть routing gain, хотя
абсолютные probabilities сильно некалиброваны. Это подтверждает полезность
относительных scores, но не преимущество конкретного direct/gain loss.

Источники: [direct-gain review](../outputs/text_router_direct_gain_review/conclusions.md),
[loss review](../outputs/text_router_loss_study_review/conclusions.md),
[переоценка на new1536](../outputs/text_router_reeval_dev2048/report.md).

### 4.5. Размер train и точность labels

Контроль — linear BCE, fixed epoch 200. Четыре train-таблицы вложены по
вопросам и rollout; основная оценка —new1536/eval128.

| Train N | S/K | Mean gain, п.п. |
|---:|---:|---:|
| 2048 | 64 | 0.8823 |
| 2048 | 128 | 0.9538 |
| 4096 | 64 | 0.9527 |
| 4096 | 128 | 0.9800 |

Совместное увеличение N/S: **+0.0977 п.п., CI [+0.0183; +0.1750]**.
Равные по дополнительной стоимости варианты N4096/S64 и N2048/S128
неразличимы: Δ=−0.0011, CI [−0.0809; +0.0783]. Преимущество от данных
небольшое, но лучше подтверждено, чем преимущество смены loss.

На N4096/S128 gains эпох 50/100/200/400:
**0.9095 / 0.9897 / 0.9800 / 0.9756 п.п.** Выбор по old-est зафиксировал 400,
но его превосходство над 200 на new не установлено. На большом train уже
нет прежнего широкого ухудшения всех pair-MSE: часть разностей продолжает
улучшаться. Ранний диагноз переобучения нельзя переносить автоматически.

При равных 3200 optimizer updates epoch 100 N4096/S128 против epoch 200
N2048/S64 даёт +0.1074 п.п., CI [+0.0362; +0.1791]. Это дополнительный
контраст, показывающий, что эффект данных не сводится к большему числу updates.

Источники: [N×S review](../outputs/text_train_factorial_review/conclusions.md),
[epochs review](../outputs/text_factorial_epochs_review/conclusions.md).

### 4.6. Архитектура на N4096/S128: CatBoost, MLP, blend, dropout

Общий контроль —linear BCE **fixed epoch 200**, new1536/eval128. Все строки
выбраны по old-est; приведены pointwise парные CI разности с контролем.

| Вариант | Mean gain, п.п. | Δ к linear, п.п. | 95% CI Δ |
|---|---:|---:|---|
| Linear BCE | 0.9800 | — | — |
| CatBoost BCE, depth 4/L2=30/1000 trees | 0.7076 | −0.2724 | [−0.3562; −0.1889] |
| CatBoost gains, depth 4/L2=10/1000 trees | 0.8649 | −0.1151 | [−0.1969; −0.0332] |
| MLP16, p=.1, WD=.1, epoch 50 | 0.9617 | −0.0183 | [−0.0977; +0.0633] |
| MLP32, p=.1, WD=.1, epoch 100 | 0.9261 | −0.0539 | [−0.1435; +0.0352] |
| 75% linear +25% указанной MLP16 | 1.0193 | +0.0393 | [+0.0041; +0.0758] |
| MLP32, p=.5, WD=.1, epoch 100 | 1.0291 | +0.0491 | [−0.0264; +0.1249] |

Что именно перебирали:

- **CatBoost:** depth 2/4/6, L2=10/30, trees 100/300/1000, learning rate.03.
  Обе выбранные ветки хуже linear; ограничение касается этой сетки и dense
  DLM embeddings. Выбор упёрся в 1000 trees, поэтому универсальная
  непригодность бустинга не установлена. Gain-ветка также меняет число
  совместных outputs и структуру деревьев, а не только loss.
- **Маленькая MLP:** hidden16/32, decay.001/.01/.1, checkpoints25/50/100/200/400,
  сначала dropout.1. Train-fit лучше linear, new pair-MSE хуже; доказанного
  прироста routing нет.
- **Blend:** веса MLP0/.1/.25/.5/.75/1; одна доля для всех K, caps и seeds,
  новая calibration. Выбрана.25. Положительный pointwise CI — небольшой
  exploratory сигнал: дополнительный simultaneous CI [−0.0413; +0.1198]
  включает 0. Это не устойчиво доказанное превосходство.
- **Dropout:** p=0/.1/.3/.5, hidden16/32, fixed decay.1, те же эпохи.
  При фиксированных hidden32/epoch 100/decay.1 изменение p=.1→.5 даёт
  **+0.1029 п.п., CI [+0.0386; +0.1712]**. Это secondary contrast;
  он лучше отделяет эффект dropout от смены ширины/эпохи, но не учитывает
  всю историю выбора на dev. Сам selected p=.5 linear пока не превосходит.

Новый dropout-MLP не смешивался с linear: проведённый blend использует
**MLP16/p=.1**, а не более позднюю MLP32/p=.5. Эти результаты не объединяем
в несуществовавший «лучший ensemble».

Источники: [boosting](../outputs/text_router_boosting_review/conclusions.md),
[small MLP](../outputs/text_router_small_mlp_review/conclusions.md),
[blend](../outputs/text_router_blend_review/conclusions.md),
[dropout](../outputs/text_router_dropout_review/conclusions.md).

### 4.7. Какой IDLM-router зафиксирован

Для архитектурных сравнений выше контроль —fixed epoch 200. В общих
[итоговых IDLM-графиках](text_oracle_router_report.md) используется
**linear BCE epoch 400**, выбранный по old-est из 50/100/200/400.
Его new gain0.9756 и контрольные 0.9800 относятся к разным checkpoints.
Считать их одним и тем же вариантом или объявлять 400 доказанно лучшей
эпохой нельзя.

Рабочий вывод: сохранять linear BCE как основной простой reference;
регуляризованную маленькую MLP и blend — как конкурентные варианты с
небольшими, пока не окончательно подтверждёнными прибавками.

## 5. MDLM: объём и условия sweep

MDLM здесь — **TinyGSM checkpoint**, не OWT. Backbone и question features
заморожены. Для greedy train 4096 имеет один точный бинарный outcome на
вопрос/K; повторных stochastic rollout для такого decoder нет. Для
stochastic confidence T=1 train 4096 имеет **S64/K**, dev —est64/eval128.

Сначала проведена небольшая greedy-серия с K3=32/64/128 и
K4=32/64/128/256: linear BCE/MSE/BCE+gain/gain и MLP16/32 с dropout.1/.5,
checkpoints10/25/50/100/200. Затем проведены три широкие серии: stochastic K3,
greedy K3 и greedy K4.

На **каждую широкую серию**:

| Семейство | Проверенная сетка | Вариантов |
|---|---|---:|
| Linear utilities | BCE/MSE/gain/BCE+gain α=.25/1/4; WD=.001/.01/.1/1 | 24 |
| Linear direct gains | Adjacent/all-pairs; те же 4 WD | 8 |
| MLP utilities | h8/16/32/64; p0/.2/.5; WD=.01/.1; BCE/MSE/BCE+gain α1 | 72 |
| MLP direct gains | h16/32; p0/.5; WD=.01/.1; adjacent/all-pairs | 16 |
| Ridge direct gains | Adjacent/all-pairs ×8 λ от 0 до 1 | 16 |

120 neural variants ×3 seeds ×9 checkpoints
(1/2/5/10/20/50/100/200/400) = **3240 neural checkpoints**, плюс 16 ridge.
Выбор сравнивает 1096 вариантов «конфигурация + эпоха» с усреднением seeds;
seed не выбирается по качеству. Optimizer —AdamW, lr.001, batch 256.

В широких сериях L2-normalized features дополнительно **стандартизуются
по train 4096**. Ранняя greedy-серия использовала исходные cached признаки
без этой стандартизации. MLP также содержит собственный LayerNorm.
Поэтому сравнение ранней и широкой серии не является чистой абляцией
ширины головы или числа рассмотренных кандидатов.

Каждая family выбирает настройки по legacy512; общий winner тоже выбирается
по legacy. New1536 не используется для выбора. Фактические settings и числа
ниже прочитаны из `selection.json`/`analysis.json` соответствующей серии.

Протоколы: [greedy router](text_mdlm_router.md),
[широкий greedy sweep](text_mdlm_greedy_router_sweep.md),
[stochastic sweep](text_mdlm_stochastic_router.md).

## 6. MDLM stochastic confidence, T=1

Основная оценка —new1536/eval128, train 4096/S64. Результаты выбранных
представителей пяти семейств:

| Семейство | Выбранный loss | h / dropout | WD / λ | Epoch | New gain, п.п. | 95% CI gain |
|---|---|---|---:|---:|---:|---|
| Linear utility | BCE+gain α=4 | — | 1 | 400 | 1.669 | [+1.067; +2.297] |
| Linear direct | direct_adjacent | — | 1 | 50 | 1.260 | [+0.772; +1.791] |
| MLP utility | BCE | 32 / 0.5 | 0.1 | 20 | 2.311 | [+1.904; +2.732] |
| MLP direct | direct_all_pairs | 16 / 0.5 | 0.1 | 20 | 1.946 | [+1.532; +2.385] |
| Ridge direct | all_pairs | — | 1 | — | 2.399 | [+2.004; +2.824] |

### 6.1. Что изменилось относительно linear

Парные contrasts на new1536:

| Сравнение | Δ gain, п.п. | 95% CI Δ |
|---|---:|---|
| MLP utility −linear utility | +0.642 | [+0.251; +1.049] |
| Ridge direct −linear utility | +0.730 | [+0.323; +1.172] |
| Linear direct −linear utility | −0.410 | [−0.688; −0.102] |
| MLP direct −MLP utility | −0.364 | [−0.640; −0.102] |
| Ridge direct −MLP utility | +0.088 | [−0.194; +0.376] |

В этом протоколе nonlinear utility head полезна. Но из последней строки
не следует, что ridge доказанно лучше MLP: парный CI включает 0. Также
нельзя приписать +0.642 только архитектуре — сравниваются выбранные
представители семейств, отличающиеся loss, decay и epoch.

Общий winner по legacy —**MLP32, BCE, dropout.5, WD=.1, epoch 20**.
Его new gain2.311 п.п., combined gain2.306 п.п. Ridge имеет немного
более высокую new point estimate2.399, но менять winner после просмотра
new на него было бы дополнительным выбором по оценочной когорте.

### 6.2. Что говорит выбор эпох и loss

MLP utility/direct выбраны на 20 эпохах, linear direct —на 50, linear utility
—на 400. Универсальный рецепт «всем головам дать больше эпох» не поддержан:
выбранные длительности существенно различаются. Это результат selection,
а не доказательство истинной оптимальности каждой эпохи.

BCE+gain α4 выбран внутри linear utility family, но общий победитель —
MLP с **обычной BCE**. Поэтому наличие gain-loss у одной выбранной головы
не доказывает его универсальной пользы. Direct regression тоже не всегда
лучше: neural direct heads уступают соответствующим utility controls,
тогда как регуляризованный closed-form ridge конкурентен.

Покрытие oracle gap у выбранной MLP на new —около 23% по точечной оценке
сопоставленного oracle approximation. Это не истинная верхняя граница и
не означает, что остальные 77% обязательно доступны другой архитектуре.

Источники: [analysis](../outputs/text_mdlm_stochastic_router/analysis.json),
[selection](../outputs/text_mdlm_stochastic_router/selection.json),
[парные дополнительные contrasts](../outputs/text_mdlm_stochastic_router/review.json),
[готовый отчёт](../outputs/text_mdlm_stochastic_router/report.md).

## 7. MDLM greedy confidence

Для этого decoder targets бинарные и детерминированные. Здесь отсутствует
rollout-estimation noise, но остаются ограниченный размер выборки,
ошибка обобщения и шум сравнения политик на разных вопросах. Отсутствие
rollout noise не означает узкие bootstrap-интервалы: бинарные outcomes
не усредняются по 128 генерациям, а оценки также зависят от различий между
вопросами и ошибок выбранных policies.

### 7.1. Ранняя серия без дополнительной стандартизации признаков

| Grid роутера | Семейство, выбранное внутри серии | New gain, п.п. | 95% CI gain |
|---|---|---:|---|
| K3 | Linear BCE | 1.614 | [+1.003; +2.207] |
| K3 | Linear MSE, WD=.01, epoch 25 | 1.673 | [+1.061; +2.274] |
| K3 | Выбранная MLP | 1.576 | [+0.996; +2.180] |
| K4 | Linear BCE | 1.672 | [+1.057; +2.267] |
| K4 | Linear MSE, WD=.01, epoch 25 | 1.674 | [+1.065; +2.270] |
| K4 | Выбранная MLP | 1.537 | [+0.978; +2.117] |

Global legacy-selected choice в обеих сетках —linear MSE/epoch 25.
MLP−selected linear: −0.097 п.п., CI [−0.577; +0.395] дляK3;
−0.138, CI [−0.617; +0.368] дляK4. MSE−BCE также не имеет убедительного
преимущества. Включение K256 в этой серии почти не меняет точечный gain.

Источник: [начальная серия](../outputs/text_mdlm_router/report.md),
[выбор checkpoints](../outputs/text_mdlm_router/selection.json),
[парные contrasts](../outputs/text_mdlm_router/review_contrasts.json).

### 7.2. Расширенный sweep, K3

Independent для обеих greedy-сеток общий, с действиями 32/64/128/256;
это более сильный comparator, чем принудительно ограниченный K3 baseline.

| Семейство | Выбранный loss | h / dropout | WD / λ | Epoch | New gain, п.п. | 95% CI gain |
|---|---|---|---:|---:|---:|---|
| Linear utility | MSE | — | 1 | 400 | 0.406 | [-0.740; +1.528] |
| Linear direct | direct_adjacent | — | 1 | 20 | 0.151 | [-0.822; +1.112] |
| MLP utility | BCE | 64 / 0.2 | 0.01 | 5 | 0.480 | [-0.439; +1.374] |
| MLP direct | direct_all_pairs | 16 / 0.5 | 0.1 | 10 | 0.517 | [-0.278; +1.326] |
| Ridge direct | all_pairs | — | 0.1 | — | 0.914 | [+0.015; +1.815] |

Legacy-selected global winner —**MLP64/BCE/p=.2/WD=.01/epoch 5**.
Хотя ridge даёт более высокую new point estimate0.914, это не критерий
выбора overall winner. Все парные contrasts семейства к linear utility
в этой K3-серии имеют CI, включающий 0.

### 7.3. Расширенный sweep, K4

| Семейство | Выбранный loss | h / dropout | WD / λ | Epoch | New gain, п.п. | 95% CI gain |
|---|---|---|---:|---:|---:|---|
| Linear utility | gain | — | 1 | 20 | 0.416 | [-0.617; +1.404] |
| Linear direct | direct_adjacent | — | 1 | 20 | 0.172 | [-0.787; +1.122] |
| MLP utility | BCE+gain α=1 | 64 / 0.5 | 0.1 | 5 | 0.991 | [+0.106; +1.867] |
| MLP direct | direct_all_pairs | 16 / 0.5 | 0.1 | 10 | 0.681 | [-0.095; +1.489] |
| Ridge direct | adjacent | — | 1 | — | 1.369 | [+0.674; +2.093] |

Global winner по legacy —**ridge adjacent, λ=1**. Его new gain1.369 п.п.;
combined1.279, CI [+0.700; +1.887]. Разность с выбранным linear utility
внутри этой серии: +0.953 п.п., парный CI [+0.231; +1.722]. Это не
сравнение с ранним linear MSE/epoch 25, у которого другая preprocessing
и другая траектория обучения.

У MLP utility new gain0.991; её отличие от linear utility не разрешено
статистически: +0.575, CI [−0.149; +1.286]. По представленным contrasts
строгое превосходство ridge над всеми другими семействами не установлено.

### 7.4. Почему более широкий sweep не объявляем улучшением

В ранней серии selected linear MSE даёт 1.674 п.п., в расширенной selected
ridge K4 —1.369. Это **точечные результаты разных процедур**, а не
доказательство ухудшения от стандартизации или от самого перебора.
Одновременно различаются preprocessing, batch size, loss/regularization grid,
правило разрешения ничьих и доступные checkpoints. Широкий поиск также
может сильнее подогнать выбор под legacy512.

Корректный вывод: для greedy архитектурный вопрос исследован широко,
но единой лучшей головы не установлено; ранний linear MSE остаётся важным
сильным reference. Нельзя молча заменить его слабым selected linear из
нового sweep и приписать всю разницу «пользе ridge/MLP».

Источники: [K3 analysis](../outputs/text_mdlm_greedy_router_sweep/k128/analysis.json),
[K4 analysis](../outputs/text_mdlm_greedy_router_sweep/k256/analysis.json),
[K3 selection](../outputs/text_mdlm_greedy_router_sweep/k128/selection.json),
[K4 selection](../outputs/text_mdlm_greedy_router_sweep/k256/selection.json).

## 8. Что можно считать абляцией, а что — сравнением pipelines

| Проверка | Насколько изолирован фактор | Допустимый вывод |
|---|---|---|
| IDLM, фиксированная голова по эпохам | Одна trajectory и данные | Позднее улучшение BCE может не улучшать routing |
| IDLM BCE/BCE+gain/gain-only | Одна sigmoid-linear architecture, согласованная сетка | В этой сетке смена loss не дала преимущества |
| IDLM direct ridge против sigmoid-linear | Меняются loss, class и optimizer | Direct regression работоспособна, но её superiority не показана |
| IDLM p=.1→.5 при h32/epoch 100/WD=.1 | Остальные настройки фиксированы | Dropout улучшает эту MLP; contrast вторичный |
| IDLM N×S | Вложенные метки и одинаковый контроль | Больше данных даёт небольшой положительный эффект |
| MDLM MLP/ridge против linear в одном sweep | Сравниваются tuned family representatives | Практический выбор family меняет качество; это не эффект одного слоя/loss |
| Ранний greedy против широкого greedy | Несколько факторов меняются вместе | Более широкий поиск не установил лучшую итоговую процедуру |
| IDLM против MDLM/greedy против stochastic | Меняются generator, targets, шум и иногда grid/preprocessing | Нельзя ранжировать архитектуры по одной межсерийной разности gains |

## 9. Практические выводы и оставшиеся проверки

| Setting | Сильный зафиксированный reference | Статус альтернатив |
|---|---|---|
| IDLM ancestral | Linear utility +BCE, контрольepoch200; в итоговых графиках selected epoch 400 | MLP32/p=.5 и probability blend конкурентны, superiority не установлена |
| MDLM stochastic confidence T=1 | Legacy-selected MLP32/BCE/p=.5/WD=.1/epoch 20 | Ridge all-pairs λ1 статистически не отличён от MLP и стоит сохранить контрольным |
| MDLM greedy | Ранний linear MSE/WD=.01/epoch 25; отдельно selected ridge adjacent λ1 из K4 sweep | Нет оснований объявлять победителя ранней и широкой процедур без согласованного сравнения |

Самые содержательные общие наблюдения:

- Проверять нужно итоговые решения о K, особенно возле границ, а не только
  среднюю BCE/utility MSE. Pair-MSE и ranking — полезная диагностика, но
  тоже не заменяют matched-compute gain.
- Увеличение выразительности часто улучшает train-fit без улучшения
  обобщения. Маленькая сеть с dropout может быть полезнее большей MLP;
  этот вывод поддержан конкретными сравнениями, а не универсальным правилом.
- Predicted probabilities не обязаны быть хорошо откалиброваны для
  полезной policy, поскольку общий offset utilities не меняет argmax.
  Но отказ от абсолютных utilities не устраняет шум gain targets.
- Регуляризацию, число эпох и scaling features нужно подбирать совместно;
  численные WD/λ нельзя механически переносить между этими реализациями.
- Результат «gain значимо выше 0» не означает «этот family значимо лучше
  другого». Последнее требует парного contrast и учёта процедуры выбора.

Что **ещё не проверено** как завершённый результат:

1. IDLM blend linear с новой MLP32/p=.5: проведённый blend использовал MLP16/p=.1.
2. Строго согласованная абляция scaling features для greedy MDLM при одной
   архитектуре, optimizer и selection grid.
3. Новые узкие comparisons на нетронутой assessment/test-выборке после
   фиксации heads. Имеющиеся CI не компенсируют многократное использование dev.
4. Полная end-to-end latency экономия всех этих вариантов. NFE savings и
   compute-for-accuracy envelopes сами по себе её не доказывают.

Эти пункты — пробелы в evidence, а не утверждённые новые запуски.

## 10. Навигация по исходным результатам

- IDLM snapshot: [idlm_status_2026-11-04.md](idlm_status_2026-11-04.md).
- Общий IDLM protocol: [text_router_experiments.md](text_router_experiments.md).
- Trajectory, regularization, direct/loss studies: соответствующие
  `outputs/text_router_*_review/conclusions.md` и `supplementary.json`,
  ссылки приведены в разделе 4.
- N×S/эпохи: `outputs/text_train_factorial{,_review}`,
  `outputs/text_factorial_epochs{,_review}`.
- Нелинейные головы IDLM: `outputs/text_router_boosting{,_review}`,
  `text_router_small_mlp{,_review}`, `text_router_blend{,_review}`,
  `text_router_dropout{,_review}`.
- MDLM начальная серия: `outputs/text_mdlm_router`.
- MDLM stochastic sweep: `outputs/text_mdlm_stochastic_router`.
- MDLM greedy sweep: `outputs/text_mdlm_greedy_router_sweep/k128` и `k256`.

Таблицы MDLM в разделах 6/7.2/7.3 непосредственно извлечены из сохранённых
JSON; CI и choices не переоценивались по новым данным. Для IDLM использованы
ранее проверенные review-артефакты и их подтверждение на new1536. Подробные
числовые артефакты находятся в локальном `outputs/` и не все входят в Git;
ссылки на них рассчитаны на рабочий checkout с сохранёнными результатами.
