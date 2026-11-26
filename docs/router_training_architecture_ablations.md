# Абляции архитектуры и обучения роутера: IDLM и MDLM

**Сводка на 26 ноября 2026 года.** Отчёт объединяет завершённые исследования
на GSM8K: IDLM-MDLM TinyGSM, MDLM с deterministic confidence и MDLM со
stochastic confidence T=1. Числа сверены с сохранёнными `analysis.json`,
`selection.json`, `report.md` и независимыми review-разборами. Нового обучения,
генераций или model selection при подготовке отчёта не выполнялось.

OWT-MDLM в этот отчёт не входит: для него пока исследован oracle, обучаемый
роутер и его архитектурные абляции ещё не проверялись. Toy и DUO здесь также
не рассматриваются.

## 1. Основные результаты

1. **IDLM:** linear + sigmoid + BCE остаётся сильным простым контролем.
   Длинное обучение, utility gain regression, gain loss и CatBoost не дали
   подтверждённого улучшения над ним. Маленькая MLP с сильным dropout и смесь
   linear/MLP конкурентны, но их превосходство над linear не установлено с
   учётом погрешности и многократных сравнений.
2. **MDLM stochastic confidence T=1:** небольшая MLP действительно улучшила
   результат относительно выбранного линейного utility-router. На new eval N1536
   средний gain составил **2,311 п.п. против 1,669 п.п.**; парная разность
   **+0,642 п.п., 95% CI [+0,251; +1,049]**. Это сравнение выбранных
   pipelines внутри sweep, а не изолированный эффект одного hidden layer.
3. **MDLM greedy confidence, K3:** наиболее высокая точечная оценка среди
   приведённых конфигураций — **1,673 п.п.** у Linear / utility с MSE на
   L2-признаках. MLP и ridge рассматриваются в той же сводной таблице с
   явным указанием preprocessing. Превосходство одной архитектуры в целом
   не установлено. Дополнительные результаты K4 вынесены в приложение A.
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
не предполагается. Для E5 encoder latency измерялась отдельно и не
переводилась в эквивалентный NFE.

Для utilities \(\hat u_K(x)\) или относительных scores используется одна policy:

\[
\pi(x;\lambda)\in\arg\max_K[\hat u_K(x)-\lambda K].
\]

Цена compute и при необходимости смесь policies калибруются на отдельной
calibration N512 по predictions, без calibration gold.

Independent — оптимальная смесь K, не зависящая от вопроса. Её utility
оценивается по policy estimation-пулу, а качество — по evaluation-пулу.
Основная метрика:

\[
G(B)=100\,[A_{\mathrm{router}}(B)
          -A_{\mathrm{independent}}(C_{\mathrm{router}}(B))].
\]

Числа в таблицах — **процентные пункты accuracy**, обычно среднее по nominal
caps **48/64/80** и заранее заданным training seeds **7101/7102/7103**.
Фактический mean NFE на оценочной когорте может отличаться от calibration cap; independent
сопоставляется именно с фактической стоимостью, включая feature forward.
Разность gains двух голов поэтому не равна прямой разности их raw accuracy
при одном фиксированном NFE.

Три seed-head оцениваются как отдельные deployed policies с усреднением
метрик. Это не ensemble predictions; исключение — явно обозначенное
смешивание linear и MLP.

### 2.2. Роли данных и обозначения размеров

Во всём отчёте используются следующие роли вопросов:

| Роль | Назначение | Число вопросов |
|---|---|---:|
| **train** | Обучение головы роутера | N2048 или N4096 |
| **legacy eval** | Выбор гиперпараметров/эпох и дополнительная оценка | N512 |
| **new eval** | Основная оценка зафиксированных конфигураций | N1536 |
| **full eval** | Объединение legacy eval и new eval | N2048 |
| **calibration** | Настройка цены compute по predictions, без gold | N512 |

Размер записывается как `N<число вопросов>/S<число rollout на вопрос и K>`:
например, **train N4096/S128**, **new eval N1536/S128**. Если число известно
из контекста, допустимы сокращения **new eval**, **new eval N1536** или
**new eval S128**. S не обозначает voting/pass@S: оценивается utility одной
генерации. Для greedy S1 означает один детерминированный outcome, а не
шумную stochastic-оценку.

**Роль вопросов и роль rollout-пула —разные понятия.** На одних и тех же
вопросах могут существовать два независимых пула:

- **policy estimation** (`est`) —оценка utilities для построения oracle и
  independent policies; на legacy eval также выбор head settings;
- **evaluation** (`eval`) —измерение accuracy и gain зафиксированных policies.

Поэтому запись S дополняется названием пула, когда возможна неоднозначность:
например, **legacy eval N512/S64, policy estimation**. Без такого уточнения
в таблицах качества S относится к evaluation-пулу. Для **calibration N512**
S не указывается: outcomes не используются, sampling rollout не нужны.

В IDLM legacy eval имеет S256 для policy estimation и S128 для evaluation.
На new eval N1536/S128 в IDLM доступен только evaluation-пул, без независимого
policy estimation; долю oracle gap на этой когорте не оцениваем.

В stochastic MDLM oracle использует **независимые rollout с S=64 для
policy estimation и S=128 для evaluation** на вопросах full eval N2048.
Для выбора head settings используется только policy estimation-пул
legacy eval N512. В greedy oracle —ретроспективный perfect-information
ceiling по детерминированным бинарным исходам. Эти определения oracle различаются.

### 2.3. Правила сравнения и неопределённость

- Все исследованные вопросы происходят из GSM8K official train. Official
  test не использовался. При train N4096 распределение вопросов:
  calibration N512, full eval N2048 и ещё 817 вопросов вне этих ролей.
- New eval —основная assessment-когорта, но она многократно использовалась
  в разработке. Это development evidence, а не окончательный независимый test.
- Выбор settings использует policy estimation на legacy eval, без outcomes
  new eval. Это снижает прямую подгонку к new eval, но не устраняет selection
  bias от многократного использования evaluation-данных.
- В основных сравнениях используются 5000 парных bootstrap draws по
  вопросам, seed9143. Seeds и rollout не считаются новыми вопросами.
  Интервалы условны на обученных heads, выбранных настройках и calibration;
  они не включают всю неопределённость обучения и многократного поиска.
- Ни пересечение CI двух методов, ни отсутствие значимой разности не
  доказывают эквивалентность. Для вывода о превосходстве нужен парный contrast.

## 3. Головы, targets и функции потерь

### 3.1. Выходы роутера и обучающие targets

Пусть \(M=|\mathcal K|\), \(N\) — число train-вопросов. Для вопроса \(i\)
и бюджета \(K_k\) наблюдаем \(c_{ik}\) успешных ответов из \(S_{ik}\) rollout:

\[
y_{ik}=\frac{c_{ik}}{S_{ik}},\qquad
\delta_{ij}=y_{i,j+1}-y_{ij},\quad j=1,\ldots,M-1.
\]

В stochastic экспериментах \(y\) — доля успехов, в greedy — один
детерминированный исход \(y\in\{0,1\}\). Ниже различаем **тип выхода головы**
и **величину, по которой считается loss**: utility-head может выдавать
вероятности, но обучаться только по их разностям.

| Голова | Тип выхода | Реализация | Что проверяет |
|---|---|---|---|
| Linear / utility | \(p\in(0,1)^M\) | Linear(768,M) + sigmoid | Достаточность линейного отображения в utility |
| MLP / utility | \(p\in(0,1)^M\) | LayerNorm → Linear → GELU → Dropout → Linear → sigmoid | Пользу нелинейности и регуляризации |
| Linear / utility gains | \(d\in\mathbb R^{M-1}\) | Linear(768,M−1), без sigmoid | Линейный прогноз соседних utility gains |
| MLP / utility gains | \(d\in\mathbb R^{M-1}\) | LayerNorm → Linear → GELU → Dropout → Linear, без sigmoid | Нелинейный прогноз соседних utility gains |
| Ridge / utility gains | \(d\in\mathbb R^{M-1}\) | Линейная регрессия с L2, float64 | Utility gain prediction без градиентного обучения и случайной инициализации |
| CatBoost / utility | \(p\in(0,1)^M\) | Отдельная CrossEntropy-модель для каждого K | Бустинг по вероятностям успеха |
| CatBoost / utility gains | \(d\in\mathbb R^{M-1}\) | Общие деревья с несколькими outputs | Бустинг по соседним приростам |
| Probability blend / utility | \(p\in(0,1)^M\) | Смесь готовых linear/MLP predictions | Дополняют ли ошибки голов друг друга |

Для K3 **Linear / utility** имеет 2307 параметров, **Linear / utility gains**
и **Ridge / utility gains** —по 1538, **MLP / utility** с h32 —26 243
с учётом LayerNorm.

Для utility gain heads относительные scores восстанавливаются как

\[
r_{i1}=0,\qquad r_{ik}=\sum_{j=1}^{k-1}d_{ij}.
\]

Policy использует \(r\) вместо абсолютных utilities. Суммарные приросты
согласованы по построению; отдельный consistency loss не нужен.
Неотрицательность приростов и монотонность utility по K не навязываются.

### 3.2. Losses на абсолютных utilities

**BCE / нормированный binomial NLL.** Выход —\(p_{ik}=\sigma(\ell_{ik})\),
target —\(y_{ik}\):

\[
L_{\mathrm{BCE}}=
-\frac{\sum_{i=1}^{N}\sum_{k=1}^{M}S_{ik}
\left[y_{ik}\log p_{ik}+(1-y_{ik})\log(1-p_{ik})\right]}
{\sum_{i=1}^{N}\sum_{k=1}^{M}S_{ik}}.
\]

При одинаковом числе rollout это средняя BCE по вопросам и K. В neural
heads она вычисляется через `binary_cross_entropy_with_logits`. В CatBoost
используется `CrossEntropy` с soft labels для каждой отдельной K-модели.

**Utility MSE.** Выход также проходит sigmoid; ошибка считается по
абсолютным вероятностям:

\[
L_{\mathrm{utility\text{-}MSE}}=
\frac{1}{NM}\sum_{i=1}^{N}\sum_{k=1}^{M}(p_{ik}-y_{ik})^2.
\]

Это другой objective, чем MSE utility gains: совпадает тип квадратичной
ошибки, но различаются targets и параметризация выхода.

### 3.3. Losses на разностях, вычисленных из utility-head

**Gain-only для utility-head.** Голова выдаёт \(M\) вероятностей
\(p\), а supervision применяется ко всем попарным разностям:

\[
L_{\mathrm{gain}}=
\frac{1}{N\binom{M}{2}}\sum_{i=1}^{N}\sum_{a<b}
\left[(p_{ib}-p_{ia})-(y_{ib}-y_{ia})\right]^2.
\]

Абсолютный уровень \(p\) этой целью не идентифицируется. Поэтому плохая
калибровка абсолютных probabilities у gain-only сама по себе не означает
плохую policy. Это **не utility gain head**: \(M\) sigmoid outputs и их разности
задают другой класс функций, чем \(M-1\) непосредственно предсказанных gains.

**BCE + gain.** Одновременно задаёт абсолютные utility targets и их разности:

\[
L_{\mathrm{BCE+gain}}=L_{\mathrm{BCE}}+\alpha L_{\mathrm{gain}},\qquad\alpha>0.
\]

Проверенные \(\alpha\): IDLM —1/10; MDLM Linear / utility —.25/1/4 в полной
сетке; MDLM MLP / utility —1. Все значения относятся к нормировкам выше.

### 3.4. Losses для utility gain prediction

Utility gains могут быть отрицательными, нулевыми и положительными;
ограничение знака не вводится. Выход \(d_{ij}\) не проходит sigmoid. Обозначим
\(e_{ij}=d_{ij}-\delta_{ij}\).

**Adjacent MSE** обучает только соседние приросты:

\[
L_{\mathrm{gain\text{-}adj}}=
\frac{1}{N(M-1)}\sum_{i=1}^{N}\sum_{j=1}^{M-1}e_{ij}^{2}.
\]

**All-pairs MSE** использует также приросты, восстановленные суммированием
соседних outputs:

\[
L_{\mathrm{gain\text{-}all}}=
\frac{1}{N\binom{M}{2}}\sum_{i=1}^{N}\sum_{a<b}
\left[\sum_{j=a}^{b-1}d_{ij}-(y_{ib}-y_{ia})\right]^2.
\]

Для K3 это соответственно
\(\frac1N\sum_i(e_{i1}^2+e_{i2}^2)/2\) и
\(\frac1N\sum_i[e_{i1}^2+e_{i2}^2+(e_{i1}+e_{i2})^2]/3\).
Добавление третьей пары меняет взвешивание ошибок, но не добавляет новых labels.

**CatBoost MultiRMSE** в проверенной gain-ветке имеет targets соседних gains:

\[
L_{\mathrm{MultiRMSE}}=
\sqrt{\frac1N\sum_{i=1}^{N}\sum_{j=1}^{M-1}e_{ij}^{2}}
=\sqrt{(M-1)L_{\mathrm{gain\text{-}adj}}}.
\]

Формула приведена для одинаковых весов объектов, как в этих запусках;
нормировка соответствует [документации CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-multiregression).
В этой ветке all-pairs objective не проверялся. Для ridge использовался
adjacent или all-pairs MSE плюс L2 коэффициентов, со свободным intercept;
его λ не равен AdamW weight decay.

### 3.5. Какие сочетания действительно проверены

Обозначения: **I** —IDLM; **G** —MDLM greedy; **S** —MDLM stochastic T=1.
Наличие формулы не означает, что проверены все её сочетания с головами.

| Голова / выход | Targets в loss | Проверенные losses | Где проверено |
|---|---|---|---|
| Linear / utility | Абсолютные \(y\) | BCE | I, G, S |
| Linear / utility | Абсолютные \(y\) | Utility MSE | G, S |
| Linear / utility | Все разности \(y_b-y_a\) | Gain-only | I, G, S |
| Linear / utility | \(y\) и все разности | BCE+gain | I, G, S |
| MLP / utility | Абсолютные \(y\) | BCE | I, G, S |
| MLP / utility | Абсолютные \(y\) | Utility MSE | G, S |
| MLP / utility | Все разности \(y_b-y_a\) | Gain-only | G |
| MLP / utility | \(y\) и все разности | BCE+gain | I, G, S |
| Linear (AdamW) / utility gains | Соседние \(\delta\) либо все пары через cumsum | Adjacent / all-pairs MSE | G, S |
| MLP / utility gains | То же | Adjacent / all-pairs MSE | G, S |
| Ridge / utility gains | То же | Adjacent / all-pairs MSE + L2 | I, G, S |
| CatBoost / utility | Абсолютные \(y\) | CrossEntropy | I |
| CatBoost / utility gains | Соседние \(\delta\) | MultiRMSE | I |
| Probability blend / utility | Нет нового supervised fit | Loss не оптимизируется | I |

BCE — вероятностный objective: к utility gains, которые могут быть
отрицательными, он здесь не применяется. Utility MSE не проверялся на
выходах utility gains как loss абсолютных вероятностей. Pure gain-loss из 3.3
и all-pairs MSE для utility gains из 3.4 похожи по supervised разностям, но используют
разные типы выхода и не являются одной и той же моделью.

Blend —отдельная процедура после обучения:
\(p_{\mathrm{blend}}=(1-\beta)p_{\mathrm{linear}}+\beta p_{\mathrm{MLP}}\).
Доля \(\beta\) выбирается по legacy eval routing gain с повторной calibration;
новая голова и новый loss при этом не обучаются.

## 4. IDLM: результаты абляций

Generator — frozen **IDLM-MDLM TinyGSM**, standard ancestral, T=1,
K=32/64/128, context512. Подробный зафиксированный snapshot и SHA весов:
[статус IDLM](idlm_status_2026-11-04.md).

### 4.1. Представление вопроса и архитектура головы

train N2048/S64, calibration N512; оценка —new eval N1536/S128.
Сравниваются зафиксированные головы и их calibration policies:

| Frozen вариант | Mean gain, п.п. |
|---|---:|
| DLM features + Linear / utility, BCE, fixed epoch 200 | 0.882 |
| DLM features + MLP128 | 0.807 |
| E5-small-v2 features + linear | 0.274 |
| Difficulty-only predictor | 0.552 |
| Числовые признаки | 0.390 |
| TF-IDF | 0.285 |

DLM features дают существенно больше сигнала, чем проверенные текстовые и
простые baselines. MLP128 linear не улучшила. Это не изолированный
тест всей архитектурной выразительности: encoder, preprocessing и optimizer
могут требовать разных настроек.

Источник: [оценка frozen моделей](../outputs/text_router_reeval_dev2048/report.md).

### 4.2. Число эпох: улучшение BCE не гарантирует улучшение routing

Модель —**Linear / utility**, то есть Linear(768,3) + sigmoid, loss —**BCE**.
train N2048/S64; оценка —**legacy eval N512/S128**. AdamW/lr.001,
weight decay=.001, batch=128; seeds7101/7102/7103.

Для каждого seed обучается одна траектория до 2000 эпох. Строка с epoch E
использует веса **непосредственно после E эпох**. Это checkpoints одной
архитектуры при разной длительности обучения, без early stopping и без
замены на best-so-far checkpoint по validation loss.

| Epoch | Mean gain, п.п. | BCE на legacy eval |
|---:|---:|---:|
| 50 | 0.740 | 0.4270 |
| 100 | 0.887 | 0.4057 |
| 200 | 0.921 | 0.3934 |
| 400 | 0.916 | 0.3897 |
| 800 | 0.852 | 0.3887 |
| 2000 | 0.729 | 0.3885 |

На эпохах 200–2000 абсолютная utility error ещё уменьшается, но ошибки
разностей на train и legacy eval расходятся. На legacy eval gain-MSE
растёт примерно на 10%
для 32→64/32→128 и на 30% для 64→128; Spearman последней пары падает
**0.394→0.282**. Train gain-MSE при этом снижается.

Разность gain 2000−200: −0.193 п.п., pointwise CI [−0.378; −0.019].
Одновременный интервал по всей сетке эпох включает 0. Поэтому точную лучшую
эпоху не объявляем, но простое продление до 2000 не показало резерва качества.

Источники: [trajectory review](../outputs/text_router_trajectory_review/conclusions.md),
[extended-head diagnostics](../outputs/text_router_study_review/long_heads_conclusions.md).

### 4.3. Weight decay

Модель —**Linear / utility**, Linear(768,3) + sigmoid на frozen IDLM features;
loss —**BCE**, как в разделе 4.2. train N2048/S64, оценка —legacy eval N512/S128.
Проверены AdamW weight decay=0/.001/.01/.1/1, три seeds и девять checkpoints
до 2000 эпох —135 checkpoints. Learning rate=.001, batch=128; меняется
weight decay, архитектура и loss фиксированы.

| Decay | Gain epoch 200 | Gain epoch 400 | Gain epoch 2000 |
|---:|---:|---:|---:|
| 0 | 0.921 | 0.916 | 0.728 |
| .001 | 0.921 | 0.916 | 0.729 |
| .01 | 0.922 | 0.915 | 0.753 |
| .1 | 0.897 | 0.911 | 0.856 |
| 1 | 0.787 | 0.776 | 0.769 |

Сильнее decay ограничивает позднее переобучение. Но recovery позднего
checkpoint не означает улучшения над fixed epoch 200-контролем: .1/2000 против
.001/200 даёт −0.065 п.п., CI [−0.173; +0.040].

Источник: [regularization review](../outputs/text_router_regularization_review/conclusions.md).

### 4.4. Utility gain prediction и выбор loss

#### 4.4.1. Ridge для utility gain prediction

**Постановка.** Линейная голова предсказывает соседние utility gains без
sigmoid. train N2048/S64. Сетка —18 ridge-моделей: adjacent/all-pairs MSE
и 9 значений λ от 0 до.1. Контроль —utility-head с BCE, fixed epoch 200.
Различаются target-параметризация, objective и optimizer, поэтому это
сравнение методов, а не изолированная абляция loss.

**Выбор и оценка.** На legacy eval N512 применяется 4-fold question crossfit:
семейство/λ выбираются по policy estimation остальных вопросов, а gain
измеряется по evaluation-пулу held-out вопросов. Отдельная оценка на
new eval N1536/S128 использует settings, выбранные на legacy eval.

| Assessment и правило выбора | Ridge gain, п.п. | BCE-control gain, п.п. | Δ к контролю, п.п. | 95% CI Δ |
|---|---:|---:|---:|---|
| Legacy eval N512/S128, crossfit, joint routing selection | 0.853 | 0.914 | −0.061 | [−0.192; +0.067] |
| New eval N1536/S128, all-pairs по pair-MSE | 0.922 | 0.882 | +0.040 | [−0.031; +0.110] |

Строки используют разные правила выбора и assessment-вопросы; это не один
checkpoint, оценённый дважды. Преимущество ridge не установлено. Без L2
utility gain prediction заметно переобучается: исключение абсолютного
уровня utilities само по себе не устраняет шум targets.

#### 4.4.2. Losses при фиксированной модели Linear / utility

**Постановка.** Одна utility-head, train N2048/S64, одинаковые optimizer,
seeds, batching и calibration N512. Цели: BCE, BCE+gain α1/10, gain-only;
decay.001/.01/.1; девять checkpoints до 2000, всего 324 checkpoints.
Settings выбираются по routing gain на policy estimation-пуле legacy eval.
Оценка —new eval N1536/S128.

| Цель | Decay | Epoch | Gain на new eval, п.п. |
|---|---:|---:|---:|
| BCE | .1 | 400 | 0.847 |
| BCE+gain, α1 | .01 | 200 | 0.835 |
| Gain-only | .1 | 200 | 0.828 |
| Fixed BCE-control | .001 | 200 | 0.882 |

Основные contrasts к BCE, выбранному тем же правилом:

- BCE+gain: −0.012 п.п., simultaneous CI [−0.082; +0.057].
- Gain-only: −0.018 п.п., simultaneous CI [−0.088; +0.051].

Gain-oriented objective лучше подгоняет train-разности, но перенос не
улучшает. Gain-only сохраняет большую часть routing gain, хотя абсолютные
probabilities сильно некалиброваны. Относительные scores достаточны для
полезной policy, но превосходство gain-oriented objective не показано.

Источники: [utility gain prediction review](../outputs/text_router_direct_gain_review/conclusions.md),
[loss review](../outputs/text_router_loss_study_review/conclusions.md),
[оценка на new eval](../outputs/text_router_reeval_dev2048/report.md).

### 4.5. Размер train и точность labels

Контроль — Linear / utility, BCE, fixed epoch 200. Четыре train-таблицы вложены по
вопросам и rollout; основная оценка —new eval N1536/S128.

| train N | S/K | Mean gain, п.п. |
|---:|---:|---:|
| 2048 | 64 | 0.8823 |
| 2048 | 128 | 0.9538 |
| 4096 | 64 | 0.9527 |
| 4096 | 128 | 0.9800 |

Совместное увеличение N/S: **+0.0977 п.п., CI [+0.0183; +0.1750]**.
Равные по дополнительной стоимости train N4096/S64 и train N2048/S128
неразличимы: Δ=−0.0011, CI [−0.0809; +0.0783]. Преимущество от данных
небольшое, но лучше подтверждено, чем преимущество смены loss.

На train N4096/S128 gains эпох 50/100/200/400:
**0.9095 / 0.9897 / 0.9800 / 0.9756 п.п.** По policy estimation на legacy eval
выбрана эпоха 400; её превосходство над 200 на new eval не установлено. На большом train уже
нет прежнего широкого ухудшения всех pair-MSE: часть разностей продолжает
улучшаться. Ранний диагноз переобучения нельзя переносить автоматически.

При равных 3200 optimizer updates epoch 100 train N4096/S128 против epoch 200
train N2048/S64 даёт +0.1074 п.п., CI [+0.0362; +0.1791]. Это дополнительный
контраст, показывающий, что эффект данных не сводится к большему числу updates.

Источники: [N×S review](../outputs/text_train_factorial_review/conclusions.md),
[epochs review](../outputs/text_factorial_epochs_review/conclusions.md).

### 4.6. Архитектура на train N4096/S128: CatBoost, MLP, blend, dropout

Общий контроль —Linear / utility, BCE **fixed epoch 200**, new eval N1536/S128. Все строки
выбраны по policy estimation на legacy eval; приведены pointwise парные CI разности с контролем.

| Вариант | Mean gain, п.п. | Δ к linear, п.п. | 95% CI Δ |
|---|---:|---:|---|
| Linear / utility, BCE | 0.9800 | — | — |
| CatBoost BCE, depth 4/L2=30/1000 trees | 0.7076 | −0.2724 | [−0.3562; −0.1889] |
| CatBoost / utility gains, depth 4/L2=10/1000 trees | 0.8649 | −0.1151 | [−0.1969; −0.0332] |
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
  dropout.1. Train-fit лучше linear, new eval pair-MSE хуже; доказанного
  прироста routing нет.
- **Blend:** веса MLP0/.1/.25/.5/.75/1; одна доля для всех K, caps и seeds,
  отдельная calibration каждой смеси. Выбрана.25. Положительный pointwise CI — небольшой
  exploratory сигнал: дополнительный simultaneous CI [−0.0413; +0.1198]
  включает 0. Это не устойчиво доказанное превосходство.
- **Dropout:** p=0/.1/.3/.5, hidden16/32, fixed decay.1, те же эпохи.
  При фиксированных hidden32/epoch 100/decay.1 изменение p=.1→.5 даёт
  **+0.1029 п.п., CI [+0.0386; +0.1712]**. Это secondary contrast;
  он лучше отделяет эффект dropout от смены ширины/эпохи, но не учитывает
  всю историю выбора на eval. Сам selected p=.5 linear пока не превосходит.

Blend в таблице использует linear и **MLP16/p=.1**. Сочетание linear с
MLP32/p=.5 не проверялось; его качество не следует из приведённых результатов.

Источники: [boosting](../outputs/text_router_boosting_review/conclusions.md),
[small MLP](../outputs/text_router_small_mlp_review/conclusions.md),
[blend](../outputs/text_router_blend_review/conclusions.md),
[dropout](../outputs/text_router_dropout_review/conclusions.md).

### 4.7. Какой IDLM-router зафиксирован

Для архитектурных сравнений выше контроль —fixed epoch 200. В общих
[итоговых IDLM-графиках](text_oracle_router_report.md) используется
**Linear / utility, BCE epoch 400**, выбранный по policy estimation на legacy eval из 50/100/200/400.
Его new eval gain 0.9756 и контрольные 0.9800 относятся к разным checkpoints.
Считать их одним и тем же вариантом или объявлять 400 доказанно лучшей
эпохой нельзя.

Рабочий вывод: сохранять Linear / utility, BCE как основной простой reference;
регуляризованную маленькую MLP и blend — как конкурентные варианты с
небольшими, пока не окончательно подтверждёнными прибавками.

## 5. MDLM: объём и условия sweep

MDLM здесь — **TinyGSM checkpoint**, не OWT. Backbone и question features
заморожены. Для greedy используется train N4096/S1 —один точный бинарный outcome
на вопрос/K; повторных stochastic rollout для такого decoder нет. Для
stochastic confidence T=1 используется train N4096/S64; full eval
N2048 имеет независимые rollout с S=64 для policy estimation и S=128 для
evaluation. Выбор head settings использует только legacy eval.

Основной action set —K3=32/64/128. Для greedy сопоставляются два
preprocessing: L2-нормированные признаки и те же признаки с дополнительной
стандартизацией по train N4096. Конфигурации с разными preprocessing приведены
в одной таблице раздела 7. Дополнительный action set K4=32/64/128/256
рассмотрен в приложении A.

Для L2-признаков проверены Linear / utility, BCE/MSE/BCE+gain/gain и MLP16/32 с
dropout.1/.5, checkpoints10/25/50/100/200. Для стандартизованных признаков
полная сетка архитектур и целей общая у greedy и stochastic MDLM:

На **каждый action set / sampler с полной сеткой**:

| Семейство | Проверенная сетка | Вариантов |
|---|---|---:|
| Linear / utility | BCE/MSE/gain/BCE+gain α=.25/1/4; WD=.001/.01/.1/1 | 24 |
| Linear / utility gains | Adjacent/all-pairs; те же 4 WD | 8 |
| MLP / utility | h8/16/32/64; p0/.2/.5; WD=.01/.1; BCE/MSE/BCE+gain α1 | 72 |
| MLP / utility gains | h16/32; p0/.5; WD=.01/.1; adjacent/all-pairs | 16 |
| Ridge / utility gains | Adjacent/all-pairs ×8 λ от 0 до 1 | 16 |

120 neural variants ×3 seeds ×9 checkpoints
(1/2/5/10/20/50/100/200/400) = **3240 neural checkpoints**, плюс 16 ridge.
Выбор сравнивает 1096 вариантов «конфигурация + эпоха» с усреднением seeds;
seed не выбирается по качеству. Optimizer —AdamW, lr.001, batch 256.

Стандартизация оценивает mean/SD только по train N4096. MLP дополнительно
содержит собственный LayerNorm. Варианты с L2-признаками обучались с
batch 128, со стандартизованными —с batch 256. Preprocessing и training
settings являются частью конфигурации, а не основанием исключать строки
из общего сравнения. Их совместное изменение не изолирует эффект архитектуры.

Каждая family выбирает настройки по legacy eval N512; общий winner тоже выбирается
по legacy eval. New eval N1536 не используется для выбора. Фактические settings и числа
ниже прочитаны из `selection.json`/`analysis.json` соответствующей серии.

Протоколы: [greedy router](text_mdlm_router.md),
[широкий greedy sweep](text_mdlm_greedy_router_sweep.md),
[stochastic sweep](text_mdlm_stochastic_router.md).

## 6. MDLM stochastic confidence, T=1

Основная оценка —new eval N1536/S128, train N4096/S64. Результаты выбранных
представителей пяти семейств:

| Семейство | Выбранный loss | h / dropout | WD / λ | Epoch | Gain на new eval, п.п. | 95% CI gain |
|---|---|---|---:|---:|---:|---|
| Linear / utility | BCE+gain α=4 | — | 1 | 400 | 1.669 | [+1.067; +2.297] |
| Linear / utility gains | Adjacent MSE | — | 1 | 50 | 1.260 | [+0.772; +1.791] |
| MLP / utility | BCE | 32 / 0.5 | 0.1 | 20 | 2.311 | [+1.904; +2.732] |
| MLP / utility gains | All-pairs MSE | 16 / 0.5 | 0.1 | 20 | 1.946 | [+1.532; +2.385] |
| Ridge / utility gains | all_pairs | — | 1 | — | 2.399 | [+2.004; +2.824] |

### 6.1. Что изменилось относительно linear

Парные contrasts на new eval N1536:

| Сравнение | Δ gain, п.п. | 95% CI Δ |
|---|---:|---|
| MLP / utility −Linear / utility | +0.642 | [+0.251; +1.049] |
| Ridge / utility gains −Linear / utility | +0.730 | [+0.323; +1.172] |
| Linear / utility gains −Linear / utility | −0.410 | [−0.688; −0.102] |
| MLP / utility gains −MLP / utility | −0.364 | [−0.640; −0.102] |
| Ridge / utility gains −MLP / utility | +0.088 | [−0.194; +0.376] |

В этом протоколе nonlinear utility head полезна. Но из последней строки
не следует, что ridge доказанно лучше MLP: парный CI включает 0. Также
нельзя приписать +0.642 только архитектуре — сравниваются выбранные
представители семейств, отличающиеся loss, decay и epoch.

Общий winner по legacy eval —**MLP32, BCE, dropout.5, WD=.1, epoch 20**.
Его new eval gain 2.311 п.п., full eval gain 2.306 п.п. Ridge имеет немного
более высокую new eval point estimate 2.399, но менять winner после просмотра
new eval на него было бы дополнительным выбором по оценочной когорте.

### 6.2. Что говорит выбор эпох и loss

MLP / utility и MLP / utility gains выбраны на 20 эпохах, Linear / utility gains —на 50, Linear / utility
—на 400. Универсальный рецепт «всем головам дать больше эпох» не поддержан:
выбранные длительности существенно различаются. Это результат selection,
а не доказательство истинной оптимальности каждой эпохи.

BCE+gain α4 выбран внутри Linear / utility family, но общий победитель —
MLP с **обычной BCE**. Поэтому наличие gain-loss у одной выбранной головы
не доказывает его универсальной пользы. Utility gain regression тоже не всегда
лучше: neural utility gain heads уступают соответствующим utility controls,
тогда как регуляризованный closed-form ridge конкурентен.

Покрытие oracle gap у выбранной MLP на new eval —около 23% по точечной оценке
сопоставленного oracle approximation. Это не истинная верхняя граница и
не означает, что остальные 77% обязательно доступны другой архитектуре.

Источники: [analysis](../outputs/text_mdlm_stochastic_router/analysis.json),
[selection](../outputs/text_mdlm_stochastic_router/selection.json),
[парные дополнительные contrasts](../outputs/text_mdlm_stochastic_router/review.json),
[готовый отчёт](../outputs/text_mdlm_stochastic_router/report.md).

## 7. MDLM greedy confidence: сравнение вариантов на K3

Основной набор действий роутера —**K={32,64,128}**. Данные: train N4096/S1,
calibration N512; основная оценка —new eval N1536/S1. Targets —точные бинарные outcomes
greedy decoder: повторных rollout для оценки utility нет. Bootstrap отражает
различия между вопросами и неопределённость сравнения фиксированных policies.

### 7.1. Сводная таблица

Каждая строка —отдельная конфигурация, выбранная по legacy eval внутри своего
исследованного семейства/loss/preprocessing; фиксированный epoch 200-контроль
отмечен отдельно. Это сводка всех таких представителей, а не перечень каждого
checkpoint сетки. Строки сгруппированы по типу выхода и головы.

**L2** —исходные L2-нормированные frozen features, batch 128;
**L2 + std** —те же признаки после стандартизации по train, batch 256.
Для neural heads используется AdamW/lr.001; для ridge указан λ, а не AdamW WD.
MLP включает входной LayerNorm. Метрика —mean gain над independent при
фактическом полном NFE, с учётом одного feature forward.

| Выход | Голова | Признаки | Loss | WD / λ | Epoch | Gain на new eval, п.п. | 95% CI gain |
|---|---|---|---|---:|---:|---:|---|
| Utilities | Linear, контроль | L2 | BCE | 0.001 | 200 | 1.457 | [+0.514; +2.363] |
| Utilities | Linear | L2 | BCE | 0.01 | 25 | 1.614 | [+1.003; +2.207] |
| Utilities | Linear | L2 | Utility MSE | 0.01 | 25 | 1.673 | [+1.061; +2.274] |
| Utilities | Linear | L2 | Gain-only | 0.01 | 10 | 1.133 | [+0.619; +1.651] |
| Utilities | Linear | L2 | BCE+gain, α=1 | 0.01 | 10 | 1.302 | [+0.806; +1.781] |
| Utilities | Linear | L2 + std | Utility MSE | 1 | 400 | 0.406 | [-0.740; +1.528] |
| Utilities | MLP32, p=0.5 | L2 | BCE | 0.1 | 10 | 1.429 | [+0.801; +2.068] |
| Utilities | MLP32, p=0.5 | L2 | Utility MSE | 0.1 | 10 | 1.576 | [+0.996; +2.180] |
| Utilities | MLP32, p=0.5 | L2 | Gain-only | 0.1 | 10 | 1.026 | [+0.364; +1.690] |
| Utilities | MLP32, p=0.5 | L2 | BCE+gain, α=1 | 0.1 | 10 | 1.538 | [+0.912; +2.180] |
| Utilities | MLP64, p=0.2 | L2 + std | BCE | 0.01 | 5 | 0.480 | [-0.439; +1.374] |
| Utility gains | Linear | L2 + std | Adjacent MSE | 1 | 20 | 0.151 | [-0.822; +1.112] |
| Utility gains | MLP16, p=0.5 | L2 + std | All-pairs MSE | 0.1 | 10 | 0.517 | [-0.278; +1.326] |
| Utility gains | Ridge | L2 + std | All-pairs MSE + L2 | 0.1 | — | 0.914 | [+0.015; +1.815] |

Independent в сохранённых greedy-сравнениях имеет четыре доступных действия
32/64/128/256, тогда как роутеры этой таблицы —только три. Это общий и более
сильный baseline; его не переоптимизировали с ограничением до K3 ради отчёта.

### 7.2. Архитектура и training settings

- **Linear / utility:** самая высокая точка —MSE, L2-признаки, WD=.01,
  epoch 25: **1.673 п.п.** Разность BCE с этим MSE-вариантом равна
  −0.058 п.п., парный CI [−0.167; +0.055]; превосходство MSE не установлено.
- **MLP / utility:** на L2-признаках MSE-вариант даёт 1.576 п.п.; его разность
  с указанным linear MSE —−0.097 п.п., CI [−0.577; +0.395]. Более сложная
  голова не показала преимущества. Конфигурации со стандартизацией тоже
  включены в общий каталог, но отличаются одновременно training settings.
- **Utility gain prediction:** regularized ridge на стандартизованных признаках даёт
  0.914 п.п.; neural utility gain heads —0.151/0.517 п.п. Эти точки сами по себе
  не доказывают superiority ridge над каждой другой головой. Все доступные
  парные contrasts стандартизованных семейств к их Linear / utility reference
  имеют CI, включающий 0.

Самая высокая new eval point estimate не означает доказанно лучшую конфигурацию
или разрешение выбирать метод по new eval N1536. Все settings в таблице зафиксированы
по legacy eval либо заданы как контроль; сравнения по new eval остаются development
assessment с ограничениями из раздела 2.

### 7.3. Как интерпретировать preprocessing

Все строки можно сравнивать на общих вопросах и при общем правиле matched
compute. Стандартизация —часть описания модели, а не запрет на объединение
результатов. Однако различие двух строк нельзя приписать только голове,
если одновременно меняются preprocessing, regularization, batch size и epoch.

Для linear стандартизация не меняет выразительность. Пусть
\(\mu\) —train mean, а \(D\) —диагональная матрица scale признаков.
При \(z'=D^{-1}(z-\mu)\) logits \(Wz+b\) точно воспроизводятся параметрами
\(W'=WD\), \(b'=b+W\mu\). Она меняет геометрию оптимизации и эффективное
действие регуляризации. Для MLP со входным LayerNorm такой простой
эквивалентности в общем случае нет. Из таблицы нельзя заключить, что именно
стандартизация вызвала наблюдаемую разницу качества.

Рабочий reference на K3 —**Linear / utility/MSE, L2, WD=.01, epoch 25**.
Его legacy eval selection gain 1.831 п.п. —наибольший среди представителей этой
K3-таблицы; настройки не выбирались по new eval N1536.
Для причинного вывода о preprocessing нужна отдельная согласованная абляция;
для парного ранжирования всех представленных candidates —единый набор
contrasts. Одних отдельных CI gain для этого недостаточно.

Источники чисел: [L2 analysis](../outputs/text_mdlm_router/analysis.json),
[L2 settings](../outputs/text_mdlm_router/selection.json),
[парные contrasts L2](../outputs/text_mdlm_router/review_contrasts.json),
[L2 + std analysis](../outputs/text_mdlm_greedy_router_sweep/k128/analysis.json),
[L2 + std settings](../outputs/text_mdlm_greedy_router_sweep/k128/selection.json).
Дополнительный набор действий K4 —в приложении A.

## 8. Что можно считать абляцией, а что — сравнением pipelines

| Проверка | Насколько изолирован фактор | Допустимый вывод |
|---|---|---|
| IDLM, фиксированная голова по эпохам | Одна trajectory и данные | Позднее улучшение BCE может не улучшать routing |
| IDLM BCE/BCE+gain/gain-only | Одна sigmoid-linear architecture, согласованная сетка | В этой сетке смена loss не дала преимущества |
| IDLM Ridge / utility gain prediction против sigmoid-linear | Меняются loss, class и optimizer | Utility gain regression работоспособна, но её superiority не показана |
| IDLM p=.1→.5 при h32/epoch 100/WD=.1 | Остальные настройки фиксированы | Dropout улучшает эту MLP; contrast вторичный |
| IDLM N×S | Вложенные метки и одинаковый контроль | Больше данных даёт небольшой положительный эффект |
| MDLM MLP/ridge против linear в одном sweep | Сравниваются tuned family representatives | Практический выбор family меняет качество; это не эффект одного слоя/loss |
| Greedy на L2 против L2 + std | Меняются preprocessing и training settings | Готовые роутеры сравнимы, но эффект стандартизации не изолирован |
| IDLM против MDLM/greedy против stochastic | Меняются generator, targets, шум и иногда grid/preprocessing | Нельзя ранжировать архитектуры по одной межсерийной разности gains |

## 9. Практические выводы и непроверенные гипотезы

| Setting | Сильный зафиксированный reference | Статус альтернатив |
|---|---|---|
| IDLM ancestral | Linear / utility +BCE, контрольepoch200; в итоговых графиках selected epoch 400 | MLP32/p=.5 и probability blend конкурентны, superiority не установлена |
| MDLM stochastic confidence T=1 | MLP32/BCE/p=.5/WD=.1/epoch 20, выбор на legacy eval | Ridge all-pairs λ1 статистически не отличён от MLP и стоит сохранить контрольным |
| MDLM greedy, K3 | Linear / utility/MSE, L2, WD=.01, epoch 25 | MLP и ridge включены в общий каталог; универсальное превосходство архитектуры не установлено |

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

1. IDLM blend linear с MLP32/p=.5: проведённый blend использовал MLP16/p=.1.
2. Строго согласованная абляция scaling features для greedy MDLM при одной
   архитектуре, optimizer и selection grid.
3. Новые узкие comparisons на нетронутой assessment/test-выборке после
   фиксации heads. Имеющиеся CI не компенсируют многократное использование eval.
4. Полная end-to-end latency экономия всех этих вариантов. NFE savings и
   compute-for-accuracy envelopes сами по себе её не доказывают.

Эти пункты — пробелы в evidence, а не утверждённые новые запуски.

## 10. Навигация по исходным результатам

- IDLM snapshot: [idlm_status_2026-11-04.md](idlm_status_2026-11-04.md).
- Общий IDLM protocol: [text_router_experiments.md](text_router_experiments.md).
- Trajectory, regularization, utility gain/loss studies: соответствующие
  `outputs/text_router_*_review/conclusions.md` и `supplementary.json`,
  ссылки приведены в разделе 4.
- N×S/эпохи: `outputs/text_train_factorial{,_review}`,
  `outputs/text_factorial_epochs{,_review}`.
- Нелинейные головы IDLM: `outputs/text_router_boosting{,_review}`,
  `text_router_small_mlp{,_review}`, `text_router_blend{,_review}`,
  `text_router_dropout{,_review}`.
- MDLM greedy на L2-признаках: `outputs/text_mdlm_router`.
- MDLM stochastic sweep: `outputs/text_mdlm_stochastic_router`.
- MDLM greedy на L2 + std: `outputs/text_mdlm_greedy_router_sweep/k128`; K4 —приложение A.

Таблицы MDLM в разделах 6/7 и приложении A непосредственно извлечены из сохранённых
JSON; CI и choices не переоценивались по новым данным. Для IDLM использованы
ранее проверенные review-артефакты и их подтверждение на new eval N1536. Подробные
числовые артефакты находятся в локальном `outputs/` и не все входят в Git;
ссылки на них рассчитаны на рабочий checkout с сохранёнными результатами.


## Приложение A. Дополнительный action set K4

**K={32,64,128,256}** —дополнительный сеттинг, не основной K3 comparison.
Данные, критерий выбора по legacy eval, new eval N1536 assessment и matched-compute
метрика определены так же, как в разделе 7. Preprocessing и batch sizes
обозначены одинаково. Independent имеет все четыре действия.

### A.1. Сводная таблица вариантов

| Выход | Голова | Признаки | Loss | WD / λ | Epoch | Gain на new eval, п.п. | 95% CI gain |
|---|---|---|---|---:|---:|---:|---|
| Utilities | Linear, контроль | L2 | BCE | 0.001 | 200 | 1.468 | [+0.533; +2.368] |
| Utilities | Linear | L2 | BCE | 0.001 | 25 | 1.672 | [+1.057; +2.267] |
| Utilities | Linear | L2 | Utility MSE | 0.01 | 25 | 1.674 | [+1.065; +2.270] |
| Utilities | Linear | L2 | Gain-only | 0.01 | 25 | 1.539 | [+0.864; +2.223] |
| Utilities | Linear | L2 | BCE+gain, α=1 | 0.01 | 10 | 1.341 | [+0.855; +1.826] |
| Utilities | Linear | L2 + std | Gain-only | 1 | 20 | 0.416 | [-0.617; +1.404] |
| Utilities | MLP32, p=0.5 | L2 | BCE | 0.1 | 10 | 1.369 | [+0.813; +1.951] |
| Utilities | MLP32, p=0.5 | L2 | Utility MSE | 0.1 | 10 | 1.537 | [+0.978; +2.117] |
| Utilities | MLP32, p=0.5 | L2 | Gain-only | 0.1 | 10 | 1.092 | [+0.467; +1.739] |
| Utilities | MLP32, p=0.5 | L2 | BCE+gain, α=1 | 0.1 | 10 | 1.450 | [+0.914; +2.019] |
| Utilities | MLP64, p=0.5 | L2 + std | BCE+gain, α=1 | 0.1 | 5 | 0.991 | [+0.106; +1.867] |
| Utility gains | Linear | L2 + std | Adjacent MSE | 1 | 20 | 0.172 | [-0.787; +1.122] |
| Utility gains | MLP16, p=0.5 | L2 + std | All-pairs MSE | 0.1 | 10 | 0.681 | [-0.095; +1.489] |
| Utility gains | Ridge | L2 + std | Adjacent MSE + L2 | 1 | — | 1.369 | [+0.674; +2.093] |

### A.2. Выводы по дополнительному сеттингу

- Linear / utility/MSE на L2-признаках даёт **1.674 п.п.**, CI
  [+1.065; +2.270]. В соответствующем K3-варианте 1.673 п.п.; точечное
  изменение почти нулевое и не доказывает преимущества добавления K256.
- На L2 + std ridge adjacent, λ=1 даёт **1.369 п.п.**, CI
  [+0.674; +2.093]; full eval gain 1.279, CI [+0.700; +1.887].
- Его разность с Linear / utility на **тех же стандартизованных признаках**:
  +0.953 п.п., парный CI [+0.231; +1.722]. Это не сравнение с L2/MSE reference.
- MLP / utility/BCE+gain на L2 + std даёт 0.991 п.п.; его разность с linear
  utility той же группы +0.575, CI [−0.149; +1.286]. Строгое превосходство
  ridge над всеми другими вариантами не установлено.
- Внутри L2-группы MLP−linear MSE: −0.138 п.п., CI [−0.617; +0.368].

K4 рассматривается отдельно: его результаты не используются для выбора
лучшего K3-router и не подменяют основной reference из раздела 7.

Источники: [L2 analysis](../outputs/text_mdlm_router/analysis.json),
[L2 settings](../outputs/text_mdlm_router/selection.json),
[L2 + std K4 analysis](../outputs/text_mdlm_greedy_router_sweep/k256/analysis.json),
[L2 + std K4 settings](../outputs/text_mdlm_greedy_router_sweep/k256/selection.json).
