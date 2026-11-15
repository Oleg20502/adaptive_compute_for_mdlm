# DUO T=0.1: готовность train4096 S128

Запуск завершён: **2 097 152** outputs, **32 768** shards, generation и scoring
complete, backlog0, pipeline errors0. Время pipeline — **9 ч 38 мин** против
предварительной оценки 10–13 часов. Средняя скорость — 60.50 outputs/s,
включая scoring. Измеренный NFE8/16/32/64; prefix violations0, remaining MASK0.

Скачаны компактные артефакты в `outputs/text_duo_t01_train4096_s128`.
Проверены SHA-256 train/dev/frozen_data из study manifest, бинарность rewards,
ID/order train и непересечение train/dev. Dev файл побайтово совпадает с
прежним `outputs/text_duo_t01_oracle_est256/oracle/utility_table.npz`:
все est256/eval128 и cohorts сохранены.

## Accuracy и точность labels

| K | Train4096 S128 accuracy, % | Dev2048 eval128 accuracy, % | RMS SE train utility, п.п. |
|---:|---:|---:|---:|
| 8 | 15.122 | 15.879 | 2.660 |
| 16 | 25.620 | 26.204 | 3.176 |
| 32 | 32.286 | 32.732 | 3.295 |
| 64 | 35.840 | 35.988 | 3.303 |

Различие train/dev здесь описательное: это разные вопросы, и модель ещё не
обучалась на этих router labels. По этим цифрам нельзя судить о generalization
роутера или установить значимость различия когорт.

| Переход | Средний train gain, п.п. | Corr двух независимых половин S64 | RMS SE разности при S128, п.п. |
|---|---:|---:|---:|
| 8→16 | 10.498 | 0.681 | 4.143 |
| 16→32 | 6.666 | 0.413 | 4.577 |
| 32→64 | 3.554 | 0.184 | 4.666 |

Для utility оценка noise variance на вопрос равна sample variance бинарных
rewards /128. Для разности независимых K используется сумма двух таких
variance. Таблица показывает sqrt(mean(noise variance)) по вопросам. Это
условный Monte Carlo SE одного label, не SE среднего accuracy по вопросам.
Split-half корреляция берётся между разностями, оценёнными по первым и вторым
64 rollout; она характеризует воспроизводимость labels, не предсказуемость
по question features. Нулевые эмпирические variance у крайних labels не
означают известную без ошибки истинную вероятность.

Отрицательные оценённые разности встречаются на 4.8% /12.0% /22.2% вопросов.
Из-за конечного S это нельзя интерпретировать как долю истинно немонотонных
utility. Особенно осторожно нужно обращаться с переходом 32→64.

## Scoring statuses

570 788 correct; 1 202 596 wrong_answer; 314 574 execution_error;
8 752 invalid_code; 424 timeout; 18 missing_function. Эти статусы являются
исходами scoring сгенерированного кода; непройденные ответы имеют reward0.
Они не означают 314 тысячи ошибок pipeline: infrastructure errors пусты,
все ячейки оценены. Официальный test не использовался.

## Следующий этап

Данных достаточно для первого router sweep. Новые dev-генерации не нужны.
Нужна отдельная адаптация feature extraction для time-conditioned DUO:
существующий DLM encoder явно отвергает time conditioning и использует masked
suffix/sigma0. Нельзя незаметно снять этот guard и считать рецепт корректным
для uniform diffusion. Следует зафиксировать noise/time/input recipe,
считать стоимость feature forward и сопоставлять policies по total mean NFE.

После этого: линейные heads, небольшие MLP с dropout/weight decay, utility и
direct-gain losses, nested S32/64/128. Выбирать настройки по legacy512;
new1536 не включать в гиперпараметрический выбор. Они уже неоднократно
использовались в исследовании, поэтому это исследовательская оценка;
официальный test остаётся финальной проверкой после фиксации метода.
Результатов обученного DUO-роутера пока нет; oracle gain1.744 п.п. остаётся
ориентиром, а не ожидаемым гарантированным router gain.

Воспроизведение CPU-проверок:

```bash
PYTHONPATH=src python docs/analysis/analyze_duo_train_labels.py
```

Выход: `inspection/label_diagnostics.json` с метриками и hashes inputs/script.
