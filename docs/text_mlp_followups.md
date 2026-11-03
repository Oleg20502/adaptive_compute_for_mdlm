# Смешивание linear/MLP и dropout

Два независимых followup на сохранённых N4096S128 labels/features. Новых генераций/признаков/API-запросов нет; TinyGSM остаётся на паузе. Общий input: `outputs/text_train_factorial`; reference MLP: завершённый `outputs/text_router_small_mlp`. Проверяются hashes, ID alignment, одинаковые labels/features/linear controls, seeds/LR/batch/encoder/caps. Входы блокируются shared-lock, output отдельный.

## Смешивание без обучения

Фиксируется прежний old-est-selected MLP16,decay.1,epoch50; никакого повторного поиска MLP для смешивания. Для каждого seed используется его же linear/MLP. Вероятности смешиваются: u=(1−alpha)*u_linear+alpha*u_MLP. Одна общаяalpha для всехK,бюджетов иseed. Сетка0/.1/.25/.5/.75/1. Концы копируются точно:alpha0 —исходныйlinear,alpha1 —исходныйMLP. Логиты/готовые allocations не смешиваются.

Цена compute заново калибруется на calibration512 по смешанным scores, затем выбираетсяalpha с максимальным средним routinggain на старомest512 по3seed/caps48/64/80. При точной ничьей предпочтительнее меньшаяalpha. Alpha0 входит в сетку, поэтому лучший критерий наest не хуже linear; **это не гарантия выигрыша наheldout**. Общий encoder используется один раз (overhead1NFE), без удвоения стоимости DLM features. Дополнительная стоимость двух маленьких голов не измеряется этим NFE сравнением.

До загрузки expanded-dev outcomes сохраняетсяselection.json. Оцениваются выбраннаясмесь,pureMLP иlinear; весьalpha-grid наnewdev не перебирается. Old-estкриваяalpha —диагностическая. Результат exploratory: newdev уже использовалась в разработке.

Повторить готовую числовую проверку без обучения наcloud:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-blend \
  --config configs/text_router_blend.yaml \
  --source-root outputs/text_train_factorial \
  --output outputs/text_router_blend
```

## Dropout

Сетка dropout0/.1/.3/.5,hidden16/32,weight_decay фиксирован.1 (ранее выбран поoldest для обеихширин),checkpoints25/50/100/200/400,lr.001,batch128,BCE,3seed. Архитектура прежняя:LayerNorm→Linear→GELU→Dropout→Linear→sigmoid. Early stopping/best-state restoration выключены. Выбираются лучшие width/epoch отдельно для каждогоdropout и общийпобедитель поold-estgain. Точнаяничья:раньшеepoch,меньшеwidth,меньшеdropout.

Dropout.1 не обучается: переиспользуются соответствующие проверенные reference-checkpoints. Остальные3dropout*2width*3seed=18новыхтраекторий,90новыхcheckpoints. Одновременного повторного подбора weight_decay в этом запуске нет. Никакие новыеdev-labels не участвуют в выборе. Оценка выполняется только после глобальнойфиксации выбора для всехdropouts.

Запуск вtmux наmlspace:

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src \
outputs/text_backend_validation/venv/bin/python -u -m adaptive_text run-router-dropout \
  --config configs/text_router_dropout.yaml \
  --source-root outputs/text_train_factorial \
  --output outputs/text_router_dropout \
  2>&1 | tee -a outputs/text_router_dropout.log
```

CPU:добавить `--set router.device=cpu` с отдельнымoutput,напримерoutputs/text_router_dropout_cpu. Зависимости прежние. Новые траектории пересчитываются с начала только при отсутствии полного набораcheckpoints, готовые переиспользуются. Для продолжения таже команда; cfg/input/code менять во время запуска не следует. Выбор зафиксирован и не переопределяется поnew outcomes при повторном анализе.

## Общая оценка/артефакты

Primary —общийselected против сохранённогоlinear наnew1536eval128;legacy512/combined2048 и отдельныеdropout winners/pureMLP —secondary. Independent выбирается наoldest и matched пофактическому среднему totalNFE каждойpolicy. Bootstrap5000 по вопросам,условно наheads/calibration; сохранены парныеCI и дополнительныеодновременныеCI для показанныхконтрастов внутрикогорты. Это не поправка на всюисторию экспериментов. Officialtest не используется. Rawaccuracy между разнымиpolicy приразномactualNFE не являетсяfixed-computeконтрастом.

Сохраняютсяselection.json,model_index.json,predictions/policies,analysis.json,per_question.npz,report.md,comparison.png,selection_curves.png. Dropout `stages/` содержит новые trainартефакты; `runs/` —ссылки на stages и исходныеdropout.1 controls, без копирования/изменения reference. Для скачивания полного автономного результата следует следовать этим ссылкам: `rsync -avL ...` либо `tar -h ...`. Источник reference нельзя удалять при продолжении запуска.
