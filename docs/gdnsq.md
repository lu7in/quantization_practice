# Протокол экспериментов GDNSQ

Для перепроверки тестовых метрик достаточно готовых чекпойнтов из репозитория. Этот протокол описывает полную пересборку, включая получение FP16-базы, калибровку PTQ, обучение GDNSQ и анализ чувствительности. [Быстрая оценка готовых моделей](../README.md#повторить-оценку-готовых-моделей)

Выполняйте команды в PowerShell из корня репозитория после установки зависимостей. При пересборке команды пишут чекпойнты с опубликованными именами в `artifacts/checkpoints/`. Чтобы сохранить готовые веса исходного клона, пересборку можно провести в отдельном клоне. [Настройка окружения](../README.md#окружение)

```powershell
$python = '.\.venv\Scripts\python.exe'
```

## Что происходит на каждом этапе

1. **Подготовка графа.** `surgery.py` через адаптер строит преобразованную модель, переносит исходные веса и сохраняет FP16-чекпойнт с параметрами графа. Внимание разложено на оценку `QKᵀ`, выбор ключей, нормализацию и смешивание `PV`. В конфигурации DeiT остаются 64 ключа из 197, остаточная масса учитывается отдельной поправкой. У MambaIR `top_k=256` покрывает все позиции окна 16×16. Обе конфигурации разрешают обычное матричное умножение через `allow_matmul=true`. [Сборка](../src/transformer_surgery/surgery.py) · [Адаптеры](../src/transformer_surgery/models/adapters.py) · [Операции графа](../src/transformer_surgery/ops.py)
2. **PTQ.** Выбранные в JSON узлы наблюдаются на обучающих данных. По статистикам строятся фиксированные параметры квантования, затем модель сохраняется с PTQ-обёртками. Градиентного дообучения весов здесь нет. [Реализация PTQ](../src/transformer_surgery/ptq.py)
3. **GDNSQ.** FP16-чекпойнт становится замороженным учителем. Копия модели служит учеником с FP32-параметрами и имитацией квантования в прямом проходе. На калибровке минимум и максимум задают начальную 10-битную сетку. Веса получают сетку на выходной канал, активации — одну сетку на тензор. [Сценарий обучения](../src/transformer_surgery/cli/gdnsq.py) · [Квантователь](../src/transformer_surgery/internal/gdnsq.py)

В GDNSQ значения отсекаются по границам диапазона и округляются до ближайшего уровня сетки. В обратном проходе градиенты по значениям и границам идут через отсечение, а симметричный шум Бернулли даёт вклад в градиент по шагу. Ширина диапазона и шаг обучаются в логарифмической шкале.

RAdam оптимизирует ошибку относительно учителя и штраф за превышение целевой разрядности. Вес штрафа зависит от номера шага и средней ошибки на предыдущих шагах. Для параметров квантователей задана отдельная скорость обучения, а в заключительной фазе скорости экспоненциально снижаются. Реализация следует уравнениям 11–21 статьи и сверена с открытой реализацией MHAQ. [Статья GDNSQ](https://arxiv.org/html/2508.14004v1#S2) · [Ревизия MHAQ](https://github.com/aifoundry-org/MHAQ/tree/7be72aad747ff32306d12be18d39b3a2593f3fbb)

После обучения квантователь ограничивает целочисленные коды заданной разрядностью. При W4A4 допустимы коды от 0 до 15. Коды преобразуются обратно в значения для операций с плавающей точкой. Перед публикацией чекпойнта сценарий GDNSQ сравнивает выходы до и после перезагрузки и проверяет диапазоны кодов на валидации. В `history` сохраняется непрерывная оценка разрядности до фиксации битов, а `codes_by_quantizer` содержит итоговый аудит кодов.

## DeiT-Tiny на Oxford-IIIT Pet

### Исходные веса и подготовка FP16

Исходный классификатор `ts_pretrain_pet_deit_tiny.pt` уже входит в репозиторий. При пересборке с нуля команда ниже загружает DeiT-Tiny с весами ImageNet из `timm` и обучает только классификационную голову на 37 породах. Эпоха выбирается по точности на `trainval` с преобразованиями для оценки. Для пересборки остальных вариантов этот шаг можно пропустить, если используется готовый исходный чекпойнт. [Конфигурация обучения головы](../configs/pretrain/pet_deit_tiny.json)

```powershell
& $python -m transformer_surgery.cli.pretrain_pet --config configs/pretrain/pet_deit_tiny.json
```

Из исходного чекпойнта собирается `ts_surgery_topk64_fast_fp16.pt`. Это общий вход для PTQ и GDNSQ и строка FP16 в итоговой таблице. [Конфигурация подготовки](../configs/surgery/topk64_fast_fp16.json)

```powershell
& $python -m transformer_surgery.cli.surgery --config configs/surgery/topk64_fast_fp16.json
```

### Калибровка и обучение

PTQ калибруется на всём `trainval`. Для GDNSQ начальное значение генератора `seed=0` задаёт разделение `trainval` на 3 312 изображений для калибровки и обучения и 368 для внутренней валидации. В каждом из 12 блоков квантование охватывает веса и входы четырёх линейных слоёв, а также операнды `QKᵀ` и `PV`. Для `PV` PTQ наблюдает `V` после выборки по индексам, GDNSQ квантует `V` перед ней. Классификационная голова, проекция патчей, смещения, нормализации, нелинейности, маршрутизация и отдельная поправка на хвост используют арифметику с плавающей точкой.

GDNSQ минимизирует дивергенцию Джеффриса между распределениями классов учителя и ученика, то есть сумму KL-дивергенций в обоих направлениях. Все три режима проходят 1 200 шагов с нарастающим штрафом за разрядность и 300 шагов снижения скорости обучения. Смешанные режимы используют ту же конфигурацию с явным переопределением битов и имени выходного файла. [Конфигурация GDNSQ](../configs/gdnsq/deit_pet_w4a4.json)

```powershell
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w8a8.json
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w4a4.json
& $python -m transformer_surgery.cli.gdnsq --config configs/gdnsq/deit_pet_w4a4.json
& $python -m transformer_surgery.cli.gdnsq --config configs/gdnsq/deit_pet_w4a4.json --weight-bits 4 --activation-bits 8 --output artifacts/checkpoints/ts_gdnsq_pet_w4a8.pt
& $python -m transformer_surgery.cli.gdnsq --config configs/gdnsq/deit_pet_w4a4.json --weight-bits 8 --activation-bits 4 --output artifacts/checkpoints/ts_gdnsq_pet_w8a4.pt
```

### Проверка на официальной тестовой выборке

```powershell
& $python scripts/evaluate_deit_pet_quantization.py
```

Скрипт сравнивает все шесть вариантов на 3 669 изображениях `test` с одинаковой предобработкой. Кросс-энтропия вычисляется в FP32. В `artifacts/metadata/deit_pet_quantization_test.json` записываются Top-1, кросс-энтропия, разница с FP16 и аудит по узлам. В опубликованном прогоне GDNSQ W4A4 использовал коды 0–15, с 1–16 занятыми уровнями на канал весов и 7–16 на сетку активаций. У PTQ W4A4 наблюдались коды от −7 до 7 для весов и от −8 до 7 для активаций. [Опубликованные метрики и коды](../results/deit_pet_quantization_test.json)

## MambaIRv2-Light ×2 на DIV2K и Set5

### Исходные веса и данные

Сначала разместите исходники архитектуры в `mambal/softmax/MambaIR/` на ревизии `33d7b3460c4665229334cc8de38c7f4c766ed3be`. Для пересборки скачайте опубликованные веса Light-SR ×2. Скрипт без `--set5-only` подготавливает пять пар Set5 и первые 16 обучающих пар DIV2K ×2 с номерами 0001–0016. [Команды загрузки архитектуры](../README.md#проверка-mambairv2-light) · [Исходники MambaIR](https://github.com/csguoh/MambaIR/tree/33d7b3460c4665229334cc8de38c7f4c766ed3be) · [Исходные веса](https://huggingface.co/cguoh/MambaIR/blob/e43ef295891f79037e9e2f4d4918fde54ae7791d/MambaIRv2_ckpt/mambairv2_lightSR_x2.pth) · [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) · [Пары Set5 ×2](https://github.com/JingyunLiang/SwinIR/tree/6545850fbf8df298df73d81f3e8cba638787c8bd/testsets/Set5)

```powershell
curl.exe -fL -o mambal/softmax/mambairv2_lightSR_x2.pth https://huggingface.co/cguoh/MambaIR/resolve/e43ef295891f79037e9e2f4d4918fde54ae7791d/MambaIRv2_ckpt/mambairv2_lightSR_x2.pth
Get-FileHash -Algorithm SHA256 mambal/softmax/mambairv2_lightSR_x2.pth
& $python scripts/fetch_mambair_x2_pilot.py
```

Ожидаемая сумма SHA-256 исходных весов — `37090fc319e24d42992533a8ee8f72ec2f649e1054afd783f305db13f080d298`.

### Подготовка FP16, PTQ и GDNSQ

Подготовленная модель заменяет оконное внимание и LayerNorm. В диагностическом прогоне вычисление внутри переписанного LayerNorm в FP16 дало 24,19 дБ, а замена только внимания дала 38,27 дБ. Итоговая конфигурация сохраняет обе замены и вычисляет нормализацию в FP32. `Selective scan` также вычисляется в FP32 во всех сравниваемых вариантах. Тест сверяет PyTorch-реализацию scan с прямой рекурсией по выходам и градиентам. [Конфигурация подготовки](../configs/surgery/mambair_x2_topk256_fast_fp16.json) · [Тест selective scan](../tests/test_mambair_selective_scan.py)

Пилот использует LR-патчи 32×32. PTQ калибруется на всех 16 парах DIV2K. GDNSQ берёт 12 пар для калибровки и обучения, четыре для внутренней валидации. В GDNSQ используются L1-расстояние до изображения, восстановленного FP16-учителем, 400 шагов с нарастающим штрафом за разрядность и 100 шагов снижения скорости обучения. PTQ и GDNSQ охватывают 120 линейных слоёв и 40 произведений `QKᵀ` и `PV` в 20 слоях с вниманием. [Конфигурация PTQ](../configs/ptq/mambair_x2_fp16_w8a8.json) · [Конфигурация GDNSQ](../configs/gdnsq/mambair_x2_w4a4.json)

```powershell
& $python -m transformer_surgery.cli.surgery --config configs/surgery/mambair_x2_topk256_fast_fp16.json
& $python -m transformer_surgery.cli.ptq --config configs/ptq/mambair_x2_fp16_w8a8.json
& $python -m transformer_surgery.cli.gdnsq_mambair --config configs/gdnsq/mambair_x2_w4a4.json
```

### Проверка на Set5

```powershell
& $python scripts/evaluate_mambair_quantization.py --ptq-checkpoint artifacts/checkpoints/ts_ptq_mambair_x2_fp16_w8a8.pt
```

Скрипт оценивает пять полных изображений и считает PSNR и SSIM по каналу яркости после обрезки двух пикселей по краям. Маршрутизатор MambaIR стохастический даже в режиме оценки, поэтому каждый чекпойнт проверяется с `seed=0`, `1` и `2`. В `artifacts/metadata/mambair_x2_quantization_set5.json` сохраняются отдельные прогоны, средние метрики и аудит GDNSQ. В опубликованном прогоне все 120 квантователей весов и 200 квантователей активаций GDNSQ W4A4 выдали коды в пределах 0–15. [Опубликованные метрики и коды](../results/mambair_x2_quantization_set5.json)

## Графики обучения и чувствительность

Скрипт строит графики средней и максимальной оценочной разрядности по шагам обучения. Для анализа чувствительности он временно обходит квантователи одного блока DeiT или одной остаточной группы MambaIR, сохраняя обученные тензоры. Каждый вариант сравнивается с тем же GDNSQ W4A4 на той же внутренней валидационной выборке.

Для проверки на готовых весах используйте опубликованные истории. Для части MambaIR нужны исходники архитектуры и данные DIV2K, поэтому загрузите полный пилотный набор, если ранее скачали только Set5.

```powershell
& $python scripts/fetch_mambair_x2_pilot.py
& $python scripts/summarize_deit_coursework.py --mambair-history results/ts_gdnsq_mambair_x2_w4a4.json
```

После полной пересборки обеих моделей передайте истории новых запусков.

```powershell
& $python scripts/summarize_deit_coursework.py --deit-history artifacts/metadata/ts_gdnsq_pet_w4a4.json --mambair-history artifacts/metadata/ts_gdnsq_mambair_x2_w4a4.json
```

Полученные PNG и JSON записываются в `artifacts/coursework/`. В опубликованном эксперименте на 368 изображениях Pet самый большой прирост дали блоки 8 (+3,53 п. п.) и 1 (+2,99 п. п.), при нумерации с единицы. У MambaIR на четырёх валидационных патчах DIV2K наиболее заметный эффект дали группы 2 (+0,52 дБ) и 4 (+0,49 дБ), в среднем по трём прогонам. [График DeiT](../results/deit_gdnsq_bitwidth.png) · [График MambaIR](../results/mambair_gdnsq_bitwidth.png) · [Блоки DeiT](../results/deit_block_sensitivity.json) · [Группы MambaIR](../results/mambair_group_sensitivity.json)

Тесты пакета можно запустить отдельно. Они проверяют, в частности, градиенты квантователя, ограничение кодов заданной разрядностью и соответствие реализаций операций графа.

```powershell
& $python -m unittest discover -s tests -v
```
