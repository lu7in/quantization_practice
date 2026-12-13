# Квантование DeiT-Tiny и MambaIRv2-Light методом GDNSQ

В курсовой сравниваются два подхода к квантованию нейросетей. DeiT-Tiny классифицирует изображения Oxford-IIIT Pet, а MambaIRv2-Light увеличивает разрешение изображений в два раза. Для каждой модели этап `surgery` переносит исходные веса в подготовленный граф и сохраняет FP16-чекпойнт. От него независимо строятся PTQ-модель с калибровкой и GDNSQ-модель с обучаемыми квантователями.

```text
Исходные веса → surgery → подготовленный FP16-чекпойнт
                          ├─ FP16  → базовая оценка
                          ├─ PTQ   → калибровка → оценка
                          └─ GDNSQ → калибровка и обучение → оценка
```

W4A4 означает четыре бита на код веса и четыре бита на код активации в выбранных операциях. Квантование моделируется в PyTorch. Итоговые отчёты измеряют качество предсказаний и проверяют диапазоны кодов. В W4A4 у GDNSQ проверенные коды укладываются в 0–15.

## Структура репозитория

Код пакета находится в `src/transformer_surgery/`.

| Путь | Назначение |
| --- | --- |
| [`src/transformer_surgery/cli/`](src/transformer_surgery/cli/) | Команды подготовки, калибровки и обучения. Здесь же находится общий цикл обучения GDNSQ. |
| [`models/`](src/transformer_surgery/models/) | Архитектуры и адаптеры DeiT-Tiny и MambaIR. Адаптер связывает общий сценарий с данными, весами и метриками конкретной модели. |
| [`surgery.py`](src/transformer_surgery/surgery.py), [`ops.py`](src/transformer_surgery/ops.py) | Сборка подготовленной модели и операции её графа, включая LayerNorm и внимание. |
| [`ptq.py`](src/transformer_surgery/ptq.py) | Выбор узлов, калибровка и установка PTQ-обёрток. |
| [`internal/`](src/transformer_surgery/internal/) | Квантователь GDNSQ и точки его подключения, сбор статистик и расчёт метрик. |
| [`configs/`](configs/) | JSON-конфигурации для `pretrain`, `surgery`, `ptq` и `gdnsq`. Флаги командной строки переопределяют поля активного JSON. |
| [`scripts/`](scripts/) | Загрузка данных пилотного эксперимента MambaIR, оценка чекпойнтов, построение графиков и анализ чувствительности. |
| [`artifacts/checkpoints/`](artifacts/checkpoints/), [`results/`](results/) | Готовые веса и опубликованные отчёты. Повторная оценка по умолчанию пишет новые JSON в `artifacts/metadata/`. |
| [`tests/`](tests/) | Тесты квантователей, операций графа, конфигураций и точек входа. |

Данные хранятся локально в `data/`. Для MambaIR исходники внешней архитектуры загружаются в `mambal/softmax/MambaIR/`.

## Результаты

### DeiT-Tiny на Oxford-IIIT Pet

Все варианты проверены на 3 669 изображениях официальной тестовой выборки. При одинаковой разрядности W4A4 прибавка от GDNSQ относительно PTQ составила 55,76 процентного пункта.

| Режим | Top-1 | Кросс-энтропия | Изменение Top-1 к FP16 |
| --- | ---: | ---: | ---: |
| FP16 | 90,4061% | 0,349347 | — |
| PTQ W8A8 | 89,8337% | 0,366624 | −0,57 п. п. |
| PTQ W4A4 | 3,5705% | 3,965390 | −86,84 п. п. |
| **GDNSQ W4A4** | **59,3350%** | **1,401548** | **−31,07 п. п.** |
| GDNSQ W4A8 | 65,4129% | 1,110539 | −24,99 п. п. |
| GDNSQ W8A4 | 64,9768% | 1,102575 | −25,43 п. п. |

### MambaIRv2-Light ×2 на Set5

PSNR и SSIM измерены по каналу яркости на пяти полных изображениях. Для каждого варианта усреднены три прогона с начальными значениями генератора случайных чисел 0, 1 и 2. PTQ проверен в режиме W8A8, GDNSQ — в W4A4.

| Режим | PSNR | SSIM | Изменение PSNR к FP16 |
| --- | ---: | ---: | ---: |
| FP16 | 38,2690 дБ | 0,966183 | — |
| PTQ W8A8 | 38,2393 дБ | 0,966002 | −0,0297 дБ |
| **GDNSQ W4A4** | **36,4039 дБ** | **0,957583** | **−1,8651 дБ** |

### Опубликованные файлы

- **Итоговые метрики и аудит кодов.** [Отчёт Oxford-IIIT Pet](results/deit_pet_quantization_test.json) · [Отчёт Set5](results/mambair_x2_quantization_set5.json)
- **Ход обучения W4A4.** [График DeiT-Tiny](results/deit_gdnsq_bitwidth.png) · [История DeiT-Tiny](results/ts_gdnsq_pet_w4a4.json) · [График MambaIR](results/mambair_gdnsq_bitwidth.png) · [История MambaIR](results/ts_gdnsq_mambair_x2_w4a4.json)
- **Чувствительность к квантованию.** [Блоки DeiT-Tiny](results/deit_block_sensitivity.json) · [Остаточные группы MambaIR](results/mambair_group_sensitivity.json)

## Повторить оценку готовых моделей

Команды запускаются в PowerShell из корня репозитория. Для указанного окружения нужна видеокарта NVIDIA с поддержкой CUDA. Опубликованные прогоны выполнены на Windows с Python 3.13, PyTorch `2.12.0+cu126` и NVIDIA GeForce RTX 3060 Laptop GPU.

### Окружение

```powershell
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu126
& $python -m pip install -e '.[mambair,figures]' timm==1.0.31 numpy==2.5.4 pillow==13.0.0 einops==0.8.2 scikit-image==0.26.0
```

### Проверка DeiT-Tiny

При первом запуске загрузчик скачает Oxford-IIIT Pet в `data/`. Скрипт проверит все шесть чекпойнтов из таблицы. Новый отчёт появится в `artifacts/metadata/deit_pet_quantization_test.json` и будет содержать `top1` и `loss` для каждого режима. В JSON точность хранится как доля, а в таблице выше — в процентах. [Опубликованный отчёт Oxford-IIIT Pet](results/deit_pet_quantization_test.json)

```powershell
& $python scripts/evaluate_deit_pet_quantization.py
```

### Проверка MambaIRv2-Light

Для оценки нужны исходники архитектуры и пять пар Set5 ×2. Чекпойнты FP16, PTQ и GDNSQ уже входят в репозиторий. Если исходники MambaIR уже лежат в указанной папке на нужной ревизии, переходите к команде `fetch_mambair_x2_pilot.py`.

```powershell
New-Item -ItemType Directory -Force -Path mambal/softmax | Out-Null
git clone https://github.com/csguoh/MambaIR.git mambal/softmax/MambaIR
git -C mambal/softmax/MambaIR checkout --detach 33d7b3460c4665229334cc8de38c7f4c766ed3be
& $python scripts/fetch_mambair_x2_pilot.py --set5-only
& $python scripts/evaluate_mambair_quantization.py --ptq-checkpoint artifacts/checkpoints/ts_ptq_mambair_x2_fp16_w8a8.pt
```

Новый отчёт появится в `artifacts/metadata/mambair_x2_quantization_set5.json`. Сверьте `results.<режим>.psnr_mean_db`, `ssim_mean` и отдельные прогоны в `trials`. Для сопоставления с опубликованным запуском проверьте также поле `scan_backend`, в эталонном отчёте оно равно `torch`. [Опубликованный отчёт Set5](results/mambair_x2_quantization_set5.json)

## Пересобрать модели и повторить эксперименты

В полном протоколе приведены команды сборки FP16, калибровки PTQ, обучения всех опубликованных вариантов GDNSQ и повторного расчёта графиков и чувствительности. [Экспериментальный протокол](docs/gdnsq.md)

Код подготовки графов основан на [transformer-to-dnn](https://github.com/iceslice0/transformer-to-dnn). Описание метода приведено в [статье GDNSQ](https://arxiv.org/abs/2508.14004).
