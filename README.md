# Квантование DeiT-Tiny и MambaIRv2-Light методом GDNSQ

Курсовой проект по квантованию подготовленных нейросетей. Для классификации использован DeiT-Tiny на Oxford-IIIT Pet, для сверхразрешения — MambaIRv2-Light ×2 на DIV2K и Set5. Обе модели собраны из исходных весов, затем из их FP16-чекпойнтов получены варианты PTQ и GDNSQ.

GDNSQ обучает диапазоны и шаг квантования весов и активаций. В режиме W4A4 проверенные коды укладываются в 0–15. Результаты относятся к имитации квантования в PyTorch. У MambaIR `selective scan` и вычисления внутри переписанного LayerNorm выполняются в FP32.

## Результаты

**DeiT-Tiny** — Top-1 по 3 669 изображениям официального теста Oxford-IIIT Pet.

| Режим | Top-1 | Разница к FP16 |
| --- | ---: | ---: |
| FP16 | 90,4061% | — |
| PTQ W8A8 | 89,8337% | −0,57 п. п. |
| PTQ W4A4 | 3,5705% | −86,84 п. п. |
| **GDNSQ W4A4** | **59,3350%** | **−31,07 п. п.** |
| GDNSQ W4A8 | 65,4129% | −24,99 п. п. |
| GDNSQ W8A4 | 64,9768% | −25,43 п. п. |

**MambaIRv2-Light ×2** — PSNR и SSIM по Y-каналу на пяти полных изображениях Set5, среднее по трём seed. Для GDNSQ использовано 12 исходных пар DIV2K для калибровки и обучения и 4 пары для валидации.

| Режим | PSNR | SSIM | Разница PSNR к FP16 |
| --- | ---: | ---: | ---: |
| FP16 | 38,2690 дБ | 0,966183 | — |
| PTQ W8A8 | 38,2393 дБ | 0,966002 | −0,0297 дБ |
| **GDNSQ W4A4** | **36,4039 дБ** | **0,957583** | **−1,8651 дБ** |

- **Метрики и аудит кодов** — [Oxford-IIIT Pet](results/deit_pet_quantization_test.json) и [Set5](results/mambair_x2_quantization_set5.json).
- **Изменение разрядности при обучении** — графики [DeiT-Tiny](results/deit_gdnsq_bitwidth.png) и [MambaIR](results/mambair_gdnsq_bitwidth.png), а также [истории обучения](results/).
- **Чувствительность к квантованию** — [блоки DeiT-Tiny](results/deit_block_sensitivity.json) и [остаточные группы MambaIR](results/mambair_group_sensitivity.json).
- **Готовые веса** — [чекпойнты всех строк таблиц и исходный DeiT-Tiny](artifacts/checkpoints/).

## Повторить оценку готовых моделей

Команды рассчитаны на PowerShell в корне клона. Эксперименты проверены на Windows с Python 3.13, PyTorch `2.12.0+cu126` и NVIDIA RTX 3060 Laptop GPU.

```powershell
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu126
& $python -m pip install -e '.[mambair,figures]' timm==1.0.31 numpy==2.5.4 pillow==13.0.0 einops==0.8.2 scikit-image==0.26.0
```

Для **DeiT-Tiny** загрузчик автоматически скачает Oxford-IIIT Pet в `data/` при первом запуске.

```powershell
& $python scripts/evaluate_deit_pet_quantization.py
```

Для **MambaIR** нужны исходники архитектуры и пары Set5 ×2. Готовые веса загружаются из этого репозитория.

```powershell
New-Item -ItemType Directory -Force -Path mambal/softmax | Out-Null
git clone https://github.com/csguoh/MambaIR.git mambal/softmax/MambaIR
git -C mambal/softmax/MambaIR checkout 33d7b3460c4665229334cc8de38c7f4c766ed3be
& $python scripts/fetch_mambair_x2_pilot.py --set5-only
& $python scripts/evaluate_mambair_quantization.py --ptq-checkpoint artifacts/checkpoints/ts_ptq_mambair_x2_fp16_w8a8.pt
```

Новые отчёты оценки записываются в `artifacts/metadata/`. Опубликованные отчёты находятся в `results/`.

## Пересобрать и дообучить модели

[Экспериментальный протокол](docs/gdnsq.md) содержит команды подготовки FP16, калибровки PTQ, обучения GDNSQ и повторного построения графиков. Конфигурации находятся в [`configs/`](configs/), реализация — в [`src/transformer_surgery/`](src/transformer_surgery/).

Код подготовки графов основан на [transformer-to-dnn](https://github.com/iceslice0/transformer-to-dnn). Метод описан в [статье GDNSQ](https://arxiv.org/abs/2508.14004).
