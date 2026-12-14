# ДЗ-3: MobileNetV3 Small → ONNX → Triton

Модель: `timm/mobilenetv3_small_100.lamb_in1k`, revision `76b303ec28c466e9df37f4745dfb7aef20ab87ae`.  
Эмбеддинг **1024**, вход `[B, 3, 224, 224]`, без классификатора.

## Окружение

Python 3.11, `uv` (`pyproject.toml` / `uv.lock`). Triton `25.08-py3`, SDK `25.08-py3-sdk`, в образ — Pillow 11.3.0.

```bash
cd homework/03-triton-onnx
uv sync --python 3.11
uv run python export.py
docker compose up -d --build --wait
uv run python sanity_check.py
```

Основные пакеты: torch 2.10.0+cpu, torchvision 0.25.0+cpu, timm 1.0.32, onnx 1.23.2, onnxruntime 1.32.0, thop 0.1.1.post2209072238, tritonclient 2.75.0.

## 1. Экспорт

`export.py`: веса с HF (без `classifier.*`), `eval()`, `torch.onnx.export(..., dynamo=True)`, `PIXELS → EMBEDDING`, динамический батч.

| B | max abs error |
|---:|---:|
| 1 | 6.68e-06 |
| 4 | 1.03e-05 |

## 2. FLOP / Roofline

THOP при B=1, вход `[1,3,224,224]`: **5.55×10⁷** (MAC; ×2 ≈ 1.11×10⁸ FLOP), params **1.51×10⁶**. Считает свёртки/GEMM, BN и активации почти нет.

Формулы (FP32, 4 байта; чтение входов+весов, запись выхода):

- Conv: \(\mathrm{FLOP}=2 B H_\mathrm{out} W_\mathrm{out} C_\mathrm{out} C_\mathrm{in} K_h K_w\)
- байты: \(4(B C_\mathrm{in} H_\mathrm{in} W_\mathrm{in} + C_\mathrm{out} C_\mathrm{in} K_h K_w + B C_\mathrm{out} H_\mathrm{out} W_\mathrm{out})\)
- Depthwise: groups=\(C\), веса \(C K_h K_w\)

A10: 31.2 TFLOPS / 600 GB/s → порог **52 FLOP/байт**.

| Слой | B | FLOP | байт | FLOP/байт | A10 |
|---|---:|---:|---:|---:|---|
| Conv3×3 stem 3→16, 224→112 | 4 | 4.34e7 | 5.62e6 | 7.71 | память |
| Conv3×3 stem | 32 | 3.47e8 | 4.50e7 | 7.71 | память |
| Conv3×3 stem | 128 | 1.39e9 | 1.80e8 | 7.71 | память |
| Conv3×3 stem | 512 | 5.55e9 | 7.19e8 | 7.71 | память |
| DW 3×3 16→16, 112→56 | 4 | 3.61e6 | 4.02e6 | 0.90 | память |
| DW 3×3 | 32 | 2.89e7 | 3.21e7 | 0.90 | память |
| DW 3×3 | 128 | 1.16e8 | 1.28e8 | 0.90 | память |
| DW 3×3 | 512 | 4.62e8 | 5.14e8 | 0.90 | память |
| PW 1×1 16→72, 56×56 | 4 | 2.89e7 | 4.42e6 | 6.54 | память |
| PW 1×1 | 32 | 2.31e8 | 3.53e7 | 6.54 | память |
| PW 1×1 | 128 | 9.25e8 | 1.41e8 | 6.55 | память |
| PW 1×1 | 512 | 3.70e9 | 5.65e8 | 6.55 | память |
| Head 1×1 576→1024 | 4 | 4.72e6 | 2.39e6 | 1.98 | память |
| Head 1×1 | 32 | 3.78e7 | 2.56e6 | 14.72 | память |
| Head 1×1 | 128 | 1.51e8 | 3.18e6 | 47.51 | память |
| Head 1×1 | 512 | 6.04e8 | 5.64e6 | 107.16 | вычисления |

У stem/DW/PW интенсивность почти не растёт с B. У head (карта 1×1) при большом B веса амортизируются → compute-bound.

## 3. Triton

`image-processor` (JPEG base64 → PIXELS) → `embedder-onnx` (CPU) → ансамбль `IMAGE_B64 → EMBEDDING`.  
Sanity: shape `[1,1024]`, совпадение с локальным ORT.

## 4. Нагрузка

CPU, gRPC `localhost:8501`. CSV: `report/results.csv`.

```bash
docker run --rm --network host \
  -v "$PWD/inputs.json:/data/inputs.json:ro" -v "$PWD/report:/out" \
  nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble -i grpc -u localhost:8501 -b 1 \
  --input-data /data/inputs.json --concurrency-range 1:4:3 --percentile=95 -f /out/results.csv
```

| concurrency | obj/s | p95, ms |
|---:|---:|---:|
| 1 | 163.7 | 7.55 |
| 4 | 322.0 | 16.09 |

Throughput вырос ~в 2 раза, p95 тоже вырос: сервис отдаёт больше, но один клиент ждёт дольше.

## ИИ

Отчёт написан с помощью ИИ. Команды, экспорт, sanity и замеры проверены самостоятельно.
