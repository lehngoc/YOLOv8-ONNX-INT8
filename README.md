# YOLOv8n on CPU: ONNX export, INT8 quantization and real-time inference

Take a pretrained YOLOv8n detector from PyTorch to ONNX Runtime, quantize it to INT8, check what that costs in accuracy and
what it buys in speed, and run it live on a webcam. Everything runs on a laptop CPU; no GPU needed.

<p align="center"><img src="docs/demo_frame.jpg" alt="INT8 model detecting people, a couch, bottles and a TV in a COCO val2017 image" width="560"></p>

*INT8 model on a frame of the test video built from [COCO](https://cocodataset.org) val2017 images (here 000000013729;
COCO images are subject to the Flickr terms of use).*

## Results

Laptop CPU: Intel Core i5-1240P, pinned to 4 performance cores. ONNX Runtime 1.32, PyTorch 2.9.1 (CPU).
Accuracy on the first 500 images of COCO val2017 (by file name); speed on 100 of them.

| Model | File | mAP50-95 | mAP50 | Inference, 4 threads (median / p95) | Inference, 1 thread (median) |
|---|---|---|---|---|---|
| PyTorch FP32 | 6.5 MB* | 0.408 | 0.562 | 57.7 / 72.5 ms | 190.2 ms |
| ONNX Runtime FP32 | 12.9 MB | 0.403 | 0.558 | 36.0 / 63.6 ms | 150.0 ms |
| ONNX Runtime INT8, whole graph | 3.6 MB | **0.000** | 0.000 | not measured (broken) | – |
| **ONNX Runtime INT8, head decode kept in FP32** | **3.7 MB** | **0.387** | 0.545 | **22.2 / 25.2 ms** | **69.1 ms** |

\* The `.pt` file stores weights in FP16; the ONNX file stores FP32.

- **3.5× smaller** than the FP32 ONNX file and **1.6× faster** on 4 threads (2.2× on 1 thread), for **−0.016 mAP50-95**.
- End to end (letterbox + model + decode/NMS), INT8 takes **28.0 ms per image, 35.7 FPS** on 4 threads.
  Pre- and post-processing together take about 5 ms.
- Moving from PyTorch to ONNX Runtime alone is 1.6× faster (57.7 → 36.0 ms), before any quantization.
- **Webcam** (one live session, 640×480, 4 threads, the model toggled between FP32 and INT8 while running): model time
  median **26.4 ms INT8** (800 frames) vs **46.2 ms FP32** (484 frames). The whole loop ran at 19.1 FPS: capture, drawing
  and display run in the same thread as the model.

## What I found

**1. Quantizing the whole graph gives mAP 0.** YOLOv8's single output tensor concatenates box coordinates (0 to 640 pixels)
and class scores (0 to 1). In INT8 one tensor shares one scale, here 2.596: every score is smaller than one quantization step
and rounds to zero, so all 8,400 scores became the same value and nothing was detected. Keeping the 24 decode nodes of the
detect head (DFL, sigmoid, box arithmetic, final concat) in FP32 fixes it, while every convolution stays INT8.
See [03_quantize_int8.py](03_quantize_int8.py).

**2. Hybrid CPUs make timing unreliable unless you pin cores.** The i5-1240P has performance cores (logical CPUs 0–7) and
efficiency cores (8–15) that run the same loop about 2× slower. Unpinned, two identical runs differed by about 2.5× (ONNX FP32,
1 thread: 131 ms vs 320 ms), and in one run INT8 even looked slower than FP32. The final numbers are pinned to 4 performance
cores, warmed up, and taken as the median of 3 rounds in rotated model order. See [05_benchmark.py](05_benchmark.py).

**3. Calibration and evaluation data are kept apart.** INT8 calibration uses coco128 (from COCO *train*2017); accuracy is
measured on val2017 images, with the same preprocessing as inference.

## Scripts

| Script | What it does |
|---|---|
| [00_get_data.py](00_get_data.py) | Download YOLOv8n weights, coco128 (calibration) and 500 val2017 images with labels |
| [common.py](common.py) | Hand-written letterbox, output decoding (1×84×8400) and NMS, shared by every script |
| [01_predict.py](01_predict.py) | Run the PyTorch model on one image; check the hand-written pipeline against Ultralytics |
| [02_export_onnx.py](02_export_onnx.py) | Export to ONNX (opset 17, static 1×3×640×640) and check its output against PyTorch |
| [03_quantize_int8.py](03_quantize_int8.py) | Static INT8 post-training quantization (QDQ, per-channel, MinMax), whole graph and head-excluded |
| [04_evaluate_map.py](04_evaluate_map.py) | mAP of all four models with the same evaluator |
| [05_benchmark.py](05_benchmark.py) | Latency per stage: warmup, fixed threads, pinned cores, median and p95 over 3 rounds |
| [06_webcam.py](06_webcam.py) | Real-time detection from a webcam or video file; press `m` to switch FP32/INT8 |

## Run it

Python 3.11, Windows or Linux, CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install ultralytics onnx onnxslim onnxruntime opencv-python psutil
python 00_get_data.py          # about 100 MB
python 01_predict.py
python 02_export_onnx.py
python 03_quantize_int8.py
python 04_evaluate_map.py      # a few minutes on CPU
python 05_benchmark.py
python 06_webcam.py            # or: --source video.mp4
```

The scripts pin themselves to logical CPUs 0, 2, 4, 6, which are performance cores on an i5-1240P. On another CPU, change
`P_CORES` in `05_benchmark.py`, or pass `--no-pin` to `06_webcam.py`.

## Limitations

- Accuracy is measured on 500 of the 5,000 val2017 images, so mAP is higher than the official YOLOv8n figure on the full set.
- All numbers are from one laptop CPU. Edge boards (Raspberry Pi, Jetson, NPUs) need their own measurements.
- The webcam figures come from a single session with the model switched by hand, so the two models saw different frames.
- INT8 uses plain MinMax calibration; percentile or entropy calibration, or quantization-aware training, may recover more mAP.

## Next

- Run the same ONNX file with TensorRT (FP16 and INT8) on an NVIDIA GPU.
- Read the camera in a separate thread so capture no longer blocks the model.
- Profile ONNX Runtime per operator to see why INT8 gains less on 4 threads than on 1.
