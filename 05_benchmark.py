"""Bài 5: đo tốc độ cho cẩn thận, để con số đưa vào CV là con số thật.

Những lỗi đo hay gặp và cách tránh trong bài này:
  1. Lần chạy đầu luôn chậm (cấp phát bộ nhớ, tối ưu đồ thị, cache CPU còn lạnh)  -> chạy khởi động (warmup) trước, bỏ không tính.
  2. Số luồng CPU thay đổi thì tốc độ đổi theo                                  -> cố định số luồng cho cả PyTorch và ONNX Runtime.
  3. Lấy trung bình dễ bị vài lần chạy giật lag kéo lệch                         -> báo median (lần chạy "điển hình")
                                                                                   và p95 (95% số lần nhanh hơn mức này, tức độ trễ lúc tệ).
  4. Chỉ đo model mà quên các bước xung quanh                                  -> tách riêng: tiền xử lý, model, hậu xử lý (giải mã + NMS).
  5. CPU Intel đời 12 có 2 loại nhân: P-core (nhanh) và E-core (chậm gấp ~2 lần). Windows tự xếp luồng vào nhân nào
     cũng được, nên hai lần đo có thể lệch gấp đôi                               -> ghim chương trình vào 4 P-core (luồng logic 0, 2, 4, 6).
  6. Một lần đo có thể trúng lúc máy bận                                        -> đo 3 vòng, mỗi vòng đổi thứ tự model, báo median của
                                                                                   các vòng và khoảng dao động giữa các vòng.
Cùng 100 ảnh val, cùng code tiền/hậu xử lý (common.py) cho cả 3 model.

Chạy:  python 05_benchmark.py        (cắm sạc, đóng bớt app nặng để số ổn định)
"""
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from common import Timer, postprocess, preprocess

HERE = Path(__file__).parent
W = HERE / "weights"
IMGS = sorted((HERE / "data" / "val500" / "images").glob("*.jpg"))[:100]
WARMUP = 20
THREADS = [1, 4]
ROUNDS = 3
P_CORES = [0, 2, 4, 6]      # trên i5-1240P: luồng logic 0-7 là P-core (mỗi nhân 2 luồng), 8-15 là E-core


def torch_runner(threads):
    torch.set_num_threads(threads)
    net = YOLO(str(W / "yolov8n.pt")).model.float().eval()

    def run(x):
        with torch.inference_mode():
            y = net(torch.from_numpy(x))
        return (y[0] if isinstance(y, (list, tuple)) else y).numpy()
    return run


def ort_runner(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads          # số luồng dùng bên trong một phép tính (ví dụ một lớp Conv)
    so.inter_op_num_threads = 1                # không chạy song song nhiều phép tính cùng lúc
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda x: sess.run(None, {name: x})[0]


def stats(ms):
    a = np.array(ms)
    return dict(median=round(float(np.median(a)), 1), p95=round(float(np.percentile(a, 95)), 1))


def bench(run, images):
    for img in images[:WARMUP]:                                   # khởi động, không tính
        run(preprocess(img)[0])
    pre, inf, post, total = [], [], [], []
    for img in images:
        with Timer() as t0:
            with Timer() as t:
                x, r, pad = preprocess(img)
            pre.append(t.ms)
            with Timer() as t:
                y = run(x)
            inf.append(t.ms)
            with Timer() as t:
                postprocess(y, r, pad, img.shape)
            post.append(t.ms)
        total.append(t0.ms)
    return dict(preprocess=stats(pre), inference=stats(inf), postprocess=stats(post), total=stats(total))


def combine(runs):
    """Gộp các vòng: lấy median (và p95) của từng vòng rồi lấy median giữa các vòng; ghi thêm min-max để thấy độ dao động."""
    out = {}
    for stage in runs[0]:
        med = [r[stage]["median"] for r in runs]
        p95 = [r[stage]["p95"] for r in runs]
        out[stage] = dict(median=round(float(np.median(med)), 1), p95=round(float(np.median(p95)), 1),
                          median_min=min(med), median_max=max(med))
    return out


def main():
    import psutil
    psutil.Process().cpu_affinity(P_CORES)
    images = [cv2.imread(str(p)) for p in IMGS]
    models = {
        "PyTorch FP32": (lambda th: torch_runner(th), W / "yolov8n.pt"),
        "ONNX FP32": (lambda th: ort_runner(W / "yolov8n.onnx", th), W / "yolov8n.onnx"),
        "ONNX INT8 (chừa head)": (lambda th: ort_runner(W / "yolov8n_int8_nohead.onnx", th), W / "yolov8n_int8_nohead.onnx"),
    }
    env = dict(cpu=platform.processor(), python=platform.python_version(), torch=torch.__version__,
               onnxruntime=ort.__version__, images=len(images), warmup=WARMUP, rounds=ROUNDS, cpu_affinity=P_CORES)
    print(f"CPU: {env['cpu']} | onnxruntime {env['onnxruntime']} | torch {env['torch']} | {len(images)} ảnh, "
          f"warmup {WARMUP}, {ROUNDS} vòng, ghim vào luồng logic {P_CORES} (P-core)\n")

    raw = {(label, th): [] for label in models for th in THREADS}
    order = list(models)
    for rnd in range(ROUNDS):
        print(f"vòng {rnd + 1}/{ROUNDS}: " + " -> ".join(order))
        for th in THREADS:
            for label in order:
                raw[(label, th)].append(bench(models[label][0](th), images))
        order = order[1:] + order[:1]                           # vòng sau đổi thứ tự model

    results = []
    for th in THREADS:
        print(f"\n=== {th} luồng ===")
        print(f"{'Model':<22} {'tiền xử lý':>11} {'model: median / p95':>20} {'(dao động)':>14} {'hậu xử lý':>10} {'tổng':>8} {'FPS':>6}")
        for label, (_, path) in models.items():
            r = combine(raw[(label, th)])
            fps = 1000 / r["total"]["median"]
            results.append(dict(model=label, threads=th, size_mb=round(path.stat().st_size / 1e6, 1), fps=round(fps, 1), **r))
            inf = r["inference"]
            print(f"{label:<22} {r['preprocess']['median']:>8.1f} ms {inf['median']:>9.1f} / {inf['p95']:<7.1f} ms "
                  f"({inf['median_min']:.0f}-{inf['median_max']:.0f}) {r['postprocess']['median']:>7.1f} ms "
                  f"{r['total']['median']:>5.1f} ms {fps:>6.1f}")
        print("(dao động = median thấp nhất - cao nhất giữa các vòng)")
    print()

    for th in THREADS:
        fp = next(r for r in results if r["model"] == "ONNX FP32" and r["threads"] == th)["inference"]["median"]
        q = next(r for r in results if r["model"].startswith("ONNX INT8") and r["threads"] == th)["inference"]["median"]
        print(f"{th} luồng: model INT8 nhanh gấp {fp / q:.2f} lần ONNX FP32 (so median thời gian model)")

    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    (out / "05_benchmark.json").write_text(json.dumps(dict(env=env, results=results), ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã lưu outputs/05_benchmark.json")


if __name__ == "__main__":
    main()
