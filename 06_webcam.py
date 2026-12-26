"""Bài 6: chạy model real-time trên webcam (hoặc một file video), giống cách một robot nhìn qua camera.

Mỗi vòng lặp: đọc 1 frame -> tiền xử lý -> model -> hậu xử lý -> vẽ box -> hiện lên màn hình.
Trên màn hình có:
  - "model": thời gian riêng phần model (ms), đây mới là con số so sánh FP32 và INT8
  - "FPS"  : số frame xử lý được mỗi giây của cả vòng lặp. Webcam thường chỉ cho tối đa 30 frame/giây,
             nên FPS không vượt quá 30 dù model nhanh cỡ nào. Vì vậy khi báo cáo, dùng ms của model.
Phím tắt: m = đổi qua lại FP32 / INT8,  q hoặc Esc = thoát.

Chạy:
  python 06_webcam.py                        webcam số 0, model INT8
  python 06_webcam.py --source video.mp4     chạy trên file video
  python 06_webcam.py --save outputs\\demo.mp4  ghi lại video kết quả
"""
import argparse
import ast
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from common import draw, postprocess, preprocess

HERE = Path(__file__).parent
W = HERE / "weights"
MODELS = {"INT8": W / "yolov8n_int8_nohead.onnx", "FP32": W / "yolov8n.onnx"}


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def open_source(src):
    if src.isdigit():                                          # số -> webcam; trên Windows dùng DirectShow mở nhanh hơn
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {src}")
    return cap


def overlay(frame, lines):
    for i, text in enumerate(lines):
        y = 22 + i * 22
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="số webcam (0, 1...) hoặc đường dẫn file video")
    ap.add_argument("--model", default="INT8", choices=list(MODELS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--save", default="", help="ghi video kết quả ra file .mp4")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ (để chạy thử tự động)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-pin", action="store_true", help="không ghim vào P-core (xem bài 5: Windows có thể xếp vào E-core chậm)")
    a = ap.parse_args()
    if not a.no_pin:
        import psutil
        psutil.Process().cpu_affinity([0, 2, 4, 6])            # i5-1240P: luồng logic 0-7 là P-core

    meta = {p.key: p.value for p in onnx.load(str(MODELS["FP32"])).metadata_props}
    names = ast.literal_eval(meta["names"])
    sessions = {k: session(p, a.threads) for k, p in MODELS.items()}
    current = a.model
    cap = open_source(a.source)
    cam_fps = cap.get(cv2.CAP_PROP_FPS)
    writer = None
    stats = {k: [] for k in MODELS}                             # thời gian model (ms) theo từng loại
    loop_ms, n, t_prev = [], 0, time.perf_counter()
    ema_fps = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sess = sessions[current]
        x, r, pad = preprocess(frame)
        t0 = time.perf_counter()
        y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        model_ms = (time.perf_counter() - t0) * 1000
        dets = postprocess(y, r, pad, frame.shape, conf=a.conf)
        out = draw(frame, dets, names)

        now = time.perf_counter()
        dt = now - t_prev
        t_prev = now
        fps = 1 / dt if dt > 0 else 0
        ema_fps = fps if ema_fps is None else 0.9 * ema_fps + 0.1 * fps     # làm mượt để số trên màn hình đỡ nhảy
        if n >= 10:                                              # bỏ 10 frame đầu (khởi động)
            stats[current].append(model_ms)
            loop_ms.append(dt * 1000)
        overlay(out, [f"{current}  model {model_ms:.0f} ms  |  FPS {ema_fps:.1f}",
                      f"{len(dets)} vat the  |  m: doi FP32/INT8  q: thoat"])

        if a.save:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), cam_fps if cam_fps > 0 else 20, (w, h))
            writer.write(out)
        if not a.no_show:
            cv2.imshow("YOLOv8n ONNX Runtime", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                current = "FP32" if current == "INT8" else "INT8"
        n += 1
        if a.max_frames and n >= a.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    if not a.no_show:
        cv2.destroyAllWindows()
    print(f"Nguồn: {a.source} (camera/video báo {cam_fps:.0f} frame/giây), {n} frame, {a.threads} luồng")
    for k, v in stats.items():
        if v:
            print(f"  {k}: model median {np.median(v):.1f} ms, p95 {np.percentile(v, 95):.1f} ms ({len(v)} frame)")
    if loop_ms:
        print(f"  cả vòng lặp: median {np.median(loop_ms):.1f} ms -> {1000 / np.median(loop_ms):.1f} FPS")
    if a.save:
        print(f"  đã ghi video: {a.save}")


if __name__ == "__main__":
    main()
