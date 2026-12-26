"""Bài 1: chạy YOLOv8n (PyTorch) trên một ảnh và hiểu output của model.

Hai cách cho cùng một việc:
  A. Gọi Ultralytics: một dòng là xong, nhưng không thấy bên trong.
  B. Tự làm: letterbox -> tensor -> model -> output thô (1, 84, 8400) -> tự giải mã + NMS (common.py).
Nếu B cho cùng kết quả với A thì phần tiền/hậu xử lý tự viết là đúng; các bài sau (ONNX, INT8, webcam) đều dùng lại B.

Chạy:  python 01_predict.py [đường_dẫn_ảnh]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import Timer, describe, draw, postprocess, preprocess

HERE = Path(__file__).parent
IMG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "val500" / "images" / "000000000139.jpg"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    yolo = YOLO(str(HERE / "weights" / "yolov8n.pt"))
    names = yolo.names
    img = cv2.imread(str(IMG))
    print(f"Ảnh: {IMG.name}, kích thước {img.shape[1]}x{img.shape[0]}")

    # A. Ultralytics làm hết
    res = yolo.predict(img, imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]
    a = np.concatenate([res.boxes.xyxy.numpy(), res.boxes.conf.numpy()[:, None], res.boxes.cls.numpy()[:, None]], 1)
    print(f"\n[A] Ultralytics tìm thấy {len(a)} vật thể:")
    print("\n".join("    " + s for s in describe(a, names)))

    # B. Tự làm từng bước
    x, r, pad = preprocess(img)
    print(f"\n[B] Tensor đầu vào: shape {tuple(x.shape)}, kiểu {x.dtype}, giá trị {x.min():.2f}..{x.max():.2f}")
    print(f"    tỉ lệ thu nhỏ r={r:.3f}, độn viền (trái, trên)={pad}")
    net = yolo.model.float().eval()
    with torch.no_grad(), Timer() as t:
        out = net(torch.from_numpy(x))
    out = out[0] if isinstance(out, (list, tuple)) else out
    out = out.numpy()
    print(f"    Output thô: shape {out.shape}  (84 = 4 số box + 80 lớp; 8400 = 80*80 + 40*40 + 20*20 vị trí)")
    print(f"    Thời gian model PyTorch (lần chạy đầu, chưa khởi động): {t.ms:.0f} ms")
    b = postprocess(out, r, pad, img.shape)
    print(f"    Sau khi giải mã + NMS: {len(b)} vật thể")
    print("\n".join("    " + s for s in describe(b, names)))

    # So A và B: mỗi box của A phải có một box cùng lớp trong B, chồng lên nhau gần như hoàn toàn
    matched = sum(any(int(pa[5]) == int(pb[5]) and iou(pa, pb) > 0.9 for pb in b) for pa in a)
    print(f"\nSo sánh: {matched}/{len(a)} box của Ultralytics khớp với cách tự làm (cùng lớp, IoU > 0.9)")

    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / f"01_{IMG.stem}.jpg"), draw(img, b, names))
    print(f"Đã lưu ảnh có box: outputs/01_{IMG.stem}.jpg")


if __name__ == "__main__":
    main()
