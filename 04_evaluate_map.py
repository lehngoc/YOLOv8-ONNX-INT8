"""Bài 4: chấm mAP cho mọi phiên bản model bằng CÙNG một cách, trên CÙNG 500 ảnh COCO val2017.

mAP (mean Average Precision) là thước đo chuẩn của object detection:
  - mAP50     : box dự đoán được tính là đúng nếu chồng với box thật từ 50% trở lên (IoU >= 0.5)
  - mAP50-95  : trung bình mAP ở 10 ngưỡng IoU 0.50, 0.55, ..., 0.95 (khắt khe hơn, đây là số COCO hay báo cáo)
Dùng hàm val() của Ultralytics cho cả 4 file, nên khác biệt chỉ đến từ model, không đến từ cách chấm.

Chạy:  python 04_evaluate_map.py
"""
import json
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent
W = HERE / "weights"
DATA = HERE / "data" / "val500.yaml"
MODELS = {
    "PyTorch FP32 (.pt)": W / "yolov8n.pt",
    "ONNX FP32": W / "yolov8n.onnx",
    "ONNX INT8, toàn bộ": W / "yolov8n_int8_all.onnx",
    "ONNX INT8, chừa head": W / "yolov8n_int8_nohead.onnx",
}


def main():
    rows = []
    for label, path in MODELS.items():
        m = YOLO(str(path), task="detect")
        r = m.val(data=str(DATA), imgsz=640, batch=1, device="cpu", plots=False, verbose=False,
                  project=str(HERE / "runs"), name="val", exist_ok=True)
        rows.append(dict(model=label, file=path.name, size_mb=round(path.stat().st_size / 1e6, 1),
                         map50_95=round(float(r.box.map), 4), map50=round(float(r.box.map50), 4)))
        print(f"{label:<24} mAP50-95 {r.box.map:.4f}   mAP50 {r.box.map50:.4f}")

    base = rows[1]["map50_95"]
    print(f"\n{'Model':<24} {'File':>7} {'mAP50-95':>9} {'mAP50':>7} {'so với ONNX FP32':>17}")
    for r in rows:
        print(f"{r['model']:<24} {r['size_mb']:>5} MB {r['map50_95']:>9.4f} {r['map50']:>7.4f} {r['map50_95'] - base:>+17.4f}")
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    (out / "04_map.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nĐã lưu outputs/04_map.json")


if __name__ == "__main__":
    main()
