"""Bài 2: export YOLOv8n từ PyTorch sang ONNX, rồi kiểm tra ONNX cho ra ĐÚNG kết quả như PyTorch.

ONNX là một định dạng file mô tả model dưới dạng đồ thị các phép tính (Conv, Mul, Concat...), không phụ thuộc PyTorch.
Từ một file .onnx có thể chạy bằng ONNX Runtime (CPU), chuyển sang TensorRT (GPU NVIDIA, Jetson), hoặc
compiler của Hailo / DeepX. Vì thế export ONNX gần như luôn là bước đầu tiên khi đưa model lên máy nhúng.

Quy tắc: export xong phải so output với PyTorch trên CÙNG một tensor. Lệch nhiều là export sai, làm tiếp vô ích.
Chạy:  python 02_export_onnx.py
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from common import describe, postprocess, preprocess

HERE = Path(__file__).parent
PT = HERE / "weights" / "yolov8n.pt"
ONNX = HERE / "weights" / "yolov8n.onnx"
OPSET = 17      # phiên bản bộ phép tính ONNX; ghi cố định để lần export nào cũng như nhau
IMG = HERE / "data" / "val500" / "images" / "000000000139.jpg"


def main():
    yolo = YOLO(str(PT))
    if not ONNX.exists():
        # dynamic=False: kích thước vào cố định 1x3x640x640 (máy nhúng thường cần vậy)
        # simplify=True : dùng onnxslim gộp/bỏ bớt phép tính thừa
        path = yolo.export(format="onnx", imgsz=640, opset=OPSET, dynamic=False, simplify=True)
        print("Đã export:", path)

    # 1. Xem bên trong file ONNX
    m = onnx.load(str(ONNX))
    onnx.checker.check_model(m)
    inp, outp = m.graph.input[0], m.graph.output[0]
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    ops = Counter(n.op_type for n in m.graph.node)
    print(f"\nFile: {ONNX.name}  {ONNX.stat().st_size / 1e6:.1f} MB  (file .pt: {PT.stat().st_size / 1e6:.1f} MB)")
    print(f"Opset {m.opset_import[0].version}; đầu vào '{inp.name}' {dims(inp)}; đầu ra '{outp.name}' {dims(outp)}")
    print(f"{len(m.graph.node)} phép tính. Nhiều nhất: " + ", ".join(f"{k} {v}" for k, v in ops.most_common(6)))
    head = [n for n in m.graph.node if n.name.startswith("/model.22/")]
    print(f"Phần đầu ra (detect head, tên bắt đầu bằng /model.22/): {len(head)} phép tính; vài phép cuối cùng:")
    for n in head[-6:]:
        print(f"    {n.op_type:<8} {n.name}")

    # 2. Chạy cùng một tensor qua PyTorch và ONNX Runtime
    img = cv2.imread(str(IMG))
    x, r, pad = preprocess(img)
    net = yolo.model.float().eval()
    with torch.no_grad():
        y_pt = net(torch.from_numpy(x))
    y_pt = (y_pt[0] if isinstance(y_pt, (list, tuple)) else y_pt).numpy()

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    y_ox = sess.run(None, {sess.get_inputs()[0].name: x})[0]

    diff = np.abs(y_pt - y_ox)
    print(f"\nSo output thô PyTorch và ONNX ({y_ox.shape}):")
    print(f"    lệch lớn nhất {diff.max():.5f}, lệch trung bình {diff.mean():.7f}")
    print(f"    riêng phần điểm số lớp (0..1): lệch lớn nhất {diff[:, 4:].max():.7f}")
    d_pt = postprocess(y_pt, r, pad, img.shape)
    d_ox = postprocess(y_ox, r, pad, img.shape)
    same = len(d_pt) == len(d_ox) and np.allclose(d_pt, d_ox, atol=0.5)
    print(f"    sau NMS: PyTorch {len(d_pt)} box, ONNX {len(d_ox)} box -> {'GIỐNG NHAU' if same else 'KHÁC NHAU, cần xem lại'}")
    print("\n".join("    " + s for s in describe(d_ox, yolo.names)))


if __name__ == "__main__":
    main()
