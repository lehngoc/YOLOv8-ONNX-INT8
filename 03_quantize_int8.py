"""Bài 3: lượng tử hóa (quantize) model ONNX từ FP32 xuống INT8 bằng ONNX Runtime.

Ý tưởng: mỗi số thực x được lưu bằng một số nguyên 8 bit q theo công thức
    x ≈ scale * (q - zero_point)
Một tensor dùng CHUNG một cặp (scale, zero_point). INT8 có 256 mức, nên scale = (max - min) / 255.
Lợi ích: nhẹ hơn khoảng 4 lần, và chạy nhanh hơn trên phần cứng có lệnh tính INT8 (NPU, Jetson, nhiều CPU).

Đây là Post-Training Quantization (PTQ) dạng STATIC:
  - không train lại;
  - cho model chạy qua vài trăm ảnh "calibration" để đo min/max của từng tensor, từ đó tính scale.
Ảnh calibration là coco128 (ảnh train); ảnh chấm mAP là val500. Hai bộ tách riêng.

Làm 2 phiên bản để so sánh:
  int8_all    : quantize TẤT CẢ các phép tính, kể cả phần giải mã box ở cuối (detect head)
  int8_nohead : giữ phần giải mã của head ở FP32; các lớp Conv (gần như toàn bộ khối lượng tính toán) vẫn INT8
Chạy:  python 03_quantize_int8.py
"""
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import describe, postprocess, preprocess

HERE = Path(__file__).parent
W = HERE / "weights"
FP32 = W / "yolov8n.onnx"
PREP = W / "yolov8n_prep.onnx"
CALIB_DIR = HERE / "data" / "coco128" / "images" / "train2017"
IMG = HERE / "data" / "val500" / "images" / "000000000139.jpg"
NAMES = {}


class CocoCalib(CalibrationDataReader):
    """Đưa từng ảnh calibration vào model, tiền xử lý Y HỆT lúc chạy thật (letterbox, /255, RGB)."""

    def __init__(self, input_name, files):
        self.input_name, self.files, self.i = input_name, files, 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        x, _, _ = preprocess(cv2.imread(str(self.files[self.i])))
        self.i += 1
        return {self.input_name: x}


def head_decode_nodes(model):
    """Các phép tính của detect head (/model.22/) KHÔNG nằm trong 2 nhánh Conv cv2 (box) và cv3 (lớp):
    tức là phần DFL, Sigmoid, cộng trừ tọa độ và các Concat cuối cùng."""
    return [n.name for n in model.graph.node
            if n.name.startswith("/model.22/") and "/cv2." not in n.name and "/cv3." not in n.name]


def output_scale(path):
    """Scale INT8 của tensor đầu ra cuối cùng (nếu nó bị quantize)."""
    m = onnx.load(str(path))
    inits = {i.name: onnx.numpy_helper.to_array(i) for i in m.graph.initializer}
    final = next(n for n in m.graph.node if "output0" in n.output or any(o.startswith("output0") for o in n.output))
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] in final.output:
            return float(inits[n.input[1]]), int(inits[n.input[2]])
    return None


def check(path, label):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    img = cv2.imread(str(IMG))
    x, r, pad = preprocess(img)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    d = postprocess(y, r, pad, img.shape)
    scores = y[0, 4:]
    print(f"\n[{label}] {path.name}: {path.stat().st_size / 1e6:.1f} MB")
    print(f"    điểm số lớp cao nhất trong cả 8400 vị trí: {scores.max():.3f}; "
          f"số giá trị điểm số khác nhau: {len(np.unique(scores))}")
    print(f"    tìm thấy {len(d)} vật thể")
    for s in describe(d, NAMES)[:6]:
        print("    " + s)


def main():
    global NAMES
    import ast
    meta = {p.key: p.value for p in onnx.load(str(FP32)).metadata_props}      # Ultralytics ghi tên 80 lớp vào file ONNX
    NAMES = ast.literal_eval(meta["names"])

    # Bước chuẩn bị ONNX Runtime khuyên làm trước khi quantize: suy luận shape, gộp các phép tính đơn giản
    if not PREP.exists():
        quant_pre_process(str(FP32), str(PREP))
    prep = onnx.load(str(PREP))
    files = sorted(CALIB_DIR.glob("*.jpg"))
    exclude = head_decode_nodes(prep)
    print(f"Ảnh calibration: {len(files)} ảnh coco128. Phần giải mã của head: {len(exclude)} phép tính")

    common = dict(quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                  activation_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax)
    variants = {"int8_all": [], "int8_nohead": exclude}
    for name, nodes in variants.items():
        out = W / f"yolov8n_{name}.onnx"
        if not out.exists():
            print(f"Đang quantize {name} (chạy model qua {len(files)} ảnh để đo min/max)...")
            quantize_static(str(PREP), str(out), CocoCalib(prep.graph.input[0].name, files),
                            nodes_to_exclude=nodes, **common)
            # giữ lại metadata (tên lớp, stride) để Ultralytics đọc được file này ở bài 4
            q = onnx.load(str(out))
            if not q.metadata_props:
                q.metadata_props.extend(onnx.load(str(FP32)).metadata_props)
                onnx.save(q, str(out))

    check(FP32, "FP32")
    for name in variants:
        path = W / f"yolov8n_{name}.onnx"
        check(path, name)
        sc = output_scale(path)
        if sc:
            print(f"    tensor đầu ra bị quantize: scale={sc[0]:.3f}, zero_point={sc[1]}  "
                  f"-> mỗi bước lượng tử = {sc[0]:.3f}, lớn hơn cả khoảng điểm số 0..1")
        else:
            print("    tensor đầu ra KHÔNG bị quantize (giữ FP32)")


if __name__ == "__main__":
    main()
