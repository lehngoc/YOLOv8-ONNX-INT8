"""Những phần dùng chung cho mọi bài: tiền xử lý (letterbox), hậu xử lý (giải mã output + NMS), vẽ box, đo thời gian.

Tự viết thay vì gọi Ultralytics, để hiểu ảnh đi vào model ra sao và output được giải mã thế nào.
Khi đưa model lên máy nhúng (ONNX Runtime, TensorRT, Hailo...) không còn Ultralytics, phải tự làm đúng các bước này.
"""
import time

import cv2
import numpy as np

IMG_SIZE = 640          # model nhận ảnh vuông 640x640
PAD_VALUE = 114         # màu xám Ultralytics dùng để độn viền


def letterbox(img, size=IMG_SIZE):
    """Thu nhỏ ảnh giữ nguyên tỉ lệ, rồi độn viền xám cho đủ size x size.
    -> (ảnh đã độn, tỉ lệ thu nhỏ r, (độn trái dw, độn trên dh))  để sau này đổi box về ảnh gốc."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return out, r, (left, top)


def to_input(img_lb):
    """Ảnh BGR uint8 (H, W, 3) -> tensor float32 (1, 3, H, W) giá trị 0..1, thứ tự kênh RGB."""
    x = img_lb[:, :, ::-1].transpose(2, 0, 1)          # BGR -> RGB, HWC -> CHW
    x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
    return x[None]                                      # thêm chiều batch


def preprocess(img, size=IMG_SIZE):
    lb, r, pad = letterbox(img, size)
    return to_input(lb), r, pad


def postprocess(out, r, pad, orig_shape, conf=0.25, iou=0.45, max_det=300):
    """Giải mã output thô của YOLOv8: (1, 84, 8400).
      84   = 4 số của box (cx, cy, w, h, tính theo pixel ảnh 640) + 80 điểm số cho 80 lớp
      8400 = số vị trí dự đoán = 80*80 + 40*40 + 20*20 (3 lưới ở stride 8, 16, 32)
    -> mảng (N, 6): x1, y1, x2, y2 (pixel ảnh gốc), độ tin cậy, mã lớp."""
    p = np.asarray(out)[0].T                            # (8400, 84)
    scores = p[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(p)), cls]
    keep = best > conf
    p, cls, best = p[keep], cls[keep], best[keep]
    if len(p) == 0:
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], 1)            # dạng x, y, w, h cho NMS của OpenCV
    # NMS theo từng lớp: trong cùng một lớp, bỏ các box chồng lên nhau quá nhiều (IoU > iou), giữ box điểm cao nhất
    idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best.tolist(), cls.tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)[:max_det]
    b = boxes[idx]
    xyxy = np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], 1)
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / r                # bỏ phần độn, phóng về kích thước ảnh gốc
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / r
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, orig_shape[1])
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, orig_shape[0])
    return np.concatenate([xyxy, best[idx, None], cls[idx, None]], 1).astype(np.float32)


def draw(img, dets, names):
    out = img.copy()
    for x1, y1, x2, y2, s, c in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, (0, 200, 0), 2)
        cv2.putText(out, f"{names[int(c)]} {s:.2f}", (p1[0], max(p1[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    return out


def describe(dets, names):
    return [f"{names[int(c)]:<12} {s:.2f}  box=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})" for x1, y1, x2, y2, s, c in dets]


class Timer:
    """Đo thời gian một đoạn code, đơn vị mili giây:  with Timer() as t: ...  rồi đọc t.ms"""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000
