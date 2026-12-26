"""Bước 0: tải model và dữ liệu (chạy một lần).

  weights/yolov8n.pt           model YOLOv8n đã train sẵn trên COCO (80 lớp), 6,5 MB
  data/coco128/                128 ảnh của COCO train2017: CHỈ dùng để calibrate INT8
  data/val500/images, labels   500 ảnh đầu tiên (theo tên file) của COCO val2017 + nhãn: dùng để chấm mAP

Ảnh calibrate (train) và ảnh chấm (val) tách riêng, để số mAP không bị thổi phồng.
Chạy:  python 00_get_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ASSETS = "https://github.com/ultralytics/assets/releases/download"
N_VAL = 500


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    w = HERE / "weights" / "yolov8n.pt"
    if not w.exists():
        w.parent.mkdir(parents=True, exist_ok=True)
        w.write_bytes(fetch(f"{ASSETS}/v8.3.0/yolov8n.pt"))
    print("model:", w, f"{w.stat().st_size / 1e6:.1f} MB")

    data = HERE / "data"
    if not (data / "coco128").exists():
        zipfile.ZipFile(io.BytesIO(fetch(f"{ASSETS}/v0.0.0/coco128.zip"))).extractall(data)
    print("calib:", len(list((data / "coco128" / "images" / "train2017").glob("*.jpg"))), "ảnh coco128")

    val = data / "val500"
    img_dir, lab_dir = val / "images", val / "labels"
    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < N_VAL:
        z = zipfile.ZipFile(io.BytesIO(fetch(f"{ASSETS}/v0.0.0/coco2017labels.zip")))
        names = sorted(Path(p).name for p in z.read("coco/val2017.txt").decode().split())[:N_VAL]
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names, 1):
            lab = f"coco/labels/val2017/{Path(name).stem}.txt"
            if lab in z.namelist():                     # ảnh không có vật thể nào thì không có file nhãn
                (lab_dir / Path(lab).name).write_bytes(z.read(lab))
            dst = img_dir / name
            if not dst.exists():
                dst.write_bytes(fetch(f"http://images.cocodataset.org/val2017/{name}"))
            if i % 100 == 0:
                print(f"  {i}/{N_VAL} ảnh val")
    n_lab = len(list(lab_dir.glob("*.txt")))
    print("val:", len(list(img_dir.glob("*.jpg"))), "ảnh,", n_lab, "file nhãn")

    # file cấu hình dữ liệu cho Ultralytics: 80 tên lớp COCO lấy từ chính model
    from ultralytics import YOLO
    names = YOLO(str(w)).names
    yaml = [f"path: {val.resolve().as_posix()}", "train: images", "val: images", "names:"]
    yaml += [f"  {k}: {v}" for k, v in names.items()]
    (data / "val500.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print("đã ghi data/val500.yaml")


if __name__ == "__main__":
    main()
