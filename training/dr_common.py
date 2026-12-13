"""dr_common.py — ส่วนที่ train_v2.py, eval_test.py และ export_onnx_v2.py ใช้ร่วมกัน
ต้องอยู่โฟลเดอร์เดียวกับสคริปต์อื่น (โฟลเดอร์ training)
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

CLASSES = ["0_no_dr", "1_mild_npdr", "2_moderate_npdr", "3_severe_npdr", "4_pdr"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EXTS = {".png", ".jpg", ".jpeg"}


def build_model(num_classes=5, pretrained=True):
    """EfficientNet-B0 ของ torchvision เปลี่ยนชั้นสุดท้ายเป็น 5 คลาส"""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.efficientnet_b0(weights=weights)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def eval_transform(size):
    # ต้องตรงกับ core.js: ย่อแบบ bilinear ของ PIL -> ToTensor -> Normalize
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size):
    # ย่อก่อน แล้วค่อยสุ่มแปลง (ภาพจอประสาทตาหมุนได้ทุกมุม พลิกได้ทั้งแนวนอนและแนวตั้ง)
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BILINEAR, fill=0),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class FolderDataset(Dataset):
    """อ่านภาพจาก <root>/<ชื่อคลาส>/*.png"""

    def __init__(self, root, transform):
        self.items = []
        for label, name in enumerate(CLASSES):
            d = Path(root) / name
            if not d.is_dir():
                raise SystemExit(f"ไม่พบโฟลเดอร์ {d}")
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in EXTS:
                    self.items.append((p, label))
        if not self.items:
            raise SystemExit(f"ไม่พบภาพใน {root}")
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, y, i

    def counts(self):
        c = np.zeros(len(CLASSES), dtype=int)
        for _, y in self.items:
            c[y] += 1
        return c


def screening_metrics(y_true, y_pred):
    """ตัวชี้วัดแบบคัดกรอง คำนวณจากระยะจริงและระยะที่ทาย"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    def rate(mask, hit):
        n = int(mask.sum())
        return (float(hit[mask].sum() / n) if n else None), int(hit[mask].sum()), n
    out = {}
    s, h, n = rate(y_true >= 1, y_pred >= 1); out["any_dr_sensitivity"] = {"value": s, "hit": h, "n": n}
    s, h, n = rate(y_true == 0, y_pred == 0); out["any_dr_specificity"] = {"value": s, "hit": h, "n": n}
    s, h, n = rate(y_true >= 2, y_pred >= 2); out["referable_sensitivity"] = {"value": s, "hit": h, "n": n}
    s, h, n = rate(y_true <= 1, y_pred <= 1); out["referable_specificity"] = {"value": s, "hit": h, "n": n}
    return out


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("คำเตือน: ไม่พบ GPU จะเทรนด้วย CPU ซึ่งช้ามาก (เช็ค torch.cuda.is_available())")
    return torch.device("cpu")
