# scripts/eval_ensemble_gpu_v2.py
# =============================
# İki modeli (ör. B3 + D121) aynı val setinde çalıştırır, olasılıkları ortalar (ensemble),
# AUC/ACC/Confusion + classification_report basar.
# Girdi: --val_dir (normal/ ve fracture/ alt klasörlü)
# =============================

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from timm import create_model
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def pil_safe_open(p: Path) -> Image.Image:
    img = Image.open(p)
    if img.mode in ("P", "RGBA", "LA"):
        img = img.convert("RGBA").convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img

def preprocess_np(img: Image.Image, img_size: int) -> np.ndarray:
    img = img.resize((img_size, img_size))
    x = np.asarray(img).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))  # HWC->CHW
    return x

def load_timm(backbone: str, ckpt_path: str, device: torch.device):
    model = create_model(backbone, pretrained=False, num_classes=1)
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    new_sd = {k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}
    model.load_state_dict(new_sd, strict=False)
    model.eval().to(device)
    return model

def collect_paths(val_dir: Path):
    cls_to_idx = {"normal": 0, "fracture": 1}
    paths, labels = [], []
    for cls, y in cls_to_idx.items():
        p = val_dir / cls
        if not p.exists():
            print(f"[warn] missing folder: {p}")
            continue
        for f in sorted(p.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                paths.append(f)
                labels.append(y)
    return paths, np.array(labels, dtype=np.int32), ["normal", "fracture"], cls_to_idx

@torch.no_grad()
def evaluate(a):
    device = torch.device("cuda" if torch.cuda.is_available() else ("dml" if hasattr(torch, "directml") else "cpu"))
    print("Device:", device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    m1 = load_timm(a.backbone1, a.ckpt1, device)
    m2 = load_timm(a.backbone2, a.ckpt2, device)

    paths, labels, classes, class_to_idx = collect_paths(Path(a.val_dir))
    print(f"classes: {classes} | counts: pos(fracture)={labels.sum()} neg(normal)={(labels==0).sum()} total={len(labels)}")

    # Toplu tensör
    X1, X2 = [], []
    for p in paths:
        img = pil_safe_open(p)
        X1.append(preprocess_np(img, a.img_size1))
        X2.append(preprocess_np(img, a.img_size2))

    X1 = torch.from_numpy(np.stack(X1))  # [N,3,H,W]
    X2 = torch.from_numpy(np.stack(X2))
    X1 = X1.to(device, non_blocking=True)
    X2 = X2.to(device, non_blocking=True)

    probs = []
    bs = a.batch_size
    use_amp = (device.type == "cuda")
    for i in range(0, len(paths), bs):
        b1 = X1[i:i+bs]
        b2 = X2[i:i+bs]
        if use_amp:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                l1 = m1(b1)
                l2 = m2(b2)
                p  = 0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))
        else:
            l1 = m1(b1)
            l2 = m2(b2)
            p  = 0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))
        probs.append(p.squeeze(1).float().cpu().numpy())

    y_score = np.concatenate(probs, axis=0)  # fracture olasılığı
    y_true  = labels.copy()

    auc = roc_auc_score(y_true, y_score)
    y_pred = (y_score >= a.threshold).astype(int)
    acc = (y_pred == y_true).mean()
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nEnsemble  AUC={auc:.4f}  ACC={acc:.4f}  (thr={a.threshold:.2f})")
    print("\nConfusion:\n", cm)
    print("\nReport:\n", classification_report(y_true, y_pred, target_names=['normal(0)','fracture(1)'], digits=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", default="data/mura_pretrain/val", help=".../val/normal, .../val/fracture yapısı")
    ap.add_argument("--backbone1", default="efficientnet_b3")
    ap.add_argument("--ckpt1", default="models/fracture_ft_b3_380_last.pt")
    ap.add_argument("--img_size1", type=int, default=380)
    ap.add_argument("--backbone2", default="densenet121")
    ap.add_argument("--ckpt2", default="models/fracture_densenet121.pt")
    ap.add_argument("--img_size2", type=int, default=352)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.50, help="rapor için karar eşiği")
    args = ap.parse_args()
    evaluate(args)
