#!/usr/bin/env python
import os, argparse, torch, numpy as np
from torchvision import datasets, transforms
from src.infer_utils import load_timm, predict_probs

# sklearn varsa kullan, yoksa repo içindeki numpy tabanlı metriklere düş
try:
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
    HAVE_SK = True
except Exception:
    from src.metrics import accuracy_score_np as accuracy_score
    from src.metrics import roc_auc_score_np as roc_auc_score
    from src.metrics import confusion_matrix_np as confusion_matrix
    HAVE_SK = False

IM, SD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
def build_tfms(sz: int):
    return transforms.Compose([
        transforms.Resize(sz),
        transforms.CenterCrop(sz),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IM, SD),
    ])

def find_split_dir(root: str, split: str) -> str:
    cand = ["val", "valid"] if split == "val" else [split]
    for name in cand:
        p = os.path.join(root, name)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(f"'{split}' klasörü bulunamadı: {root}")

def resolve_pos_idx(class_to_idx: dict, pos_name: str) -> int:
    pos = pos_name.lower()
    synonyms = [pos]
    if pos == "fracture":        synonyms.append("fractured")
    if pos == "fractured":       synonyms.append("fracture")
    if pos == "normal":          synonyms += ["not fractured", "healthy"]
    if pos == "not fractured":   synonyms.append("normal")
    for n in synonyms:
        if n in class_to_idx:
            return class_to_idx[n]
    return max(class_to_idx.values())

def main(a):
    split_dir = find_split_dir(a.data_root, a.split)
    ds1 = datasets.ImageFolder(split_dir, transform=build_tfms(a.img_size1))
    ds2 = datasets.ImageFolder(split_dir, transform=build_tfms(a.img_size2))
    dl1 = torch.utils.data.DataLoader(ds1, batch_size=32, shuffle=False, num_workers=0)
    dl2 = torch.utils.data.DataLoader(ds2, batch_size=32, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = load_timm(a.backbone1, a.ckpt1, device=device)
    m2 = load_timm(a.backbone2, a.ckpt2, device=device)

    pos_idx = resolve_pos_idx(ds1.class_to_idx, a.pos_name)
    labels = np.array([y for _, y in ds1.samples], dtype=np.int64)
    y = (labels == pos_idx).astype(np.int64)

    p1 = predict_probs(m1, dl1, device=device, tta=a.tta)
    p2 = predict_probs(m2, dl2, device=device, tta=a.tta)
    pE = 0.5 * (p1 + p2)

    def report(tag, p):
        auc = roc_auc_score(y, p)
        acc = accuracy_score(y, (p >= a.th).astype(np.int64))
        print(f"{tag:>6s}  AUC={auc:.4f}  ACC={acc:.4f}")

    print(f"VAL_DIR: {split_dir}")
    print(f"Classes: {ds1.classes} | pos='{a.pos_name}' -> idx={pos_idx}")
    report("Model1", p1)
    report("Model2", p2)
    report("Ens",    pE)

    y_pred = (pE >= a.th).astype(np.int64)
    print("\nConfusion:\n", confusion_matrix(y, y_pred))
    if HAVE_SK:
        print("\nClassification Report:\n",
              classification_report(y, y_pred, target_names=["other", a.pos_name]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default="val", choices=["train","val","valid","test"])
    ap.add_argument("--pos_name", default="fracture")
    ap.add_argument("--backbone1", default="efficientnet_b3")
    ap.add_argument("--ckpt1", required=True)
    ap.add_argument("--img_size1", type=int, default=380)
    ap.add_argument("--backbone2", default="densenet201")
    ap.add_argument("--ckpt2", required=True)
    ap.add_argument("--img_size2", type=int, default=352)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--th", type=float, default=0.5)
    main(ap.parse_args())
