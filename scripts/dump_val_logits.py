# scripts/dump_val_logits.py
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch, torch.nn.functional as F
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def apply_clahe(img):
    try:
        import cv2
        a = np.array(img.convert("L"))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        a2 = clahe.apply(a)
        return Image.fromarray(a2).convert("RGB")
    except Exception:
        return ImageOps.autocontrast(img.convert("L")).convert("RGB")

def preprocess(img: Image.Image, size: int, use_clahe: bool) -> torch.Tensor:
    if use_clahe:
        img = apply_clahe(img)
    else:
        img = img.convert("RGB")
    img = img.resize((size, size))
    t = torch.from_numpy(np.array(img)).float().permute(2,0,1) / 255.0
    t = (t - MEAN) / STD
    return t.unsqueeze(0)

def tta_batch(x: torch.Tensor, tta: int) -> torch.Tensor:
    if tta == 0: return x
    outs = [x]
    if tta >= 2: outs.append(torch.flip(x, dims=[-1]))  # H-flip
    if tta >= 3: outs.append(torch.flip(x, dims=[-2]))  # V-flip
    return torch.cat(outs, dim=0)

def load_model(backbone: str, ckpt_path: str):
    m = timm.create_model(backbone, pretrained=False, num_classes=1)
    ckpt = Path(ckpt_path)
    if ckpt.exists():
        sd = torch.load(ckpt, map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
            sd = {k.replace("model.", ""): v for k, v in sd.items()}
        m.load_state_dict(sd, strict=False)
    m.eval().to(DEVICE)
    return m

def iter_images(root: Path):
    for cls, y in [("normal", 0), ("fracture", 1)]:
        p = root / cls
        if not p.exists():
            print(f"[warn] missing folder: {p}")
            continue
        for f in sorted(p.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                yield f, y

def main(a):
    reports = Path("reports"); reports.mkdir(parents=True, exist_ok=True)
    model = load_model(a.backbone, a.ckpt)
    logits, labels, paths = [], [], []

    with torch.no_grad():
        for path, y in iter_images(Path(a.val_dir)):
            try:
                img = Image.open(path)
            except Exception as e:
                print("[skip]", path, e); continue
            x = preprocess(img, size=a.size, use_clahe=a.clahe).to(DEVICE)
            x = tta_batch(x, a.tta)
            logit = model(x).view(-1).mean().item()  # TTA ortalaması
            logits.append(logit); labels.append(y); paths.append(str(path))

    np.save(reports / "val_logits.npy", np.array(logits, dtype=np.float32))
    np.save(reports / "val_labels.npy", np.array(labels, dtype=np.int64))
    (reports / "val_paths.json").write_text(json.dumps(paths, indent=2, ensure_ascii=False))
    print("Saved -> reports/val_logits.npy, reports/val_labels.npy, reports/val_paths.json")
    print(f"count: {len(labels)} (pos={int(np.sum(labels))}, neg={int(len(labels)-np.sum(labels))})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", type=str, default="data/val", help="val klasörü: val/normal, val/fracture")
    ap.add_argument("--backbone", type=str, default="efficientnet_b3")
    ap.add_argument("--ckpt", type=str, required=True, help="model .pt dosya yolu")
    ap.add_argument("--size", type=int, default=380)
    ap.add_argument("--tta", type=int, default=2, choices=[0,2,3])
    ap.add_argument("--clahe", action="store_true")
    main(ap.parse_args())
