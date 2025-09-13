# src/prepare_mura.py
from pathlib import Path
import argparse, shutil, re, os

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def label_from_path(p: Path):
    m = re.search(r"study\d+_(positive|negative)", str(p), flags=re.IGNORECASE)
    if not m: 
        return None
    return "fracture" if m.group(1).lower() == "positive" else "normal"

def collect(split_root: Path, parts):
    # data/mura_raw/train/XR_WRIST/patient*/study*_positive/image*.png
    for xr in split_root.iterdir():
        if not xr.is_dir(): 
            continue
        if parts and xr.name not in parts:
            continue
        for img in xr.rglob("*"):
            if img.suffix.lower() in EXTS:
                yield img

def copy_or_link(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
            return
        except Exception:
            pass  # Windows yetkisi yoksa devam et
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except Exception:
            pass
    shutil.copy2(src, dst)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mura_root", default="data/mura_raw", help="içinde train/ ve valid/ olan kök")
    ap.add_argument("--out_root",  default="data/mura_pretrain")
    ap.add_argument("--parts",     default="XR_WRIST,XR_HAND,XR_FOREARM",
                    help="Seçilecek bölümler: XR_WRIST,XR_HAND,... (boşsa hepsi)")
    ap.add_argument("--link_mode", choices=["copy","symlink","hardlink"], default="copy")
    args = ap.parse_args()

    mura = Path(args.mura_root)
    train_dir = mura / "train"
    valid_dir = mura / "valid"
    assert train_dir.exists() and valid_dir.exists(), f"{mura} içinde train/ ve valid/ bekleniyor."

    parts = [s.strip() for s in args.parts.split(",") if s.strip()]
    out   = Path(args.out_root)

    stats = {("train","normal"):0, ("train","fracture"):0, ("val","normal"):0, ("val","fracture"):0}

    for split_name, split_path in [("train", train_dir), ("val", valid_dir)]:
        for img in collect(split_path, parts):
            lab = label_from_path(img)
            if lab is None: 
                continue
            # benzersiz dosya adı
            tail = "_".join(img.parts[-5:]).replace("\\","_").replace("/","_")
            dst  = out / split_name / lab / tail
            copy_or_link(img, dst, args.link_mode)
            stats[(split_name, lab)] += 1

    print("Özet:")
    for k, v in stats.items():
        print(f"{k[0]}/{k[1]}: {v}")

if __name__ == "__main__":
    main()
