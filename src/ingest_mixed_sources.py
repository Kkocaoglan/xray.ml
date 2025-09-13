# src/ingest_mixed_sources.py
from pathlib import Path
import shutil, random, re, hashlib
import numpy as np
from PIL import Image
import cv2

random.seed(42)

SRC_ROOTS = [Path("data/fracture/src1"), Path("data/fracture/src2"), Path("data/fracture/src3")]
DST = Path("data/fracture")

ALLOWED_EXT = {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}
MIN_SIZE    = 128        # kısa kenar altındaki img’leri ele
HAMM_THR    = 5          # pHash yakınlık eşiği
VAL_ALIASES = {"val","valid","validation"}
TEST_ALIASES= {"test","testing"}
TRAIN_ALIASES={"train","training"}

# ---- sınıflandırma seti için negatif-öncelikli etiket çıkarımı
def _norm(s:str)->str:
    s = s.lower().replace("_"," ").replace("-"," ")
    s = re.sub(r"\s+"," ", s).strip()
    return s

NEG_PATTERNS = [
    re.compile(r"\b(non|no|without|not)\s*fracture(s|d)?\b"),
    re.compile(r"\bfracture(s|d)?\s*(negative|neg)\b"),
    re.compile(r"\bnon\s*(broken|fractured)\b"),
    re.compile(r"\bno\s*(injury|fracture)\b"),
    re.compile(r"\bnormal\b"), re.compile(r"\bhealthy\b"), re.compile(r"\bcontrol\b"),
]
POS_PATTERNS = [
    re.compile(r"\bfracture(s|d)?\b"), re.compile(r"\bbroken\b"),
    re.compile(r"\bfx\b"), re.compile(r"\bwith\s*fracture\b"), re.compile(r"\bpositive\b"),
]

def label_from_clsname(name:str):
    s = _norm(name)
    for pat in NEG_PATTERNS:
        if pat.search(s): return "normal"
    for pat in POS_PATTERNS:
        if pat.search(s): return "fracture"
    return None

# ---- yardımcılar
def load_gray(path:Path):
    try:
        img = Image.open(path).convert("L")
        arr = np.array(img)
        if min(arr.shape[:2]) < MIN_SIZE: return None
        return arr
    except Exception:
        return None

def phash(img_gray:np.ndarray, size=32, low=8):
    try:
        im = cv2.resize(img_gray, (size,size), interpolation=cv2.INTER_AREA).astype(np.float32)
        dct = cv2.dct(im); vec = dct[:low,:low].flatten()
        med = np.median(vec[1:]) if vec.size>1 else np.median(vec)
        return tuple((vec>med).astype(np.uint8).tolist())
    except Exception:
        return None

def md5_of_file(p:Path, block=65536):
    h=hashlib.md5()
    with open(p,"rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_copy(src:Path, dst_dir:Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir/src.name
    if dst.exists():
        i=1
        while (dst_dir/f"{src.stem}_{i}{src.suffix}").exists(): i+=1
        dst = dst_dir/f"{src.stem}_{i}{src.suffix}"
    shutil.copy2(src, dst)
    return dst

def ensure_dirs():
    for sp in ("train","val","test"):
        for lab in ("normal","fracture"):
            (DST/sp/lab).mkdir(parents=True, exist_ok=True)

# ---- YOLO seti mi?
def is_yolo_root(root:Path)->bool:
    # data.yaml + (train/images & train/labels) varsa YOLO say
    if (root/"data.yaml").exists(): return True
    for sp in ("train","val","valid","test","testing"):
        if (root/sp/"images").exists() and (root/sp/"labels").exists():
            return True
    return False

def process_yolo(root:Path, hashes):
    # valid → val
    splits = []
    for sp in ("train","val","valid","test","testing"):
        p = root/sp
        if (p/"images").exists(): splits.append(sp)

    counts = {"train":{"normal":0,"fracture":0},"val":{"normal":0,"fracture":0},"test":{"normal":0,"fracture":0}}
    for sp in splits:
        sp_out = "val" if sp in VAL_ALIASES else "test" if sp in TEST_ALIASES else "train"
        img_dir = root/sp/"images"
        lbl_dir = root/sp/"labels"
        for img in img_dir.rglob("*"):
            if not img.is_file() or img.suffix.lower() not in ALLOWED_EXT: continue
            lbl = (lbl_dir / (img.stem + ".txt"))
            lab = "normal"
            if lbl.exists():
                try:
                    content = lbl.read_text(encoding="utf-8", errors="ignore").strip()
                    if content:
                        lab = "fracture"
                except Exception:
                    pass
            # dedup: önce tam md5, sonra pHash
            try:
                md = md5_of_file(img)
            except Exception:
                continue
            if md in hashes["md5"][lab]: 
                continue
            g = load_gray(img)
            if g is None: 
                continue
            ph = phash(g)
            if ph is None: 
                continue
            # yakın duplike?
            if any(sum(1 for a,b in zip(ph,ref) if a!=b) <= HAMM_THR for ref in hashes["phash"][lab]):
                continue

            out = safe_copy(img, DST/sp_out/lab)
            hashes["md5"][lab].add(md)
            hashes["phash"][lab].append(ph)
            counts[sp_out][lab]+=1
    return counts

def process_classification(root:Path, hashes):
    # train/val/test altındaki class klasörlerini tara
    counts = {"train":{"normal":0,"fracture":0},"val":{"normal":0,"fracture":0},"test":{"normal":0,"fracture":0}}
    for sp_name in root.rglob("*"):
        if not sp_name.is_dir(): continue
        sp = sp_name.name.lower()
        if sp not in TRAIN_ALIASES|VAL_ALIASES|TEST_ALIASES: continue
        sp_out = "val" if sp in VAL_ALIASES else "test" if sp in TEST_ALIASES else "train"

        # sp_name altında ilk seviye klasörleri sınıf kabul et
        for cls_dir in [d for d in sp_name.iterdir() if d.is_dir()]:
            lab = label_from_clsname(cls_dir.name)
            if lab not in ("normal","fracture"):
                continue
            for img in cls_dir.rglob("*"):
                if not img.is_file() or img.suffix.lower() not in ALLOWED_EXT: continue
                try:
                    md = md5_of_file(img)
                except Exception:
                    continue
                if md in hashes["md5"][lab]:
                    continue
                g = load_gray(img)
                if g is None: 
                    continue
                ph = phash(g)
                if ph is None:
                    continue
                if any(sum(1 for a,b in zip(ph,ref) if a!=b) <= HAMM_THR for ref in hashes["phash"][lab]):
                    continue

                out = safe_copy(img, DST/sp_out/lab)
                hashes["md5"][lab].add(md)
                hashes["phash"][lab].append(ph)
                counts[sp_out][lab]+=1
    return counts

def maybe_make_test_from_train(ratio=0.15):
    # test boşsa, train’den oransal taşı
    moved = {"normal":0,"fracture":0}
    for lab in ("normal","fracture"):
        test_dir = DST/"test"/lab
        if any(test_dir.glob("*")):
            continue
        all_train = sorted((DST/"train"/lab).glob("*"))
        if not all_train: 
            continue
        k = max(1, int(len(all_train)*ratio))
        pick = random.sample(all_train, k)
        for p in pick:
            safe_copy(p, test_dir)
            moved[lab]+=1
    return moved

def main():
    ensure_dirs()
    hashes = {"md5":{"normal":set(),"fracture":set()}, "phash":{"normal":[], "fracture":[]}}
    total = {"train":{"normal":0,"fracture":0},"val":{"normal":0,"fracture":0},"test":{"normal":0,"fracture":0}}

    for root in SRC_ROOTS:
        if not root.exists(): 
            continue
        # root altında birden fazla veri kökü olabilir (örn. YOLO klasörü ismi)
        candidates = [root]
        for d in root.iterdir():
            if d.is_dir(): candidates.append(d)
        for cand in candidates:
            try:
                if is_yolo_root(cand):
                    c = process_yolo(cand, hashes)
                else:
                    c = process_classification(cand, hashes)
                # topla
                for sp in c:
                    for lab in c[sp]:
                        total[sp][lab]+=c[sp][lab]
            except Exception as e:
                # sessiz geç: bazı klasörler veri değildir
                pass

    moved = maybe_make_test_from_train(ratio=0.15)

    print("Özet (kopyalanan):", total, " | train'den test'e taşınan:", moved)
    # Son sayım
    for sp in ("train","val","test"):
        for lab in ("normal","fracture"):
            n = len(list((DST/sp/lab).glob("*")))
            print(f"{sp}/{lab}: {n}")

if __name__ == "__main__":
    main()
