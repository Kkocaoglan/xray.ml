#!/usr/bin/env bash
set -euo pipefail

# Kullanım:
#   bash scripts/quickstart_colab.sh                # SADECE KURULUM (önerilen varsayılan)
#   bash scripts/quickstart_colab.sh --pretrain     # Kurulum + MURA pretrain
#   bash scripts/quickstart_colab.sh --assets=/content/drive/MyDrive/xray-ml-assets --ckpt=/content/drive/MyDrive/xray-ml-checkpoints [--pretrain]

ASSETS_DIR="/content/drive/MyDrive/xray-ml-assets"
CKPT_DIR="/content/drive/MyDrive/xray-ml-checkpoints"
PRETRAIN=0

# arg parse (çok basit)
for arg in "$@"; do
  case "$arg" in
    --pretrain) PRETRAIN=1 ;;
    --assets=*) ASSETS_DIR="${arg#*=}" ;;
    --ckpt=*)   CKPT_DIR="${arg#*=}" ;;
    *) echo "Ignorlanan argüman: $arg" ;;
  esac
done

REPO_ROOT="/content/xray-ml"
DATA_ROOT="$REPO_ROOT/data"
MURA_ZIP="$ASSETS_DIR/mura_pretrain_all.zip"
OUT_DATA="$DATA_ROOT/mura_pretrain_all"
CKPT_OUT="$CKPT_DIR/mura_all_pretrained.pt"

echo "==> Assets: $ASSETS_DIR"
echo "==> Checkpoints: $CKPT_DIR"
mkdir -p "$CKPT_DIR" "$OUT_DATA"

echo "==> PyTorch (Colab CUDA 12.1) + requirements kuruluyor..."
pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip -q install -r requirements.txt
apt-get -y update >/dev/null 2>&1 || true
apt-get -y install p7zip-full >/dev/null 2>&1

echo "==> MURA zip çıkarılıyor (7z ile)..."
7z x -y -bso0 -bsp1 "$MURA_ZIP" -o"$OUT_DATA"

echo "==> Backslash fix + val split (yoksa oluştur)"
python - <<'PY'
import os, glob, shutil, random
random.seed(42)
ROOT="/content/xray-ml/data/mura_pretrain_all"

# backslash dosya adlarını klasör yapısına taşı
files=[p for p in glob.glob(f"{ROOT}/*") if os.path.isfile(p)]
for p in files:
    n=os.path.basename(p)
    if "\\" not in n: 
        continue
    parts=n.split("\\")
    if len(parts)<3: 
        continue
    split,cls=parts[0],parts[1]
    fname="\\".join(parts[2:])
    dst_dir=os.path.join(ROOT,split,cls); os.makedirs(dst_dir,exist_ok=True)
    dst=os.path.join(dst_dir,fname)
    if not os.path.exists(dst):
        shutil.move(p,dst)

# val yoksa train'den %15 ayır
if not os.path.isdir(f"{ROOT}/val"):
    os.makedirs(f"{ROOT}/val/fracture", exist_ok=True)
    os.makedirs(f"{ROOT}/val/normal", exist_ok=True)
    for cls in ["fracture","normal"]:
        files=glob.glob(f"{ROOT}/train/{cls}/*")
        random.shuffle(files)
        for f in files[:int(len(files)*0.15)]:
            shutil.move(f, f"{ROOT}/val/{cls}/"+os.path.basename(f))

for d in [f"{ROOT}/train/fracture", f"{ROOT}/train/normal", f"{ROOT}/val/fracture", f"{ROOT}/val/normal"]:
    print(d, "->", (os.path.isdir(d) and len(os.listdir(d))) or 0)
PY

if [[ "$PRETRAIN" -eq 1 ]]; then
  echo "==> MURA pretrain başlatılıyor (DenseNet121 img320, CLAHE+EMA)..."
  python -u -m src.train \
    --data_root data/mura_pretrain_all \
    --backbone densenet121 \
    --epochs 5 --batch_size 16 --img_size 320 \
    --clahe --ema \
    --ckpt "$CKPT_OUT"
  echo "==> Pretrain bitti. Model: $CKPT_OUT"
else
  echo "==> Kurulum tamam. Eğitim BAŞLATILMADI."
  echo "    İsterseniz pretrain için:  bash scripts/quickstart_colab.sh --pretrain"
fi
