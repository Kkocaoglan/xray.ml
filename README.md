# Minimal Wrist Fracture Classifier (GPU-ready)

## Kurulum (GPU otomatik)
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/install_torch_gpu.sh auto   # cu121 varsa CUDA'lı torch kurar, yoksa CPU wheel
make check
```

## Çalıştırma
```bash
make run
```
veya
```bash
MODEL_PATH=models/mura_d121_img320_auc0762_f1_val0748_20250913.pt python app.py
```

## Notlar
- Torch/torchvision requirements.txt içinden çıkarıldı. CUDA kurulumu için `scripts/install_torch_gpu.sh` kullanın.
- `app.py` GPU var ise otomatik `cuda` kullanır, `autocast` ve `inference_mode` ile hızlı ve stabil çalışır.


