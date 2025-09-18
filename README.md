README_SNIPPET = r"""
## 🚀 Hızlı Başlangıç

> **Not for medical use** — Bu proje yalnızca araştırma/demonstrasyon içindir.

### 1) Kurulum
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Modeller (.pt) — Git LFS ile geliyor
`models/effb3.pt`, `models/densenet121_mura.pt` otomatik çekilir. Gerekirse elle koyun.

### 3) Demo (Gradio)
```bash
python app/gradio_app.py
```
Tarayıcıda açılan arayüzde görseli yükleyip **Heatmap Göster** ile Grad‑CAM’i görün.

### 4) Değerlendirme + Kalibrasyon
Val logits/labels hazırsa:
```bash
python scripts/eval_ensemble.py --logits reports/val_logits.npy --labels reports/val_labels.npy
```
Bu komut `reports/` içine ROC/PR/CM grafikleri ve `metrics.json` üretir, ayrıca `threshold.json` ve `calib.json` dosyalarını yazar. Gradio arayüzü bunları otomatik okur.

### 5) HuggingFace Spaces (opsiyonel)
`app/gradio_app.py` dosyasını olduğu gibi Spaces’e koyun, `requirements.txt`’e `gradio`, `timm`, `torch`, `numpy`, `pillow` ekli olsun. Modelleri `LFS` ile veya `hf://` repo dosyası olarak ekleyin.
"""
