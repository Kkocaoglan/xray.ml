# -*- coding: utf-8 -*-
"""
X-ray Fracture Classifier Demo (STABLE / no-CAM)
- Varsayılan: EfficientNet-B3 (önerilen)
- Opsiyonlar: DenseNet121, DenseNet121 (MURA ckpt), Ensemble (EffB3 + D121)
- TTA / CLAHE
- threshold.json + calib.json (Platt varsa onu kullanır; yoksa temperature=1.0)
- NOT: Heatmap / Grad-CAM YOK (kararlı sürüm)
"""

import os, json, platform, time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
from timm import create_model
import gradio as gr

# ---------- Yollar ----------
CKPT_EFFB3 = os.getenv("CKPT_EFFB3", "models/fracture_ft_b3_380_last.pt")
CKPT_D121  = os.getenv("CKPT_D121",  "models/fracture_densenet121.pt")
CKPT_MURA  = os.getenv("CKPT_MURA",  "models/mura_d121_img320_auc0762_f1_val0748_20250913.pt")

THR_JSON   = Path("threshold.json")    # {"threshold": 0.30}
CALIB_JSON = Path("calib.json")        # {"type":"platt","a":...,"b":...} veya {"temperature":1.0}
SETTINGS   = Path("reports/settings.json")

# ---------- Preprocess ----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
KEEP_ASPECT   = False

def _pil_bilinear():
    try: return Image.Resampling.BILINEAR
    except Exception: return Image.BILINEAR

def _apply_clahe_gray(pil_L: Image.Image) -> Image.Image:
    try:
        import cv2
        g = np.array(pil_L)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return Image.fromarray(clahe.apply(g), mode="L")
    except Exception:
        return pil_L

def _resize_keep_aspect_pad(pil_gray: Image.Image, target: int, pad_value=128):
    w, h = pil_gray.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w*scale)), int(round(h*scale))
    img = pil_gray.resize((nw, nh), _pil_bilinear())
    pl = (target - nw)//2; pt = (target - nh)//2
    pr = target - nw - pl; pb = target - nh - pt
    img = ImageOps.expand(img, border=(pl,pt,pr,pb), fill=pad_value)
    meta = {"pad_left":pl,"pad_top":pt,"pad_right":pr,"pad_bot":pb,
            "scaled_w":nw,"scaled_h":nh,"orig_w":w,"orig_h":h,"target":target}
    return img, meta

def _build_transform():
    return tv.transforms.Compose([
        tv.transforms.Grayscale(3),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def _border_crop(pil_img: Image.Image, pct: float = 0.05) -> Image.Image:
    w, h = pil_img.size
    dx, dy = int(w*pct), int(h*pct)
    return pil_img.crop((dx, dy, w-dx, h-dy))

def preprocess_pil_rgb3(pil_img: Image.Image, img_size=352, use_clahe=False):
    imgL = pil_img.convert("L")
    if use_clahe: imgL = _apply_clahe_gray(imgL)
    if KEEP_ASPECT:
        imgL, meta = _resize_keep_aspect_pad(imgL, img_size, pad_value=128)
    else:
        imgL = imgL.resize((img_size, img_size), _pil_bilinear())
        meta = {"pad_left":0,"pad_top":0,"pad_right":0,"pad_bot":0,
                "scaled_w":img_size,"scaled_h":img_size,
                "orig_w":imgL.width,"orig_h":imgL.height,"target":img_size}
    x = _build_transform()(imgL).unsqueeze(0).float()
    return x, meta

# ---------- Yardımcılar ----------
def _strip_module_prefix(sd: dict):
    return {(k[7:] if k.startswith("module.") else k).replace("model.", ""): v for k,v in sd.items()}

def _load_state_dict(ckpt_path: str):
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        for k in ("state_dict","model_state","weights","model","net"):
            if k in obj and isinstance(obj[k], dict):
                return _strip_module_prefix(obj[k])
        return _strip_module_prefix(obj)
    return obj

def load_efficientnet_b3(ckpt_path: str, num_classes: int = 2) -> nn.Module:
    m = create_model("efficientnet_b3", pretrained=False, num_classes=num_classes)
    sd = _load_state_dict(ckpt_path)
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m

def load_densenet121(ckpt_path: str, num_classes: int = 1) -> nn.Module:
    from torchvision.models import densenet121
    m = densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    sd = _load_state_dict(ckpt_path)
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m

# Kalibrasyon yardımcıları
def _platt_prob_from_logits(logits: torch.Tensor, a: float, b: float) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 1:
        z = a * logits[:, 0] + b
        return torch.sigmoid(z).unsqueeze(1)
    if logits.ndim == 2 and logits.size(1) == 2:
        margin = logits[:, 1] - logits[:, 0]
        z = a * margin + b
        return torch.sigmoid(z).unsqueeze(1)
    raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")

def logits_to_posprob(logits: torch.Tensor, pos_idx: int, temperature: float) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 1:
        return torch.sigmoid(logits / temperature)
    if logits.ndim == 2 and logits.size(1) == 2:
        return torch.softmax(logits / temperature, dim=1)[:, pos_idx:pos_idx+1]
    raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")

# ---------- Model Yönetimi ----------
class Models:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # threshold
        self.thr = 0.30
        if THR_JSON.exists():
            try:
                d = json.load(open(THR_JSON, "r", encoding="utf-8"))
                self.thr = float(d.get("threshold", d.get("chosen_thr", 0.30)))
            except Exception:
                pass

        # calib (öncelik platt)
        self.calib = {"type": "none", "temperature": 1.0}
        if CALIB_JSON.exists():
            try:
                self.calib = json.load(open(CALIB_JSON, "r", encoding="utf-8"))
            except Exception:
                pass
        self.temp = float(self.calib.get("temperature", 1.0))

        # modeller
        self.m_b3  = load_efficientnet_b3(CKPT_EFFB3, 2).to(self.device) if Path(CKPT_EFFB3).exists() else None
        self.m_d1  = load_densenet121(CKPT_D121, 1).to(self.device)       if Path(CKPT_D121).exists()  else None
        self.m_mura= load_densenet121(CKPT_MURA, 1).to(self.device)       if Path(CKPT_MURA).exists() else None

        self.available: Dict[str,bool] = {
            "EfficientNet-B3 (önerilen)": self.m_b3 is not None,
            "DenseNet121": self.m_d1 is not None,
            "DenseNet121 (MURA ckpt)": self.m_mura is not None,
            "Ensemble (EffB3 + D121)": (self.m_b3 is not None and self.m_d1 is not None),
        }

mdls = Models()

# ---------- Tahmin ----------
def _fwd_logits(m: Optional[nn.Module], x: torch.Tensor) -> Optional[torch.Tensor]:
    if m is None: return None
    return m(x)

def _with_tta(fn, x: torch.Tensor, use_tta: bool):
    vals = [fn(x)]
    if use_tta:
        vals.append(fn(torch.flip(x, dims=[3])))
        n,c,h,w = x.shape
        ch,cw = int(h*0.9), int(w*0.9)
        y0=(h-ch)//2; x0=(w-cw)//2
        crop = x[:,:,y0:y0+ch, x0:x0+cw]
        crop = F.interpolate(crop, size=(h,w), mode="bilinear", align_corners=False)
        vals.append(fn(crop))
    vals = [v for v in vals if v is not None]
    if not vals: return None
    return torch.stack([v if v.ndim==2 else v.view(1,-1) for v in vals]).mean(dim=0)

def _to_prob(logits: torch.Tensor, pos_idx: int=0) -> float:
    # Platt öncelikli
    if isinstance(mdls.calib, dict) and mdls.calib.get("type") == "platt":
        a = float(mdls.calib.get("a", 1.0)); b = float(mdls.calib.get("b", 0.0))
        p = _platt_prob_from_logits(logits, a, b)
        return float(p.item())
    # yoksa temperature
    p = logits_to_posprob(logits, pos_idx=pos_idx, temperature=mdls.temp)
    return float(p.item())

@torch.no_grad()
def predict(img: Image.Image,
            model_sel: str,
            thr: float,
            size: int,
            use_tta: bool,
            use_clahe: bool,
            border_crop: bool):
    if img is None:
        return {"normal":0.5,"fracture":0.5}, 0.5, "Lütfen bir görüntü yükleyin.", img

    if border_crop:
        img = _border_crop(img, pct=0.05)

    dev = mdls.device
    t0 = time.time()

    # Girişler
    x_d1, _ = preprocess_pil_rgb3(img, img_size=size, use_clahe=use_clahe)
    x_b3, _ = preprocess_pil_rgb3(img, img_size=380, use_clahe=use_clahe)
    x_d1 = x_d1.to(dev, non_blocking=True); x_b3 = x_b3.to(dev, non_blocking=True)

    def fn_b3(xx):  return _fwd_logits(mdls.m_b3, xx)
    def fn_d1(xx):  return _fwd_logits(mdls.m_d1, xx)
    def fn_mura(xx):return _fwd_logits(mdls.m_mura, xx)

    if model_sel.startswith("EfficientNet-B3"):
        logits = _with_tta(fn_b3, x_b3, use_tta)
        prob   = _to_prob(logits, pos_idx=0) if logits is not None else None
    elif model_sel == "DenseNet121":
        logits = _with_tta(fn_d1, x_d1, use_tta)
        prob   = _to_prob(logits, pos_idx=0) if logits is not None else None
    elif model_sel == "DenseNet121 (MURA ckpt)":
        logits = _with_tta(fn_mura, x_d1, use_tta)
        prob   = _to_prob(logits, pos_idx=0) if logits is not None else None
    else:  # Ensemble
        logits1 = _with_tta(fn_b3, x_b3, use_tta)
        logits2 = _with_tta(fn_d1, x_d1, use_tta)
        if logits1 is None or logits2 is None:
            prob = None
        else:
            p1 = _to_prob(logits1, pos_idx=0)
            p2 = _to_prob(logits2, pos_idx=0)
            prob = 0.7*p1 + 0.3*p2

    if prob is None:
        dbg = "Gerekli model/ckpt yok."
        return {"normal":0.5,"fracture":0.5}, 0.5, dbg, img

    use_thr = float(thr if not np.isnan(thr) else mdls.thr)
    label = "fracture" if prob >= use_thr else "normal"
    conf = {"fracture": float(prob), "normal": float(1.0 - prob)}
    dt = time.time() - t0

    dbg  = (f"model={model_sel} | p={prob:.3f} | thr={use_thr:.3f} | "
            f"calib={mdls.calib.get('type','none')} | device={mdls.device} | "
            f"torch={torch.__version__} | tv={tv.__version__} | py={platform.python_version()} | "
            f"dt={dt:.3f}s")

    return conf, float(prob), dbg, img  # yalnızca orijinal görüntü (no CAM)

# ---------- Ayar Yükle/Kaydet ----------
def load_settings():
    if SETTINGS.exists():
        try: return json.load(open(SETTINGS, "r", encoding="utf-8"))
        except Exception: pass
    return {}

def save_settings(model_sel, thr, size, use_tta, use_clahe, border_crop):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "model": model_sel, "thr": thr, "size": size,
        "tta": use_tta, "clahe": use_clahe, "border_crop": border_crop
    }, open(SETTINGS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return "Ayarlar kaydedildi ✅"

# ---------- Gradio UI ----------
opts = [k for k,v in mdls.available.items() if v]
default_model = next((o for o in opts if o.startswith("EfficientNet-B3")), opts[0]) if opts else "EfficientNet-B3 (önerilen)"

st = load_settings()
default_model = st.get("model", default_model)
default_thr   = st.get("thr", mdls.thr)
default_size  = st.get("size", 352)
default_tta   = st.get("tta", True)
default_clahe = st.get("clahe", True)
default_border= st.get("border_crop", False)

with gr.Blocks(theme=gr.themes.Soft(), title="X-ray Fracture Demo (Stable)") as demo:
    gr.Markdown("**Uyarı:** Bu demo Ar-Ge amaçlıdır; tıbbi tanı için kullanılmaz.")
    gr.Markdown("**Önerilen varsayılan model:** EfficientNet-B3 (istikrarlı).")
    with gr.Row():
        img_in = gr.Image(type="pil", label="X-ray (JPG/PNG)")
        with gr.Column():
            model_sel   = gr.Dropdown(opts, value=default_model, label="Model")
            thr         = gr.Slider(0.05, 0.95, value=default_thr, step=0.01, label="Eşik (fracture kararı)")
            size        = gr.Slider(320, 416, value=default_size, step=32,  label="Giriş boyutu (DenseNet/MURA)")
            use_tta     = gr.Checkbox(default_tta,    label="TTA (flip + center crop)")
            use_clahe   = gr.Checkbox(default_clahe,  label="CLAHE (opsiyonel)")
            border_crop = gr.Checkbox(default_border, label="Kenarları kırp (5%)")
            with gr.Row():
                btn      = gr.Button("Tahmin Et", variant="primary")
                save_btn = gr.Button("Ayarları Kaydet", variant="secondary")

    label_out = gr.Label(num_top_classes=2, label="Label (confidence)")
    prob_out  = gr.Number(label="p(fracture)")
    dbg_out   = gr.Textbox(label="Bilgi / Telemetry", lines=2)
    img_out   = gr.Image(label="Girdi")  # NOT: CAM yok

    btn.click(
        predict,
        [img_in, model_sel, thr, size, use_tta, use_clahe, border_crop],
        [label_out, prob_out, dbg_out, img_out]
    )

    save_msg  = gr.Markdown()
    save_btn.click(save_settings, [model_sel, thr, size, use_tta, use_clahe, border_crop], [save_msg])

if __name__ == "__main__":
    demo.launch()
