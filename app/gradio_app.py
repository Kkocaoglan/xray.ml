import gradio as gr
from PIL import Image, ImageOps
import torch, torch.nn as nn
import torchvision as tv
import torch.nn.functional as F
import numpy as np
import cv2, platform, os

# ---------- Sabitler ----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEFAULT_SIZE  = 320
DEFAULT_TTA   = 1
DEFAULT_CLAHE = False
KEEP_ASPECT   = False  # eğitimde oran korumadıysan False
CKPT_PATH = os.getenv("MODEL_PATH", "models/mura_d121_img320_auc0762_f1_val0748_20250913.pt")

# ---------- Güvenli checkpoint yükleme ----------
def _safe_load(ckpt_path: str, device: str = "cpu"):
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except Exception:
        try:
            from torch.serialization import add_safe_globals
            import numpy as np
            add_safe_globals([np._core.multiarray.scalar])
        except Exception:
            pass
        return torch.load(ckpt_path, map_location=device, weights_only=False)

def _extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("model_state","state_dict","model","net","weights"):
            v = obj.get(key)
            if isinstance(v, dict): return v
    return obj if isinstance(obj, dict) else obj

def _strip_module_prefix(sd: dict):
    return { (k[7:] if k.startswith("module.") else k): v for k,v in sd.items() }

# ---------- Model ----------
def _disable_inplace_relu(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.ReLU): m.inplace = False

def _patch_forward_no_inplace(m: nn.Module):
    def _forward(x):
        feats = m.features(x)
        out = F.relu(feats, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = m.classifier(out)
        return out
    m.forward = _forward

def load_model_dense121(ckpt_path: str):
    from torchvision.models import densenet121
    m = densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    _disable_inplace_relu(m)
    obj = _safe_load(ckpt_path, device="cpu")
    sd = _strip_module_prefix(_extract_state_dict(obj))
    m.load_state_dict(sd, strict=False)
    _patch_forward_no_inplace(m)
    m.eval()
    return m

# ---------- Preprocess ----------
def _apply_clahe_gray(pil_L: Image.Image) -> Image.Image:
    g = np.array(pil_L)  # 0..255
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    eq = clahe.apply(g)
    return Image.fromarray(eq, mode="L")

def _build_transform(img_size: int):
    return tv.transforms.Compose([
        tv.transforms.Grayscale(num_output_channels=3),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def _resize_keep_aspect_pad(pil_gray: Image.Image, target: int, pad_value=128):
    w, h = pil_gray.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img = pil_gray.resize((nw, nh), Image.BILINEAR)
    pad_left  = (target - nw) // 2
    pad_top   = (target - nh) // 2
    pad_right = target - nw - pad_left
    pad_bot   = target - nh - pad_top
    img = ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bot), fill=pad_value)
    meta = {"pad_left":pad_left, "pad_top":pad_top, "pad_right":pad_right, "pad_bot":pad_bot,
            "scaled_w":nw, "scaled_h":nh, "orig_w":w, "orig_h":h, "target":target}
    return img, meta

def preprocess_pil(pil_img: Image.Image, img_size=320, use_clahe=False):
    imgL = pil_img.convert("L")
    if use_clahe: imgL = _apply_clahe_gray(imgL)
    if KEEP_ASPECT:
        imgL_pad, meta = _resize_keep_aspect_pad(imgL, img_size, pad_value=128)
    else:
        imgL_pad = imgL.resize((img_size, img_size), Image.BILINEAR)
        meta = {"pad_left":0,"pad_top":0,"pad_right":0,"pad_bot":0,
                "scaled_w":img_size,"scaled_h":img_size,
                "orig_w":imgL.width,"orig_h":imgL.height,"target":img_size}
    tfm = _build_transform(img_size)
    x = tfm(imgL_pad).unsqueeze(0)  # (1,3,H,W)
    return x, meta

# ---------- Tahmin ----------
@torch.no_grad()
def predict(model, pil_img: Image.Image, img_size=320, thr=0.5, n_tta=1, use_clahe=False, device="cpu"):
    model.to(device).eval()
    x, meta = preprocess_pil(pil_img, img_size, use_clahe)
    x = x.to(device)
    logit = model(x)[0]
    p0 = torch.sigmoid(logit).item()

    if n_tta and n_tta > 1:
        tfm_aug = tv.transforms.Compose([
            tv.transforms.Grayscale(3),
            tv.transforms.RandomResizedCrop(img_size, scale=(0.90,1.0), ratio=(0.95,1.05), antialias=True),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        acc = [p0]
        for _ in range(int(n_tta)-1):
            imgL = pil_img.convert("L")
            if use_clahe: imgL = _apply_clahe_gray(imgL)
            if KEEP_ASPECT:
                imgL, _ = _resize_keep_aspect_pad(imgL, img_size, pad_value=128)
            else:
                imgL = imgL.resize((img_size, img_size), Image.BILINEAR)
            xb = tfm_aug(imgL).unsqueeze(0).to(device)
            lg = model(xb)[0]
            acc.append(torch.sigmoid(lg).item())
        p = float(np.mean(acc))
    else:
        p = p0

    label = "fracture" if p >= thr else "normal"
    return p, label, meta

# ---------- App ----------
_model = load_model_dense121(CKPT_PATH)

def infer_gradio(img: Image.Image, thr: float, size: int, use_tta: bool, use_clahe: bool):
    ntta = 4 if use_tta else 1
    p, label, meta = predict(_model, img, img_size=size, thr=thr, n_tta=ntta, use_clahe=use_clahe, device="cpu")
    dbg = (f"pred:{label} | p(fracture)={p:.3f} | thr={thr:.2f} | nTTA={ntta} | "
           f"torch={torch.__version__} | tv={tv.__version__} | py={platform.python_version()} | "
           f"pad=({meta['pad_left']},{meta['pad_top']},{meta['pad_right']},{meta['pad_bot']})")
    # CAM yok: orijinal resmi döndürüyoruz
    return label, float(p), img, dbg

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("**Uyarı:** Bu demo Ar-Ge amaçlıdır; tıbbi tanı için kullanılmaz.**")
    with gr.Row():
        img_in = gr.Image(type="pil", label="X-ray (JPG/PNG)")
        with gr.Column():
            thr = gr.Slider(0.05, 0.95, value=0.45, step=0.01, label="Eşik")
            size = gr.Slider(224, 384, value=DEFAULT_SIZE, step=32, label="Giriş boyutu")
            use_tta = gr.Checkbox(False if DEFAULT_TTA==1 else True, label="TTA")
            use_clahe = gr.Checkbox(DEFAULT_CLAHE, label="CLAHE")
            btn = gr.Button("Tahmin Et", variant="primary")

    label_out = gr.Label(label="Label")
    prob_out  = gr.Number(label="p(fracture)")
    img_out   = gr.Image(label="Görsel (CAM devre dışı)")
    dbg_out   = gr.Textbox(label="Debug", lines=2)

    btn.click(fn=infer_gradio, inputs=[img_in, thr, size, use_tta, use_clahe],
              outputs=[label_out, prob_out, img_out, dbg_out])

if __name__ == "__main__":
    demo.launch()
