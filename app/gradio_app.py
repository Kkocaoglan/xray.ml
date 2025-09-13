import os, numpy as np, cv2, gradio as gr
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CKPT = os.environ.get("XRAY_CKPT", "models/fracture_densenet121.pt")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_model():
    m = models.densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    return m

ckpt  = torch.load(CKPT, map_location=dev, weights_only=False)
model = build_model().to(dev); model.load_state_dict(ckpt["model_state"]); model.eval()
DEFAULT_THR = float(ckpt.get("best_thr", 0.45))

def tf(img_size=256):
    return transforms.Compose([
        transforms.Grayscale(3),
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def clahe_rgb(pil):
    g = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2GRAY)
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(g)
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_GRAY2RGB))

def predict(img: Image.Image, thr: float, img_size:int, tta:bool, use_clahe:bool):
    if img is None:
        return {"fracture":0.0,"normal":1.0}, "Görüntü yükleyin."
    if use_clahe: img = clahe_rgb(img)
    tfm = tf(img_size)
    views = [img] + ([img.transpose(Image.FLIP_LEFT_RIGHT),
                      img.rotate(90, expand=True), img.rotate(270, expand=True)] if tta else [])
    probs=[]
    for im in views:
        x=tfm(im).unsqueeze(0).to(dev)
        with torch.no_grad(): probs.append(torch.sigmoid(model(x)).item())
    p=float(np.mean(probs)); pred="fracture" if p>=thr else "normal"
    return {"fracture":p,"normal":1-p}, f"pred:{pred} | p(fracture)={p:.3f} | thr={thr:.2f} | nTTA={len(views)}"

with gr.Blocks(title="X-Ray Fracture Classifier (MVP)") as demo:
    gr.Markdown("**Uyarı:** Yalnızca Ar-Ge amaçlıdır; tıbbi tanı için kullanılmaz.")
    with gr.Row():
        img = gr.Image(type="pil", label="X-ray (JPG/PNG)")
        thr = gr.Slider(0.05,0.95,value=DEFAULT_THR,step=0.01,label="Eşik")
    with gr.Row():
        img_size = gr.Slider(224,384,value=256,step=32,label="Giriş boyutu")
        tta = gr.Checkbox(value=True,label="TTA")
        clahe = gr.Checkbox(value=True,label="CLAHE")
    btn = gr.Button("Tahmin Et")
    out1, out2 = gr.Label(num_top_classes=2), gr.Textbox()
    btn.click(predict,[img,thr,img_size,tta,clahe],[out1,out2])

if __name__ == "__main__":
    demo.launch()
