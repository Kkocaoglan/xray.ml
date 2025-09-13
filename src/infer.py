import argparse
from pathlib import Path
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

def get_tf(img_size):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

def build_model(backbone="densenet121", num_classes=1):
    if backbone=="densenet121":
        m = models.densenet121(weights=None)
        in_f = m.classifier.in_features
        m.classifier = nn.Linear(in_f, 1 if num_classes==1 else num_classes)
        return m
    elif backbone=="resnet50":
        m = models.resnet50(weights=None)
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, 1 if num_classes==1 else num_classes)
        return m
    else:
        raise ValueError("unknown backbone")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="densenet121")
    ap.add_argument("--num_classes", type=int, default=1)
    ap.add_argument("--img_size", type=int, default=384)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)

    model = build_model(ckpt.get("backbone", args.backbone), ckpt.get("num_classes", args.num_classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tf = get_tf(ckpt.get("img_size", args.img_size))
    img = Image.open(args.img).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x).squeeze(1)
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob >= 0.5 else 0
    out = {"prob_anomaly": round(prob, 4), "pred": pred, "classes": ["normal","fracture"]}
    print(out)

if __name__ == "__main__":
    main()
