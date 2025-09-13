# src/train.py
import argparse, time, math
from pathlib import Path

import torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
import numpy as np

def get_transforms(img_size=384):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.10, contrast=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    return train_tf, eval_tf

def build_model(backbone="densenet121", num_classes=1):
    if backbone.lower() == "densenet121":
        try:
            weights = models.DenseNet121_Weights.DEFAULT
        except Exception:
            weights = None
        m = models.densenet121(weights=weights)
        in_f = m.classifier.in_features
        m.classifier = nn.Linear(in_f, 1 if num_classes == 1 else num_classes)
        return m
    elif backbone.lower() == "resnet50":
        try:
            weights = models.ResNet50_Weights.DEFAULT
        except Exception:
            weights = None
        m = models.resnet50(weights=weights)
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, 1 if num_classes == 1 else num_classes)
        return m
    else:
        raise ValueError("Desteklenen backbone: densenet121 | resnet50")

def epoch_run(model, loader, device, criterion, optimizer=None, scaler=None, num_classes=1):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    tot_loss = 0.0
    y_true, y_prob = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = (labels.float() if num_classes == 1 else labels).to(device)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                logits = model(images).squeeze(1) if num_classes == 1 else model(images)
                loss = criterion(logits, labels if num_classes > 1 else labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad(), torch.amp.autocast('cuda'):
                logits = model(images).squeeze(1) if num_classes == 1 else model(images)
                loss = criterion(logits, labels if num_classes > 1 else labels)

        tot_loss += loss.detach().item() * images.size(0)

        with torch.no_grad():
            if num_classes == 1:
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                y_prob.extend(probs.tolist())
                y_true.extend(labels.detach().cpu().numpy().tolist())
            else:
                probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                y_prob.extend(probs.tolist())
                y_true.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = tot_loss / max(1, len(loader.dataset))
    y_true = np.array(y_true); y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    return avg_loss, f1, auc, (y_true, y_pred, y_prob)

def best_threshold_for_f1(y_true, y_prob):
    # 0.05 adımlarla F1 taraması
    thr, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 19):
        f1 = f1_score(y_true, (y_prob>=t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, thr = f1, t
    return thr, best_f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data/fracture")
    ap.add_argument("--backbone", type=str, default="densenet121")
    ap.add_argument("--num_classes", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img_size", type=int, default=384)
    ap.add_argument("--ckpt", type=str, default="models/fracture_densenet121.pt")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, eval_tf = get_transforms(args.img_size)
    root = Path(args.data_root)
    train_ds = datasets.ImageFolder(root/"train", transform=train_tf)
    val_ds   = datasets.ImageFolder(root/"val",   transform=eval_tf)
    test_ds  = datasets.ImageFolder(root/"test",  transform=eval_tf)

    print("class_to_idx:", train_ds.class_to_idx)
    idx_normal   = train_ds.class_to_idx.get("normal")
    idx_fracture = train_ds.class_to_idx.get("fracture")
    assert idx_normal is not None and idx_fracture is not None, "Klasör adları 'normal' ve 'fracture' olmalı."

    def remap_targets(ds):
        ds.targets = [0 if t == idx_normal else 1 for t in ds.targets]
    remap_targets(train_ds); remap_targets(val_ds); remap_targets(test_ds)

    # Balanced sampling (optional but helpful)
    targets = np.array(train_ds.targets)
    class_sample_count = np.array([(targets==0).sum(), (targets==1).sum()])  # [normal, fracture]
    weights = 1. / class_sample_count
    samples_weight = weights[targets]
    sampler = WeightedRandomSampler(torch.DoubleTensor(samples_weight), len(samples_weight), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=max(8, args.batch_size), shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=max(8, args.batch_size), shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(args.backbone, args.num_classes).to(device)

    pos = sum(train_ds.targets)
    neg = len(train_ds.targets) - pos
    pos_weight = torch.tensor([max(1.0, neg / max(1, pos))], device=device)
    print(f"train counts -> normal:{neg} fracture:{pos} | pos_weight(BCE): {pos_weight.item():.3f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if args.num_classes == 1 else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda')

    best_val = -1.0
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_f1, tr_auc, _ = epoch_run(model, train_loader, device, criterion, optimizer, scaler, args.num_classes)
        val_loss, val_f1, val_auc, (vy_true, vy_pred, vy_prob) = epoch_run(model, val_loader,   device, criterion, None, None, args.num_classes)
        thr, f1_at_thr = best_threshold_for_f1(vy_true, vy_prob)
        print(f"[val] best thr={thr:.2f} | f1@thr={f1_at_thr:.3f}")
        scheduler.step()
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train loss {tr_loss:.4f} f1 {tr_f1:.3f} auc {tr_auc:.3f} || "
              f"val loss {val_loss:.4f} f1 {val_f1:.3f} auc {val_auc:.3f} | "
              f"{time.time()-t0:.1f}s")

        score = val_f1 if not math.isnan(val_f1) else 0.0
        if score > best_val:
            best_val = score
            torch.save({
                "model_state": model.state_dict(),
                "backbone": args.backbone,
                "num_classes": args.num_classes,
                "img_size": args.img_size,
                "class_names": ["normal","fracture"],
                "best_thr": thr,
            }, args.ckpt)
            print(f"→ En iyi model güncellendi: {args.ckpt} (val_f1={val_f1:.3f})")

    print("\n=== TEST ===")
    ckpt = torch.load(args.ckpt, map_location=device)
    best_thr = ckpt.get("best_thr", 0.5)
    model = build_model(ckpt["backbone"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model_state"])

    _, _, _, (y_true, _y_pred_unused, y_prob) = epoch_run(model, test_loader, device, criterion, None, None, args.num_classes)
    y_pred = (np.array(y_prob) >= best_thr).astype(int)
    print(f"Using best_thr={best_thr:.2f}")
    print("Classification report:\n", classification_report(y_true, y_pred, target_names=["normal","fracture"], digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    try:
        print("Test AUC:", roc_auc_score(y_true, y_prob))
    except Exception:
        pass

if __name__ == "__main__":
    main()
