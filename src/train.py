import argparse, os, random
from pathlib import Path
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

IMNET_MEAN=[0.485,0.456,0.406]; IMNET_STD=[0.229,0.224,0.225]

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--backbone", type=str, default="efficientnet_b3")
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--img_size", type=int, default=380)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--freeze_backbone_epochs", type=int, default=1)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", type=str, default="/content/models/model.pt")
    p.add_argument("--resume_ckpt", type=str, default=None)
    p.add_argument("--patience", type=int, default=4)
    return p.parse_args()

def set_seed(s): random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def build_tfms(sz):
    to3 = transforms.Grayscale(num_output_channels=3)
    train = transforms.Compose([
        transforms.Resize(int(sz*1.1)),
        transforms.RandomResizedCrop(sz, scale=(0.8,1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(7),
        transforms.RandomPerspective(0.10, p=0.3),
        transforms.ColorJitter(0.12,0.12),
        to3, transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    val = transforms.Compose([
        transforms.Resize(sz), transforms.CenterCrop(sz),
        to3, transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    return train, val

def build_model(name, num_classes): return timm.create_model(name, pretrained=True, num_classes=num_classes)

def load_extra(model, path):
    if not path: return
    p=Path(path); 
    if not p.exists(): raise FileNotFoundError(f"resume_ckpt yok: {path}")
    print(f"[INFO] Yükleniyor: {p}")
    obj=torch.load(str(p), map_location="cpu", weights_only=False)
    state=obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    clean={}
    for k,v in state.items():
        if k.startswith("module."): k=k[7:]
        if k.startswith("model."):  k=k[6:]
        clean[k]=v
    model.load_state_dict(clean, strict=False)

def freeze_backbone(model, freeze):
    head=("classifier","fc","head")
    for n,p in model.named_parameters():
        p.requires_grad = (any(h in n for h in head)) or (not freeze)

def run():
    args=get_args(); set_seed(args.seed)
    tr_tfm, va_tfm = build_tfms(args.img_size)
    root=Path(args.data_root)
    train_ds=datasets.ImageFolder(str(root/"train"), transform=tr_tfm)
    val_dir=root/"val"
    if not val_dir.is_dir() and (root/"valid").is_dir(): val_dir=root/"valid"
    val_ds=datasets.ImageFolder(str(val_dir), transform=va_tfm)

    print(f"[INFO] classes: {train_ds.classes}")
    print(f"[INFO] #train={len(train_ds)} | #val={len(val_ds)}")

    train_ld=DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=args.num_workers, pin_memory=True)
    val_ld  =DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    dev="cuda" if torch.cuda.is_available() else "cpu"
    model=build_model(args.backbone, args.num_classes).to(dev)
    if args.resume_ckpt: load_extra(model, args.resume_ckpt)

    # class weights
    cnt=[0]*args.num_classes
    for _,y in train_ds.samples: cnt[y]+=1
    tot=sum(cnt); inv=[tot/max(c,1) for c in cnt]
    w=torch.tensor(inv, dtype=torch.float32, device=dev)

    crit=nn.CrossEntropyLoss(label_smoothing=0.05, weight=w)
    opt =optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    sch =optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler=torch.cuda.amp.GradScaler(enabled=(args.amp and dev=="cuda"))

    best=0.0; best_p=Path(args.ckpt); last_p=best_p.with_name(best_p.stem+"_last.pt")
    best_p.parent.mkdir(parents=True, exist_ok=True)
    no_imp=0

    for e in range(args.epochs):
        print(f"\n===== Epoch {e+1}/{args.epochs} =====")
        freeze_backbone(model, e < args.freeze_backbone_epochs)
        # train
        model.train(); tl=0.0; tr=0; seen=0
        for x,y in train_ld:
            x,y=x.to(dev,non_blocking=True), y.to(dev,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                with torch.cuda.amp.autocast():
                    out=model(x); loss=crit(out,y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                out=model(x); loss=crit(out,y); loss.backward(); opt.step()
            tl+=loss.item()*x.size(0); tr+=(out.argmax(1)==y).sum().item(); seen+=x.size(0)
        tl/=max(1,seen); ta=tr/max(1,seen)
        print(f"[TRAIN] loss={tl:.4f} acc={ta:.4f}")

        # val
        model.eval(); vl=0.0; vr=0; vs=0
        with torch.no_grad():
            for x,y in val_ld:
                x,y=x.to(dev), y.to(dev)
                o=model(x); l=crit(o,y)
                vl+=l.item()*x.size(0); vr+=(o.argmax(1)==y).sum().item(); vs+=x.size(0)
        vl/=max(1,vs); va=vr/max(1,vs); sch.step()
        print(f"[VAL]   loss={vl:.4f} acc={va:.4f} | lr={sch.get_last_lr()[0]:.2e}")

        torch.save(model.state_dict(), str(last_p))
        if va >= best:
            best=va; no_imp=0; torch.save(model.state_dict(), str(best_p))
            print(f"[INFO] best↗ {best:.4f} -> {best_p}")
        else:
            no_imp+=1
            if no_imp>=args.patience:
                print(f"[EARLY STOP] patience={args.patience}")
                break
    print(f"\n[DONE] best_acc={best:.4f} | best={best_p} | last={last_p}")

if __name__=="__main__": run()
