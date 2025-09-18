import torch, timm, numpy as np
@torch.no_grad()
def predict_probs(model, loader, device="cuda", tta=True):
    out=[]
    for xb,_ in loader:
        xb = xb.to(device)
        p  = torch.softmax(model(xb),1)[:,1]
        if tta:
            xbf = torch.flip(xb, dims=[3]); pf  = torch.softmax(model(xbf),1)[:,1]
            p   = (p+pf)/2
        out += p.detach().cpu().tolist()
    return np.array(out)
def load_timm(backbone, ckpt, num_classes=2, device="cuda"):
    m = timm.create_model(backbone, pretrained=False, num_classes=num_classes).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    m.load_state_dict(sd, strict=False); m.eval()
    return m
