"""Train our own real-vs-AI image detector (EfficientNet-B0, transfer learning).

Data: any folder with two sub-folders of images, real/ and ai/ (also accepted: REAL/FAKE, real/fake).
On Kaggle, the "CIFAKE: Real and AI-Generated Synthetic Images" dataset works out of the box, and adding your own
real product photos plus AI product images (e.g. from Image Studio's AI scenes) makes it far more relevant.

    python src/train_ai_detector.py --data /kaggle/input/cifake-real-and-ai-generated-synthetic-images --epochs 3

Saves runs/ai_detector/best.pt (+ metrics.json). The app picks it up automatically.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

REAL, AI = {"real", "REAL", "Real"}, {"ai", "AI", "fake", "FAKE", "Fake", "generated", "synthetic"}
EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect(root):
    items = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in EXT:
            parts = set(p.parts)
            if parts & AI:
                items.append((p, 1))
            elif parts & REAL:
                items.append((p, 0))
    return items


class DS(Dataset):
    def __init__(self, items, train):
        self.items = items
        aug = [transforms.RandomResizedCrop(224, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip()] if train else \
              [transforms.Resize(256), transforms.CenterCrop(224)]
        self.tf = transforms.Compose(aug + [transforms.ToTensor(),
                                            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), torch.tensor(float(y))


def evaluate(m, dl, dev):
    m.eval(); tp = tn = fp = fn = 0
    with torch.no_grad():
        for x, y in dl:
            p = (torch.sigmoid(m(x.to(dev)).squeeze(1)) >= 0.5).float().cpu()
            tp += int(((p == 1) & (y == 1)).sum()); tn += int(((p == 0) & (y == 0)).sum())
            fp += int(((p == 1) & (y == 0)).sum()); fn += int(((p == 0) & (y == 1)).sum())
    n = max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"accuracy": (tp + tn) / n, "precision_ai": prec, "recall_ai": rec,
            "f1_ai": 2 * prec * rec / max(1e-9, prec + rec), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_images", type=int, default=60000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="runs/ai_detector")
    ap.add_argument("--no_pretrained", action="store_true", help="for offline smoke tests only")
    a = ap.parse_args()
    items = collect(a.data)
    random.seed(0); random.shuffle(items); items = items[:a.max_images]
    if len({y for _, y in items}) < 2:
        raise SystemExit("Need both real/ and ai/ (or REAL/FAKE) images under --data.")
    n = len(items); tr, va, te = items[:int(.8 * n)], items[int(.8 * n):int(.9 * n)], items[int(.9 * n):]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = models.efficientnet_b0(weights=None if a.no_pretrained else models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1); m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    dl = lambda it, t: DataLoader(DS(it, t), batch_size=a.batch, shuffle=t, num_workers=2)
    best, out = -1, Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        m.train()
        for i, (x, y) in enumerate(dl(tr, True)):
            opt.zero_grad(); loss = lossf(m(x.to(dev)).squeeze(1), y.to(dev)); loss.backward(); opt.step()
            if i % 100 == 0:
                print(f"epoch {ep + 1} step {i} loss {loss.item():.4f}")
        v = evaluate(m, dl(va, False), dev); print("val", v)
        if v["f1_ai"] > best:
            best = v["f1_ai"]; torch.save({"model": m.state_dict()}, out / "best.pt")
    m.load_state_dict(torch.load(out / "best.pt")["model"])
    t = evaluate(m, dl(te, False), dev); print("test", t)
    ck = torch.load(out / "best.pt"); ck["metrics"] = t; torch.save(ck, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
