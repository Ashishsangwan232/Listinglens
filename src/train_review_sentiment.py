"""Fine-tune a multilingual review-sentiment model (positive / neutral / negative).

Data: a CSV with a review text column and either a sentiment column or a 1-5 star rating column. On Kaggle,
"Flipkart Product reviews with sentiment" works out of the box (columns Review/Summary, Rate, Sentiment).
Hindi and Hinglish reviews are handled because the base model is multilingual.

    python src/train_review_sentiment.py --csv /kaggle/input/<dataset>/<file>.csv --epochs 2

Saves runs/review_sentiment/ (model + tokenizer + metrics.json). The app picks it up automatically.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["negative", "neutral", "positive"]


def load(csv):
    df = pd.read_csv(csv, encoding_errors="ignore")
    cols = {c.lower(): c for c in df.columns}
    text_cols = [cols[c] for c in ("review", "summary", "review_text", "text", "reviews", "content") if c in cols]
    if not text_cols:
        raise SystemExit(f"No review text column found in {list(df.columns)}")
    text = df[text_cols].fillna("").astype(str).agg(". ".join, axis=1).str.strip(". ")
    if "sentiment" in cols:
        lab = df[cols["sentiment"]].astype(str).str.lower().map(lambda s: 2 if s.startswith("pos") else 0 if s.startswith("neg") else 1)
    else:
        rc = next((cols[c] for c in ("rate", "rating", "stars", "score") if c in cols), None)
        if rc is None:
            raise SystemExit("Need a 'Sentiment' or a 1-5 'Rate'/'Rating' column.")
        r = pd.to_numeric(df[rc], errors="coerce")
        lab = r.map(lambda v: 0 if v <= 2 else 1 if v == 3 else 2)
    d = pd.DataFrame({"text": text, "label": lab}).dropna()
    d = d[d.text.str.len() > 2].drop_duplicates("text")
    return d.sample(frac=1, random_state=0)


class DS(Dataset):
    def __init__(self, df, tok):
        self.enc = tok(df.text.tolist(), truncation=True, max_length=128, padding="max_length", return_tensors="pt")
        self.y = torch.tensor(df.label.astype(int).values)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}, self.y[i]


def evaluate(m, dl, dev):
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            P += m(**{k: v.to(dev) for k, v in x.items()}).logits.argmax(1).cpu().tolist(); Y += y.tolist()
    P, Y = np.array(P), np.array(Y)
    f1 = []
    for c in range(3):
        tp = ((P == c) & (Y == c)).sum(); fp = ((P == c) & (Y != c)).sum(); fn = ((P != c) & (Y == c)).sum()
        pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn); f1.append(2 * pr * rc / max(1e-9, pr + rc))
    return {"accuracy": float((P == Y).mean()), "macro_f1": float(np.mean(f1)), "f1_per_class": dict(zip(LABELS, map(float, f1))), "n": int(len(Y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--model", default="distilbert-base-multilingual-cased"); ap.add_argument("--max_rows", type=int, default=120000)
    ap.add_argument("--out", default="runs/review_sentiment")
    a = ap.parse_args()
    df = load(a.csv).head(a.max_rows)
    n = len(df); tr, va, te = df[:int(.8 * n)], df[int(.8 * n):int(.9 * n)], df[int(.9 * n):]
    print("rows", n, "label counts", df.label.value_counts().to_dict())
    tok = AutoTokenizer.from_pretrained(a.model)
    m = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, id2label=dict(enumerate(LABELS)),
                                                           label2id={l: i for i, l in enumerate(LABELS)})
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev)
    # class weights: review data is mostly positive
    w = torch.tensor(1 / np.bincount(tr.label.astype(int), minlength=3).clip(1), dtype=torch.float)
    lossf = torch.nn.CrossEntropyLoss(weight=(w / w.sum() * 3).to(dev))
    dtr = DataLoader(DS(tr, tok), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-5, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * len(dtr) * a.epochs), len(dtr) * a.epochs)
    best, out = -1, Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        m.train()
        for i, (x, y) in enumerate(dtr):
            opt.zero_grad()
            loss = lossf(m(**{k: v.to(dev) for k, v in x.items()}).logits, y.to(dev))
            loss.backward(); opt.step(); sch.step()
            if i % 200 == 0:
                print(f"epoch {ep + 1} step {i}/{len(dtr)} loss {loss.item():.4f}")
        v = evaluate(m, DataLoader(DS(va, tok), batch_size=64), dev); print("val", v)
        if v["macro_f1"] > best:
            best = v["macro_f1"]; m.save_pretrained(out); tok.save_pretrained(out)
    m = AutoModelForSequenceClassification.from_pretrained(out).to(dev)
    t = evaluate(m, DataLoader(DS(te, tok), batch_size=64), dev); print("test", t)
    (out / "metrics.json").write_text(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
