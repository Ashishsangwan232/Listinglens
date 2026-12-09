"""Data loading, cleaning, leakage-safe splitting, and (image, title) pair generation.

Three kinds of mismatched pairs are generated, so the model learns realistic listing errors:
  category : title of a different product type     (photo of sandal, title says "sports shoes")
  colour   : same product type, different colour    (photo of black shirt, title says "navy blue shirt")
  gender   : same product type, different gender    (photo of women's top, title says "men")
Colour/gender negatives are only used when the wrong title actually *states* the wrong value,
so every negative is a genuine contradiction a human could verify.
"""
import os
import random
import re

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def tokens(text: str) -> set:
    return set(re.findall(r"[a-z]+", str(text).lower()))


# ---------------------------------------------------------------- loading & cleaning
def load_table(cfg):
    d = cfg.data_path
    df = pd.read_csv(d / "styles.csv", on_bad_lines="skip")
    report = {"raw_rows": len(df)}

    df = df.dropna(subset=list(cfg.attrs) + ["productDisplayName", "masterCategory"])
    df["productDisplayName"] = df["productDisplayName"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df = df[df["productDisplayName"].str.len() > 0]
    report["after_dropna"] = len(df)

    df["path"] = df["id"].astype(str).map(lambda i: str(d / "images" / f"{i}.jpg"))
    df = df[df["path"].map(os.path.exists)]
    report["after_image_check"] = len(df)

    # drop rare classes; repeat because removing rows for one attribute can make another rare
    for _ in range(3):
        for a in cfg.attrs:
            vc = df[a].value_counts()
            df = df[df[a].isin(vc[vc >= cfg.min_class_count].index)]
    report["after_rare_class_filter"] = len(df)

    if cfg.limit:
        df = df.sample(n=min(cfg.limit, len(df)), random_state=cfg.seed)
    df = df.reset_index(drop=True)
    vocab = {a: sorted(df[a].unique().tolist()) for a in cfg.attrs}
    report["final_rows"] = len(df)
    report["classes"] = {a: len(v) for a, v in vocab.items()}
    return df, vocab, report


# ---------------------------------------------------------------- splitting
def split(df, cfg):
    """~72/14/14 split, stratified by articleType and *grouped by title*:
    products sharing an identical title never land in different splits (prevents leakage)."""
    groups = df["productDisplayName"].str.lower()
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=cfg.seed)
    trva, te = next(outer.split(df, df["articleType"], groups))
    sub = df.iloc[trva]
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=cfg.seed)
    tr, va = next(inner.split(sub, sub["articleType"], groups.iloc[trva]))
    return sub.index[tr].to_numpy(), sub.index[va].to_numpy(), df.index[te].to_numpy()


# ---------------------------------------------------------------- pair generation
def make_pairs(df, cfg, seed):
    """df must be ONE split only, so negatives never borrow titles from another split."""
    rng = random.Random(seed)
    ids = list(df.index)
    title = df["productDisplayName"].to_dict()
    typ, col, gen, mas = (df[c].to_dict() for c in ("articleType", "baseColour", "gender", "masterCategory"))
    tok = {i: tokens(t) for i, t in title.items()}
    by_master = {k: list(v) for k, v in df.groupby("masterCategory").groups.items()}
    by_type = {k: list(v) for k, v in df.groupby("articleType").groups.items()}
    kinds, weights = list(cfg.neg_mix), list(cfg.neg_mix.values())

    def valid(i, j, kind):
        if j == i:
            return False
        if kind == "category":
            return typ[j] != typ[i]
        if kind == "colour":
            cj, ci = tokens(col[j]), tokens(col[i])
            return col[j] != col[i] and cj <= tok[j] and not (ci & tok[j])
        if kind == "gender":
            if gen[i] == gen[j] or "Unisex" in (gen[i], gen[j]):
                return False
            return gen[j].lower() in tok[j] and gen[i].lower() not in tok[j]
        raise ValueError(kind)

    def pool(i, kind):
        if kind == "category":
            return by_master[mas[i]] if rng.random() < 0.7 else ids   # 70% hard negatives
        return by_type[typ[i]]

    rows = []
    for i in ids:
        rows.append((i, title[i], 1, "none"))
        for _ in range(cfg.neg_per_pos):
            kind = rng.choices(kinds, weights)[0]
            for k in dict.fromkeys((kind, "category")):      # fall back to category if no valid partner
                p, hit = pool(i, k), None
                for _ in range(30):
                    j = rng.choice(p)
                    if valid(i, j, k):
                        hit = j
                        break
                if hit is not None:
                    rows.append((i, title[hit], 0, k))
                    break
    return pd.DataFrame(rows, columns=["idx", "title", "match", "neg_type"])


# ---------------------------------------------------------------- transforms & dataset
def build_transforms(img_size):
    train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),   # no hue/saturation: colour is a label
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    evaluate = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return train, evaluate


class PairDataset(Dataset):
    def __init__(self, pairs, df, vocab, tokenizer, tf, cfg):
        self.p = pairs.reset_index(drop=True)
        self.df, self.tok, self.tf, self.cfg = df, tokenizer, tf, cfg
        self.lab = {a: {v: k for k, v in enumerate(vocab[a])} for a in cfg.attrs}

    def __len__(self):
        return len(self.p)

    def __getitem__(self, k):
        idx, title, match, _ = self.p.iloc[k]
        row = self.df.loc[idx]
        img = self.tf(Image.open(row["path"]).convert("RGB"))
        enc = self.tok(title, padding="max_length", truncation=True, max_length=self.cfg.max_len, return_tensors="pt")
        item = {"image": img, "input_ids": enc["input_ids"][0], "attention_mask": enc["attention_mask"][0],
                "match": torch.tensor(float(match))}
        for a in self.cfg.attrs:
            item[a] = torch.tensor(self.lab[a][row[a]])
        return item
