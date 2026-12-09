"""Exploratory data analysis -> reports/eda/ (charts + summary.json). Run before training.

    python src/eda.py
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from config import get_config
from data import load_table, make_pairs, split, tokens
from utils import save_json


def bar(series, title, path, top=25):
    vc = series.value_counts().head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(vc))))
    ax.barh(vc.index.astype(str), vc.values, color="#4C78A8")
    for y, v in enumerate(vc.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8)
    ax.set_title(title); ax.set_xlabel("products")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    cfg = get_config(argv)
    out = Path("reports/eda")
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg.data_path / "styles.csv", on_bad_lines="skip")
    df, vocab, report = load_table(cfg)
    summary = {"cleaning": report,
               "missing_values_raw": raw.isna().sum()[lambda s: s > 0].to_dict(),
               "duplicate_titles": int(df["productDisplayName"].str.lower().duplicated().sum())}

    for col in ("masterCategory", "subCategory", "articleType", "baseColour", "gender", "usage", "season"):
        if col in df:
            bar(df[col], f"{col} distribution (after cleaning)", out / f"dist_{col}.png")
    imbalance = {a: round(df[a].value_counts().max() / df[a].value_counts().min(), 1) for a in cfg.attrs}
    summary["imbalance_ratio_max_over_min"] = imbalance

    # titles
    words = df["productDisplayName"].str.split().str.len()
    summary["title_words"] = {"mean": round(words.mean(), 2), "p95": int(words.quantile(.95)), "max": int(words.max())}
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(words, bins=range(1, int(words.max()) + 2), color="#F58518")
    ax.set(title="Title length (words)", xlabel="words", ylabel="products")
    fig.tight_layout(); fig.savefig(out / "title_length.png", dpi=150); plt.close(fig)
    vocab_counts = Counter(w for t in df["productDisplayName"] for w in tokens(t))
    summary["top_title_words"] = vocab_counts.most_common(30)
    summary["title_mentions"] = {   # how often titles state each attribute -> how detectable each error is
        "colour": round(np.mean([tokens(c) <= tokens(t) for c, t in zip(df.baseColour, df.productDisplayName)]), 3),
        "gender": round(np.mean([g.lower() in tokens(t) for g, t in zip(df.gender, df.productDisplayName)]), 3)}

    # images
    sample = df.sample(min(500, len(df)), random_state=cfg.seed)
    sizes = Counter(Image.open(p).size for p in sample["path"])
    summary["image_sizes_sample"] = {f"{w}x{h}": n for (w, h), n in sizes.most_common(5)}
    grid = df.groupby("articleType").head(1).sample(min(24, df.articleType.nunique()), random_state=cfg.seed)
    fig, axes = plt.subplots(4, 6, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, grid.iterrows()):
        ax.imshow(Image.open(r["path"]).convert("RGB"))
        ax.set_title(f"{r['articleType']}\n{r['baseColour']} / {r['gender']}", fontsize=8)
    fig.suptitle("Sample products (one per article type)"); fig.tight_layout()
    fig.savefig(out / "sample_grid.png", dpi=130); plt.close(fig)

    # splits & generated pairs
    tr, va, te = split(df, cfg)
    summary["split_products"] = {"train": len(tr), "val": len(va), "test": len(te)}
    p = make_pairs(df.loc[tr], cfg, cfg.seed)
    summary["train_pairs"] = {"total": len(p), **p["neg_type"].value_counts().to_dict()}
    shared = len(set(df.loc[tr, "productDisplayName"].str.lower()) & set(df.loc[te, "productDisplayName"].str.lower()))
    summary["leakage_check_shared_titles_train_test"] = shared
    ex = p[p.match == 0].groupby("neg_type").head(3).merge(df[["productDisplayName"]], left_on="idx", right_index=True)
    summary["negative_examples"] = [{"type": r.neg_type, "real_title": r.productDisplayName, "shown_title": r.title}
                                    for r in ex.itertuples()]

    save_json(summary, out / "summary.json")
    for k, v in summary.items():
        if k not in ("top_title_words", "negative_examples"):
            print(f"{k}: {v}")
    print("\nexample mismatched pairs:")
    for e in summary["negative_examples"]:
        print(f"  [{e['type']:8}] real: {e['real_title']!r:55} shown: {e['shown_title']!r}")
    print(f"\ncharts saved to {out.resolve()}")


if __name__ == "__main__":
    main()
