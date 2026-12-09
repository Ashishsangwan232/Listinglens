"""Baselines the main model must beat. Both use the SAME test pairs as the trained run.

1. rule      : image attribute classifier + keyword check
               ("model says the photo is a black sandal; does the title say black / sandal?")
               -> shows whether learning the image-text interaction beats hand-written rules.
2. clip      : CLIP zero-shot image-text similarity (openai/clip-vit-base-patch32), no training
               -> a strong off-the-shelf multimodal benchmark.

    python src/baselines.py --run_name fusion_effb0_distilbert            # both
    python src/baselines.py --run_name fusion_effb0_distilbert --which rule
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from config import Config
from data import build_transforms, load_table, make_pairs, split, tokens
from evaluate import best_threshold, match_metrics, save_plots
from models import ListingChecker
from utils import device, save_json, seed_everything


def type_keyword(article_type):
    w = article_type.lower().split()[-1]
    w = w[:-2] if w.endswith(("ches", "shes", "sses")) else w[:-1] if w.endswith("s") and not w.endswith("ss") else w
    return w.replace("-", "")


def rule_score(title, attr_probs, vocab, min_conf=0.5):
    """Returns P(match): 1 - confidence of the strongest contradiction found."""
    flat = "".join(re.findall(r"[a-z]+", title.lower()))
    tk = tokens(title)
    worst = 0.0
    for a, probs in attr_probs.items():
        k = int(np.argmax(probs)); conf = float(probs[k]); v = vocab[a][k]
        if conf < min_conf:
            continue
        if a == "articleType":
            ok = type_keyword(v) in flat
        elif a == "baseColour":
            ok = tokens(v) <= tk
        else:  # gender
            ok = v == "Unisex" or v.lower() in tk
        if not ok:
            worst = max(worst, conf)
    return 1.0 - worst


@torch.no_grad()
def run_rule(cfg, ck, df, vocab, va, te, dev):
    model = ListingChecker(cfg, vocab).to(dev).eval()
    model.load_state_dict(ck["state"])
    _, tf = build_transforms(cfg.img_size)

    def attr_probs_for(ids):
        out = {}
        for s in range(0, len(ids), 128):
            chunk = ids[s:s + 128]
            x = torch.stack([tf(Image.open(df.at[i, "path"]).convert("RGB")) for i in chunk]).to(dev)
            f = model.encode_image(x)
            for a in cfg.attrs:
                p = model.attr_heads[a](f).softmax(1).cpu().numpy()
                for i, row in zip(chunk, p):
                    out.setdefault(i, {})[a] = row
        return out

    res = {}
    for name, ids, seed in (("val", va, cfg.seed + 1000), ("test", te, cfg.seed + 2000)):
        pairs = make_pairs(df.loc[ids], cfg, seed)
        ap = attr_probs_for(list(pairs["idx"].unique()))
        p = np.array([rule_score(t, ap[i], vocab) for i, t in zip(pairs["idx"], pairs["title"])])
        res[name] = (pairs, p)
    return res


def _feat(x):
    """transformers 4.x returns a tensor, newer versions may return an output object."""
    if torch.is_tensor(x):
        return x
    for k in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(x, k, None) is not None:
            return getattr(x, k)
    raise TypeError(type(x))


@torch.no_grad()
def run_clip(cfg, df, va, te, dev, name="openai/clip-vit-base-patch32"):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(name).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(name)
    res = {}
    for split_name, ids, seed in (("val", va, cfg.seed + 1000), ("test", te, cfg.seed + 2000)):
        pairs = make_pairs(df.loc[ids], cfg, seed)
        img_emb = {}
        uniq = list(pairs["idx"].unique())
        for s in range(0, len(uniq), 128):
            chunk = uniq[s:s + 128]
            ims = [Image.open(df.at[i, "path"]).convert("RGB") for i in chunk]
            e = _feat(model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev)))
            e = torch.nn.functional.normalize(e, dim=-1).cpu()
            img_emb.update(dict(zip(chunk, e)))
        sims = []
        titles = pairs["title"].tolist()
        for s in range(0, len(titles), 256):
            t = proc(text=[f"a photo of {x}" for x in titles[s:s + 256]], return_tensors="pt",
                     padding=True, truncation=True).to(dev)
            e = torch.nn.functional.normalize(_feat(model.get_text_features(**t)), dim=-1).cpu()
            ie = torch.stack([img_emb[i] for i in pairs["idx"].iloc[s:s + 256]])
            sims.append((ie * e).sum(1))
        sim = torch.cat(sims).numpy()
        res[split_name] = (pairs, sim)
    # map cosine similarity to [0,1] using val min/max so thresholds are comparable
    lo, hi = res["val"][1].min(), res["val"][1].max()
    return {k: (pr, np.clip((s - lo) / (hi - lo + 1e-9), 0, 1)) for k, (pr, s) in res.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="fusion_effb0_distilbert")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--which", default="rule,clip")
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    a = ap.parse_args(argv)

    ck = torch.load(Path(a.out_dir) / a.run_name / "best.pt", map_location="cpu")
    cfg = Config.from_dict(ck["config"])
    cfg.out_dir = a.out_dir
    seed_everything(cfg.seed)
    dev = device()
    df, vocab, _ = load_table(cfg)
    _, va, te = split(df, cfg)

    for which in a.which.split(","):
        if which == "rule":
            res = run_rule(cfg, ck, df, vocab, va, te, dev)
        elif which == "clip":
            res = run_clip(cfg, df, va, te, dev, a.clip_model)
        else:
            raise ValueError(which)
        (pv, sv), (pt, st) = res["val"], res["test"]
        th = best_threshold(pv["match"].values, sv)
        m = match_metrics(pt["match"].values, st, th, pt["neg_type"].values)
        m.update({"run_name": f"baseline_{which}", "image_backbone": "-", "text_backbone": "-",
                  "fusion": which, "test_pairs": len(pt)})
        out = Path(a.out_dir) / f"baseline_{which}"
        save_json(m, out / "metrics.json")
        save_plots(pt["match"].values, st, th, out, f"baseline_{which}")
        print(f"baseline_{which}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})


if __name__ == "__main__":
    main()
