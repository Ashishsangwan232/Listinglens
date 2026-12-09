"""Calibrate the app's safety settings on the real test set (run once on Kaggle after training).

Measures, on test products the model never saw:
  * the plain-background score of real catalogue photos -> sets the photo-check cut-off so that
    ~99% of genuine catalogue photos pass;
  * how accuracy changes as the "not sure" band around the threshold widens -> picks the smallest
    band that brings accuracy on the confident answers to the target (default 97%), and reports
    how many listings would be marked "not sure" (coverage).
Writes runs/<run>/calibration.json, which predict.Checker loads automatically.

    python src/calibrate.py --run_name fusion_effb0_distilbert
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from config import Config
from data import PairDataset, build_transforms, load_table, make_pairs, split
from evaluate import predict_loader
from models import ListingChecker
from predict import plain_border_ratio
from utils import device, save_json, seed_everything


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="fusion_effb0_distilbert")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--target_accuracy", type=float, default=0.97)
    ap.add_argument("--photo_pass_rate", type=float, default=0.99)
    ap.add_argument("--max_unsure_share", type=float, default=0.10,
                    help="never mark more than this share of listings 'not sure'")
    a = ap.parse_args(argv)

    run = Path(a.out_dir) / a.run_name
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"]); cfg.num_workers = 2
    seed_everything(cfg.seed)
    dev = device()
    df, vocab, _ = load_table(cfg)
    _, va, te = split(df, cfg)

    # 1) photo check on real catalogue photos
    ratios = np.array([plain_border_ratio(Image.open(p)) for p in df.loc[te, "path"]])
    raw_cut = float(np.quantile(ratios, 1 - a.photo_pass_rate))
    cut = min(max(raw_cut, 0.55), 0.70)   # never so low that noise (~0.38-0.48 after JPEG) passes
    photo = {"min_plain_border": round(cut, 3), "raw_quantile_cut": round(raw_cut, 3),
             "share_of_test_photos_passing": round(float((ratios >= cut).mean()), 4),
             "percentiles": {f"p{q}": round(float(np.percentile(ratios, q)), 3) for q in (0.5, 1, 5, 10, 25, 50)}}
    print("photo check:", photo)

    # 2) "not sure" band, chosen on VALIDATION, reported on TEST
    model = ListingChecker(cfg, vocab).to(dev).eval()
    model.load_state_dict(ck["state"])
    tok = AutoTokenizer.from_pretrained(cfg.text_backbone)
    _, tf = build_transforms(cfg.img_size)
    th = ck["threshold"]

    def scores(ids, seed):
        pairs = make_pairs(df.loc[ids], cfg, seed)
        dl = DataLoader(PairDataset(pairs, df, vocab, tok, tf, cfg), batch_size=128, num_workers=cfg.num_workers)
        r = predict_loader(model, dl, dev, cfg.attrs, cfg.amp)
        return r["prob"], r["y"]

    pv, yv = scores(va, cfg.seed + 1000)
    pt, yt = scores(te, cfg.seed + 2000)

    def at(p, y, m):
        keep = np.abs(p - th) >= m
        acc = float(((p[keep] >= th).astype(int) == y[keep]).mean()) if keep.any() else float("nan")
        return {"margin": m, "accuracy_when_sure": round(acc, 4), "share_marked_unsure": round(1 - keep.mean(), 4)}

    grid = [round(m, 3) for m in np.arange(0, 0.31, 0.02)]
    val_table = [at(pv, yv, m) for m in grid]
    allowed = [r for r in val_table if r["share_marked_unsure"] <= a.max_unsure_share]
    hit = [r for r in allowed if r["accuracy_when_sure"] >= a.target_accuracy]
    chosen = (hit[0] if hit else allowed[-1])["margin"]   # smallest band reaching the target, else widest allowed
    test_row = at(pt, yt, chosen)
    print(f"unsure margin {chosen}: test accuracy when sure {test_row['accuracy_when_sure']}, "
          f"{test_row['share_marked_unsure']:.1%} of listings marked 'not sure'")

    out = {"threshold": th, "unsure_margin": chosen, "target_accuracy": a.target_accuracy,
           "test_at_chosen_margin": test_row, "test_without_margin": at(pt, yt, 0.0),
           "validation_table": val_table, "photo_check": photo}
    save_json(out, run / "calibration.json")
    print(json.dumps({k: out[k] for k in ("unsure_margin", "test_at_chosen_margin", "test_without_margin")}, indent=1))


if __name__ == "__main__":
    main()
