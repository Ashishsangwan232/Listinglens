"""Train + evaluate one experiment. Everything it produces goes to runs/<run_name>/:
    config.json, data_report.json, splits.json, history.csv, best.pt,
    metrics.json (test), report.txt, confusion_matrix.png, roc_pr_curves.png, curves.png

    python src/train.py                                   # main model
    python src/train.py --run_name concat --fusion concat # ablation
"""
import csv
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from config import get_config
from data import PairDataset, build_transforms, load_table, make_pairs, split
from evaluate import (attr_metrics, best_threshold, match_metrics, measure_latency, predict_loader,
                      report_text, save_plots)
from models import ListingChecker
from utils import count_params, device, save_json, seed_everything


def loader(df_all, ids, cfg, vocab, tok, tf, seed, shuffle):
    pairs = make_pairs(df_all.loc[ids], cfg, seed)
    ds = PairDataset(pairs, df_all, vocab, tok, tf, cfg)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers,
                    pin_memory=torch.cuda.is_available(), drop_last=shuffle,
                    persistent_workers=False)
    return dl, pairs


def evaluate_split(model, dl, pairs, dev, cfg, vocab, threshold=None):
    r = predict_loader(model, dl, dev, cfg.attrs, cfg.amp)
    th = best_threshold(r["y"], r["prob"]) if threshold is None else threshold
    m = {**match_metrics(r["y"], r["prob"], th, pairs["neg_type"].values), **attr_metrics(r, vocab)}
    return m, r


def plot_history(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], "o-", label="train loss")
    ax[0].set(xlabel="epoch", title="Training loss"); ax[0].legend()
    for k in ("val_pr_auc_mismatch", "val_mismatch_f1", "val_articleType_acc", "val_baseColour_acc", "val_gender_acc"):
        ax[1].plot(ep, [h[k] for h in hist], "o-", label=k.replace("val_", ""))
    ax[1].set(xlabel="epoch", title="Validation metrics", ylim=(0, 1)); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    cfg = get_config(argv)
    seed_everything(cfg.seed)
    dev = device()
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    save_json(cfg.to_dict(), out / "config.json")
    print(f"[{cfg.run_name}] device={dev} data={cfg.data_path}")

    # ---------------- data
    df, vocab, data_report = load_table(cfg)
    tr, va, te = split(df, cfg)
    data_report["split_products"] = {"train": len(tr), "val": len(va), "test": len(te)}
    save_json(data_report, out / "data_report.json")
    save_json({"train": df.loc[tr, "id"].tolist(), "val": df.loc[va, "id"].tolist(),
               "test": df.loc[te, "id"].tolist()}, out / "splits.json")
    print("data:", data_report)

    tok = AutoTokenizer.from_pretrained(cfg.text_backbone)
    tok.save_pretrained(out / "text_encoder")       # so inference works offline
    tf_train, tf_eval = build_transforms(cfg.img_size)
    dl_va, p_va = loader(df, va, cfg, vocab, tok, tf_eval, cfg.seed + 1000, False)
    dl_te, p_te = loader(df, te, cfg, vocab, tok, tf_eval, cfg.seed + 2000, False)

    # ---------------- model
    model = ListingChecker(cfg, vocab).to(dev)
    model.txt_enc.config.save_pretrained(out / "text_encoder")
    n_params = count_params(model)
    print(f"params: {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.weight_decay)
    steps_per_epoch = (len(tr) * (1 + cfg.neg_per_pos)) // cfg.batch_size
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * steps_per_epoch * cfg.epochs),
                                            steps_per_epoch * cfg.epochs)
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best, bad_epochs, hist = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        # fresh negatives every epoch = more variety, less memorisation
        dl_tr, _ = loader(df, tr, cfg, vocab, tok, tf_train, cfg.seed + epoch, True)
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for step, b in enumerate(dl_tr):
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with torch.autocast(dev.type, enabled=use_amp):
                o = model(b["image"], b["input_ids"], b["attention_mask"])
                loss = bce(o["match"].float(), b["match"])
                loss = loss + cfg.attr_loss_weight * sum(ce(o[a].float(), b[a]) for a in cfg.attrs)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(b["match"]); n += len(b["match"])
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(dl_tr)} loss {loss.item():.4f}", flush=True)

        vm, _ = evaluate_split(model, dl_va, p_va, dev, cfg, vocab)
        row = {"epoch": epoch, "train_loss": tot / max(n, 1), "minutes": (time.time() - t0) / 60,
               **{f"val_{k}": v for k, v in vm.items()}}
        hist.append(row)
        print(f"epoch {epoch}: loss={row['train_loss']:.4f} val PR-AUC={vm['pr_auc_mismatch']:.4f} "
              f"mismatch-F1={vm['mismatch_f1']:.4f} type={vm['articleType_acc']:.3f} "
              f"colour={vm['baseColour_acc']:.3f} gender={vm['gender_acc']:.3f} ({row['minutes']:.1f} min)", flush=True)

        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)

        if vm["pr_auc_mismatch"] > best:
            best, bad_epochs = vm["pr_auc_mismatch"], 0
            torch.save({"state": model.state_dict(), "vocab": vocab, "config": cfg.to_dict(),
                        "threshold": vm["threshold"], "epoch": epoch}, out / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"early stopping at epoch {epoch}")
                break
    plot_history(hist, out / "curves.png")

    # ---------------- final test (threshold chosen on validation, never on test)
    ck = torch.load(out / "best.pt", map_location=dev)
    model.load_state_dict(ck["state"])
    tm, r = evaluate_split(model, dl_te, p_te, dev, cfg, vocab, threshold=ck["threshold"])
    tm.update({"run_name": cfg.run_name, "image_backbone": cfg.image_backbone, "text_backbone": cfg.text_backbone,
               "fusion": cfg.fusion, "frozen": cfg.freeze_backbones, "best_epoch": ck["epoch"],
               "params_m": n_params / 1e6, "latency_ms": measure_latency(model, dev, cfg),
               "latency_device": dev.type, "test_pairs": len(p_te),
               "model_size_mb": (out / "best.pt").stat().st_size / 1e6})
    save_json(tm, out / "metrics.json")
    (out / "report.txt").write_text(report_text(r["y"], r["prob"], ck["threshold"], r, vocab), encoding="utf-8")
    save_plots(r["y"], r["prob"], ck["threshold"], out, cfg.run_name)
    print("TEST:", {k: round(v, 4) if isinstance(v, float) else v for k, v in tm.items()})
    return tm


if __name__ == "__main__":
    main()
