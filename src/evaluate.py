"""Metrics and plots shared by training, baselines and the comparison table."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)


@torch.no_grad()
def predict_loader(model, loader, dev, attrs, amp=False):
    model.eval()
    probs, ys = [], []
    a_pred = {a: [] for a in attrs}
    a_true = {a: [] for a in attrs}
    for b in loader:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            out = model(b["image"], b["input_ids"], b["attention_mask"])
        probs.append(torch.sigmoid(out["match"].float()).cpu())
        ys.append(b["match"].cpu())
        for a in attrs:
            a_pred[a].append(out[a].argmax(1).cpu()); a_true[a].append(b[a].cpu())
    cat = lambda xs: torch.cat(xs).numpy()
    return {"prob": cat(probs), "y": cat(ys).astype(int),
            "attr_pred": {a: cat(v) for a, v in a_pred.items()},
            "attr_true": {a: cat(v) for a, v in a_true.items()}}


def best_threshold(y, p):
    """Threshold maximising F1 for the 'mismatch' class (the class we care about catching)."""
    prec, rec, th = precision_recall_curve(1 - y, 1 - p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    k = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(1 - th[k]) if len(th) else 0.5


def match_metrics(y, p, threshold, neg_types=None):
    """Positive class for P/R/F1 = MISMATCH, because catching bad listings is the goal."""
    pred_match = (p >= threshold).astype(int)
    y_mis, pred_mis = 1 - y, 1 - pred_match
    m = {
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred_match),
        "mismatch_precision": precision_score(y_mis, pred_mis, zero_division=0),
        "mismatch_recall": recall_score(y_mis, pred_mis, zero_division=0),
        "mismatch_f1": f1_score(y_mis, pred_mis, zero_division=0),
        "macro_f1": f1_score(y, pred_match, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "pr_auc_mismatch": average_precision_score(y_mis, 1 - p) if len(set(y)) > 1 else float("nan"),
    }
    if neg_types is not None:                       # how many of each error type we catch
        neg_types = np.asarray(neg_types)
        for t in sorted(set(neg_types) - {"none"}):
            sel = neg_types == t
            m[f"recall_{t}"] = float(pred_mis[sel].mean()) if sel.any() else float("nan")
    return m


def attr_metrics(r, vocab):
    out = {}
    for a in r["attr_true"]:
        t, pr = r["attr_true"][a], r["attr_pred"][a]
        out[f"{a}_acc"] = accuracy_score(t, pr)
        out[f"{a}_macro_f1"] = f1_score(t, pr, average="macro", zero_division=0)
    return out


def save_plots(y, p, threshold, out_dir, title=""):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["mismatch", "match"]); ax.set_yticks([0, 1], ["mismatch", "match"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"Confusion matrix {title}")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr); axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC (AUC={roc_auc_score(y, p):.3f})")
    pr, rc, _ = precision_recall_curve(1 - y, 1 - p)
    axes[1].plot(rc, pr)
    axes[1].set(xlabel="Recall (mismatch)", ylabel="Precision (mismatch)",
                title=f"PR (AP={average_precision_score(1 - y, 1 - p):.3f})")
    fig.tight_layout(); fig.savefig(out_dir / "roc_pr_curves.png", dpi=150); plt.close(fig)


def report_text(y, p, threshold, r=None, vocab=None):
    s = classification_report(y, (p >= threshold).astype(int), target_names=["mismatch", "match"], digits=4)
    if r is not None:
        for a in r["attr_true"]:
            labels = list(range(len(vocab[a])))
            s += f"\n\n=== {a} ===\n" + classification_report(
                r["attr_true"][a], r["attr_pred"][a], labels=labels, target_names=vocab[a], digits=3, zero_division=0)
    return s


@torch.no_grad()
def measure_latency(model, dev, cfg, n=30):
    """Single-listing latency (batch size 1), the number that matters for an API."""
    model.eval()
    img = torch.randn(1, 3, cfg.img_size, cfg.img_size, device=dev)
    ids = torch.ones(1, cfg.max_len, dtype=torch.long, device=dev)
    mask = torch.ones_like(ids)
    for _ in range(5):
        model(img, ids, mask)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(img, ids, mask)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000
