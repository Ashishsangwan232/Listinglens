"""Collect runs/*/metrics.json into one results table (markdown + CSV) and a bar chart.

    python src/compare.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLS = ["run_name", "image_backbone", "text_backbone", "fusion", "frozen", "mismatch_f1", "pr_auc_mismatch",
        "roc_auc", "accuracy", "recall_category", "recall_colour", "recall_gender",
        "articleType_acc", "baseColour_acc", "gender_acc", "params_m", "model_size_mb", "latency_ms"]


def main(runs_dir="runs"):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(runs_dir).glob("*/metrics.json"))]
    if not rows:
        print("no runs found"); return
    df = pd.DataFrame(rows)
    df = df[[c for c in COLS if c in df]].sort_values("pr_auc_mismatch", ascending=False)
    df.to_csv(Path(runs_dir) / "results.csv", index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=".4f")
    except ImportError:                      # tabulate not installed
        md = df.round(4).to_string(index=False)
    (Path(runs_dir) / "results.md").write_text(md, encoding="utf-8")
    print(md)

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(df) + 1.5))
    d = df.iloc[::-1]
    ax.barh(d["run_name"], d["pr_auc_mismatch"], color="#4C78A8", label="PR-AUC (mismatch)")
    ax.barh(d["run_name"], d["mismatch_f1"], color="#F58518", height=0.4, label="F1 (mismatch)")
    ax.set_xlim(0, 1); ax.legend(loc="lower right"); ax.set_title("Model comparison on the test set")
    fig.tight_layout(); fig.savefig(Path(runs_dir) / "comparison.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
