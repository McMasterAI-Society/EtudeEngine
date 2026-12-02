"""Score the PSyllabus model's predictions against true PSyllabus levels (issue #1).

PYTHONPATH=src uv run python -m src.scripts.model.evaluate [--predictions CSV]

Reads the CSV from src.scripts.model.predict_anchors (no model needed) and writes
  results/model_eval/metrics.json   every number below, with 95% bootstrap intervals
  results/model_eval/summary.md     the same as tables
  results/figures/model_eval_*.png  scatter, confusion matrices, errors, within-k, per level

Two predictions, compared on the pieces each one can be scored on:
  ensemble   mean of all 5 checkpoints (what the catalog uses), but 4 of them may have trained
             on the piece: an optimistic upper bound
  held_out   mean of the checkpoints that never trained on the piece: the honest estimate
             for unseen pieces; only for pieces at least one checkpoint held out
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from assessment.common.io import read_csv
from assessment.difficulty.model import metrics as M
from assessment.difficulty.model.ranker import N_FOLDS

PREDICTIONS_CSV = Path("results/model_eval/predictions.csv")
OUT_DIR = Path("results/model_eval")
FIGURES_DIR = Path("results/figures")
# Ramoneda et al. 2025, Table "unimodal PR" (piano roll), the variant of our checkpoints; mean of
# 5 random 60/20/20 splits, each checkpoint scored on its own test split. The often-quoted 0.78 is
# the multimodal (MM) model, which we don't use.
PAPER_PR = {"kendall_tau_c": 0.77, "exact": 0.367, "mse": 1.85}


def load(path: Path) -> list[dict]:
    """Rows that have model output, with numbers parsed; held_out is None when blank."""
    rows, _ = read_csv(path)
    out = []
    for r in rows:
        if r["error"] or not r["ensemble"]:
            continue
        out.append({**r, "true_level": int(r["true_level"]), "ensemble": float(r["ensemble"]),
                    "held_out": float(r["held_out"]) if r["held_out"] else None,
                    "folds": [int(r[f"fold_{f}"]) for f in range(N_FOLDS)],
                    "held_out_folds": [int(f) for f in r["held_out_folds"].split("|") if f]})
    return out


def evaluate(rows: list[dict]) -> dict:
    """All metrics for every comparison in the report, as one JSON-ready dict."""
    held = [r for r in rows if r["held_out"] is not None]
    views = {  # name: (rows, prediction column)
        "ensemble_all": (rows, "ensemble"),
        "ensemble_held_out_pieces": (held, "ensemble"),
        "held_out": (held, "held_out"),
    }
    report = {"n_scores": len(rows), "n_held_out": len(held), "paper_pr": PAPER_PR, "views": {}}
    for name, (subset, column) in views.items():
        true, pred = [r["true_level"] for r in subset], [r[column] for r in subset]
        report["views"][name] = {"n": len(subset), "metrics": M.summarize(true, pred),
                                 "per_level": M.per_level(true, pred),
                                 "confusion": M.confusion_matrix(true, pred)}
    report["seen_vs_held_out"] = seen_vs_held_out(rows)
    return report


def seen_vs_held_out(rows: list[dict]) -> dict[int, dict[str, float]]:
    """Per checkpoint: MAE on pieces it held out vs pieces it trained on.

    A sanity check that split_audio.json fold f really is checkpoint_f: if it is, error on
    held-out pieces should be higher.
    """
    out = {}
    for f in range(N_FOLDS):
        held = [r for r in rows if f in r["held_out_folds"]]
        seen = [r for r in rows if f not in r["held_out_folds"]]
        out[f] = {name: {"n": len(group),
                         "mae": M.mae([r["true_level"] for r in group], [r["folds"][f] for r in group])
                         if group else None}
                  for name, group in (("held_out", held), ("seen", seen))}
    return out


# --- report ---------------------------------------------------------------------------------
def _fmt(entry: dict, pct: bool) -> str:
    scale, unit = (100, "%") if pct else (1, "")
    return (f"{entry['value'] * scale:.{1 if pct else 2}f}{unit} "
            f"[{entry['ci_low'] * scale:.{1 if pct else 2}f}, {entry['ci_high'] * scale:.{1 if pct else 2}f}]")


def summary_markdown(report: dict) -> str:
    views = report["views"]
    names = ["ensemble_all", "ensemble_held_out_pieces", "held_out"]
    labels = {"ensemble_all": "Ensemble, all scores",
              "ensemble_held_out_pieces": "Ensemble, held-out pieces",
              "held_out": "Held-out checkpoints only"}
    rows = [("MAE (levels)", "mae", False), ("RMSE (levels)", "rmse", False),
            ("Bias (pred − true)", "bias", False), ("Exact (rounded)", "exact", True),
            ("Within ±1", "within_1", True), ("Within ±2", "within_2", True),
            ("Kendall τ_c", "kendall_tau_c", False), ("Spearman ρ", "spearman", False)]
    lines = [f"# PSyllabus model on MAJEPPA scores ({date.today()})", "",
             f"Test set: {report['n_scores']} MAJEPPA scores matched to a PSyllabus entry of their own "
             f"(input: score MIDI). {report['n_held_out']} were held out by at least one checkpoint.",
             "Values are point estimates with 95% bootstrap intervals.", "",
             "| Metric | " + " | ".join(f"{labels[n]} (n={views[n]['n']})" for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for label, key, pct in rows:
        lines.append(f"| {label} | " + " | ".join(_fmt(views[n]["metrics"][key], pct) for n in names) + " |")
    paper, ours = report["paper_pr"], views["held_out"]["metrics"]
    lines += ["", "## Against the paper (piano-roll model, its own PSyllabus test splits)", "",
              "| | Paper | Ours, held-out checkpoints |", "|---|---|---|",
              f"| Kendall τ_c | {paper['kendall_tau_c']:.2f} | {_fmt(ours['kendall_tau_c'], False)} |",
              f"| Exact accuracy | {paper['exact'] * 100:.1f}% | {_fmt(ours['exact'], True)} |",
              f"| MSE | {paper['mse']:.2f} | {ours['rmse']['value'] ** 2:.2f} |",
              "", "The often-quoted τ_c 0.78 is the paper's multimodal model, not the one we run.", "",
              "## Per true level (held-out checkpoints only)", "",
              "| Level | n | MAE | Bias | Within ±1 |", "|---|---|---|---|---|"]
    for level, s in views["held_out"]["per_level"].items():
        lines.append(f"| {level} | {s['n']} | {s['mae']:.2f} | {s['bias']:+.2f} | {s['within_1'] * 100:.0f}% |")
    lines += ["", "## Sanity check: each checkpoint on pieces it held out vs trained on", "",
              "| Checkpoint | MAE held out (n) | MAE seen (n) |", "|---|---|---|"]
    for f, s in report["seen_vs_held_out"].items():
        cell = lambda g: f"{g['mae']:.2f} ({g['n']})" if g["mae"] is not None else f"– ({g['n']})"
        lines.append(f"| {f} | {cell(s['held_out'])} | {cell(s['seen'])} |")
    return "\n".join(lines) + "\n"


# --- figures --------------------------------------------------------------------------------
def save_figures(rows: list[dict], report: dict, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    held = [r for r in rows if r["held_out"] is not None]
    panels = [("Ensemble (all 5 checkpoints)", rows, "ensemble"),
              ("Held-out checkpoints only", held, "held_out")]
    rng = np.random.default_rng(0)
    paths = []

    # true vs predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (title, subset, col) in zip(axes, panels):
        true = np.array([r["true_level"] for r in subset], dtype=float)
        pred = np.array([r[col] for r in subset])
        ax.fill_between([-0.5, 10.5], [-1.5, 9.5], [0.5, 11.5], color="tab:green", alpha=0.12, label="±1 level")
        ax.plot([-0.5, 10.5], [-0.5, 10.5], color="grey", lw=1)
        ax.scatter(true + rng.uniform(-0.2, 0.2, len(true)), pred, s=14, alpha=0.6)
        ax.set(title=f"{title}, n={len(subset)}", xlabel="True PSyllabus level", xlim=(-0.5, 10.5),
               ylim=(-0.5, 10.5), xticks=range(11), yticks=range(11))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted level")
    axes[0].legend(loc="upper left")
    paths.append(_save(fig, out_dir / "model_eval_true_vs_pred.png"))

    # confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, (title, subset, col), view in zip(axes, panels, ("ensemble_all", "held_out")):
        cm = np.array(report["views"][view]["confusion"])
        im = ax.imshow(cm, cmap="Blues", origin="lower")
        for i in range(11):
            for j in range(11):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=title, xlabel="Predicted level (rounded)", ylabel="True level",
               xticks=range(11), yticks=range(11))
        fig.colorbar(im, ax=ax, shrink=0.8)
    paths.append(_save(fig, out_dir / "model_eval_confusion.png"))

    # signed errors
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(-6.1, 6.2, 0.2)
    for title, subset, col in panels:
        ax.hist([r[col] - r["true_level"] for r in subset], bins=bins, alpha=0.55, density=True, label=title)
    ax.axvline(0, color="grey", lw=1)
    ax.set(xlabel="Predicted − true (levels)", ylabel="Share of pieces", title="Prediction error")
    ax.legend()
    paths.append(_save(fig, out_dir / "model_eval_error_hist.png"))

    # within-k with intervals
    fig, ax = plt.subplots(figsize=(7, 4))
    keys, labels = ["exact", "within_1", "within_2"], ["Exact", "Within ±1", "Within ±2"]
    width = 0.38
    for i, (title, view) in enumerate((("Ensemble", "ensemble_all"), ("Held-out checkpoints", "held_out"))):
        m = report["views"][view]["metrics"]
        vals = np.array([m[k]["value"] for k in keys]) * 100
        err = np.array([[m[k]["value"] - m[k]["ci_low"] for k in keys],
                        [m[k]["ci_high"] - m[k]["value"] for k in keys]]) * 100
        x = np.arange(len(keys)) + (i - 0.5) * width
        ax.bar(x, vals, width, yerr=err, capsize=3, label=title)
        for xi, v, up in zip(x, vals, err[1]):
            ax.text(xi, v + up + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set(xticks=range(len(keys)), xticklabels=labels, ylabel="% of pieces", ylim=(0, 105),
           title="How often the prediction is close enough")
    ax.legend(loc="upper left")
    paths.append(_save(fig, out_dir / "model_eval_within_k.png"))

    # bias per level
    fig, ax = plt.subplots(figsize=(7, 4))
    for title, view in (("Ensemble", "ensemble_all"), ("Held-out checkpoints", "held_out")):
        per = report["views"][view]["per_level"]
        levels = sorted(per)
        ax.plot(levels, [per[lv]["bias"] for lv in levels], marker="o", label=title)
    ax.axhline(0, color="grey", lw=1)
    ax.set(xlabel="True level", ylabel="Mean predicted − true", xticks=range(11),
           title="Bias by true level (> 0: rated too hard)")
    ax.legend()
    paths.append(_save(fig, out_dir / "model_eval_bias_by_level.png"))
    return paths


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=PREDICTIONS_CSV)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = p.parse_args()

    rows = load(args.predictions)
    report = evaluate(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    summary = summary_markdown(report)
    (args.out_dir / "summary.md").write_text(summary)
    figures = save_figures(rows, report, args.figures_dir)
    print(summary)
    print(f"wrote {args.out_dir / 'metrics.json'}, {args.out_dir / 'summary.md'}")
    print("figures:", ", ".join(str(f) for f in figures))


if __name__ == "__main__":
    main()
