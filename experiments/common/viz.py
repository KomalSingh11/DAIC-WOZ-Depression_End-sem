"""Plotting helpers. Every figure is saved as PNG (300 dpi) and PDF, and is drawn only from saved logs/metrics."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical palette (dataviz reference palette, light mode), fixed order.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT2 = "#666666"
TRAIN_C, VAL_C = PAL[0], PAL[1]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.edgecolor": "#999999", "legend.frameon": False, "lines.linewidth": 2.0,
    "axes.prop_cycle": matplotlib.cycler(color=PAL),
})


def save(fig, path_no_ext: Path):
    path_no_ext = Path(path_no_ext)
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(path_no_ext) + ".png", bbox_inches="tight")
    fig.savefig(str(path_no_ext) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def _stack(runs: List[Dict], key: str):
    """Curves of several seeds (possibly different lengths) -> epochs, mean, std (over runs still alive)."""
    L = max(len(r["history"]) for r in runs)
    M = np.full((len(runs), L), np.nan)
    for i, r in enumerate(runs):
        v = [h.get(key, np.nan) for h in r["history"]]
        M[i, :len(v)] = np.asarray(v, dtype=float)
    with np.errstate(all="ignore"):
        return np.arange(1, L + 1), np.nanmean(M, 0), np.nanstd(M, 0)


def _band(ax, x, m, s, color, label, ls="-"):
    ax.plot(x, m, color=color, label=label, ls=ls)
    if np.nanmax(s) > 0:
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)


def training_curves(runs: List[Dict], out: Path, title: str, loss_label: str = "Cross-entropy loss",
                    has_val: bool = True):
    """2x3 panel: loss, accuracy, F1(D), macro-F1, UAR, learning rate. Mean +- std over runs (seeds).

    Vertical dashed line = mean best (selected) epoch; dotted = mean early-stopping epoch."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    panels = [("loss", loss_label), ("Acc", "Accuracy"), ("F1_D", "F1 (depressed)"),
              ("MacroF1", "Macro-F1"), ("UAR", "UAR"), ("lr", "Learning rate")]
    best = np.mean([r["best_epoch"] for r in runs])
    stop = np.mean([r["stopped_epoch"] for r in runs])
    for ax, (k, lab) in zip(axes.ravel(), panels):
        if k == "lr":
            x, m, s = _stack(runs, "lr")
            ax.plot(x, m, color=PAL[6], label="learning rate")
            ax.set_yscale("log")
        else:
            x, m, s = _stack(runs, f"train_{k}")
            _band(ax, x, m, s, TRAIN_C, "train")
            if has_val:
                x, m, s = _stack(runs, f"val_{k}")
                _band(ax, x, m, s, VAL_C, "validation (dev)")
        ax.axvline(best, color=TEXT2, ls="--", lw=1, label=f"best epoch ({best:.0f})")
        if any(r.get("early_stopped") for r in runs):
            ax.axvline(stop, color=TEXT2, ls=":", lw=1, label=f"early stop ({stop:.0f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.set_title(lab + " vs epochs")
        ax.legend(fontsize=8)
    fig.suptitle(title + (f"  (mean ± std over {len(runs)} runs)" if len(runs) > 1 else ""), fontsize=12)
    save(fig, out)


def loss_comparison(runs: List[Dict], out: Path, title: str, loss_label="Cross-entropy loss"):
    """Train vs validation loss with the generalisation gap shaded, and best checkpoint marked."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x, mt, st = _stack(runs, "train_loss")
    _, mv, sv = _stack(runs, "val_loss")
    _band(ax, x, mt, st, TRAIN_C, "train loss")
    _band(ax, x, mv, sv, VAL_C, "validation loss")
    best = int(round(np.mean([r["best_epoch"] for r in runs])))
    ax.axvline(best, color=TEXT2, ls="--", lw=1)
    ax.annotate(f"selected checkpoint\n(epoch {best})", (best, np.nanmin(mt)), xytext=(6, 6),
                textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlabel("Epoch"); ax.set_ylabel(loss_label); ax.set_title(title)
    ax.legend()
    save(fig, out)


def confusion(cm: np.ndarray, out: Path, title: str, labels=("Control", "Depressed")):
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#191919")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    save(fig, out)


def roc_pr(curves: Dict[str, tuple], out: Path, title: str):
    """curves: name -> (y_true, y_score). ROC and precision-recall side by side (max 8 curves)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for c, (name, (yt, ys)) in zip(PAL, curves.items()):
        f, t, _ = roc_curve(yt, ys)
        a.plot(f, t, color=c, lw=1.6, label=f"{name} (AUC {roc_auc_score(yt, ys):.2f})")
        p, r, _ = precision_recall_curve(yt, ys)
        b.plot(r, p, color=c, lw=1.6, label=f"{name} (AP {average_precision_score(yt, ys):.2f})")
    a.plot([0, 1], [0, 1], color=TEXT2, ls=":", lw=1)
    prev = np.mean(next(iter(curves.values()))[0])
    b.axhline(prev, color=TEXT2, ls=":", lw=1, label=f"chance ({prev:.2f})")
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.set_title("ROC")
    b.set_xlabel("Recall (depressed)"); b.set_ylabel("Precision (depressed)"); b.set_title("Precision-recall")
    a.legend(fontsize=7); b.legend(fontsize=7)
    fig.suptitle(title)
    save(fig, out)


def grouped_bars(groups: Sequence[str], series: Dict[str, Sequence[float]], out: Path, title: str, ylabel: str,
                 errors: Optional[Dict[str, Sequence[float]]] = None, ref: Optional[float] = None,
                 ref_label: str = "", ylim=None, figsize=(10, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    k = len(series)
    w = 0.8 / k
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        e = None if errors is None else errors.get(name)
        ax.bar(x + (i - (k - 1) / 2) * w, vals, w * 0.92, yerr=e, label=name, color=PAL[i % len(PAL)],
               error_kw=dict(lw=0.8, capsize=2, ecolor="#444444"))
    if ref is not None:
        ax.axhline(ref, color=TEXT2, ls="--", lw=1, label=ref_label)
    ax.set_xticks(x, groups, rotation=0 if len(groups) < 8 else 30, ha="center" if len(groups) < 8 else "right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, ncol=min(4, k + (ref is not None)))
    save(fig, out)
