"""Classification metrics used by all new experiments (depression = positive class 1)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, roc_curve)


def binary_report(y_true, y_pred, y_score: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Accuracy, precision/recall/F1 of the depressed class, F1(C), macro-F1, UAR, AUC, AP."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    r_d = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    r_c = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1d = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1c = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    out = dict(Acc=float(accuracy_score(y_true, y_pred)),
               Prec_D=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
               Rec_D=float(r_d), F1_D=float(f1d), F1_C=float(f1c),
               MacroF1=float((f1d + f1c) / 2), UAR=float((r_d + r_c) / 2), n=int(len(y_true)))
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["AP"] = float(average_precision_score(y_true, y_score))
    return out


def aggregate_participants(pids, y_true, y_score, threshold: float = 0.5):
    """Participant level: mean of segment P(depressed) per participant, thresholded.

    (Mean-probability aggregation; majority vote of hard decisions is also returned.)"""
    pids = np.asarray(pids)
    up = np.unique(pids)
    yt, ys, vote = [], [], []
    for p in up:
        m = pids == p
        yt.append(int(np.asarray(y_true)[m][0]))
        s = np.asarray(y_score)[m]
        ys.append(float(s.mean()))
        vote.append(int((s >= threshold).mean() >= 0.5))
    yt, ys, vote = np.array(yt), np.array(ys), np.array(vote)
    return up, yt, ys, (ys >= threshold).astype(int), vote


def eer_from_scores(labels, scores) -> float:
    labels = np.asarray(labels).astype(int)
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def multiclass_eer(y_true, proba) -> float:
    """Same trial definition as src/utils/metrics.py:multiclass_clf_eer (target = P(true class),
    non-target = P(each wrong class))."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=np.float64)
    n = len(y_true)
    rows = np.arange(n)
    tgt = proba[rows, y_true]
    mask = np.ones_like(proba, dtype=bool)
    mask[rows, y_true] = False
    non = proba[mask]
    return eer_from_scores(np.r_[np.ones(n), np.zeros(non.size)], np.r_[tgt, non])


def mean_std(values) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "n": int(len(v))}


def summarise_runs(runs, keys=("Acc", "Prec_D", "Rec_D", "F1_D", "F1_C", "MacroF1", "UAR", "AUC")):
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r]
        if vals:
            out[k] = mean_std(vals)
    return out
