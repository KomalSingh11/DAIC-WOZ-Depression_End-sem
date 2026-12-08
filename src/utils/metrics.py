from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    # F1(D)=positive/depressed class 1; F1(C)=control class 0
    f1_d = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_c = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    return {"F1_D": float(f1_d), "F1_C": float(f1_c), "Acc": float(acc)}


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal Error Rate for binary trials.

    labels: 1 = target, 0 = non-target
    scores: higher = more likely target

    FAR is normalised by the number of NON-target trials and FRR by the number of
    TARGET trials (the earlier version divided both by the total number of trials,
    which made chance-level systems look almost perfect).
    """
    from sklearn.metrics import roc_curve

    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)
    if labels.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return 0.5
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def multiclass_clf_eer(y_true: np.ndarray, probas: np.ndarray) -> float:
    """Speaker-classification EER from multi-class posteriors.

    Paper Table 1 reports EER for LR/DNN speaker classifiers; trial construction
    is not fully specified. ASSUMPTION (standard multi-class speaker-ID EER):
    - Target trials: score = P(true_class | x) for each test sample
    - Non-target trials: score = P(wrong_class | x) for every incorrect class
    """
    y_true = np.asarray(y_true).astype(int)
    probas = np.asarray(probas, dtype=np.float64)
    if probas.ndim != 2 or len(y_true) == 0:
        return 0.5
    n = len(y_true)
    rows = np.arange(n)
    target = probas[rows, y_true]
    mask = np.ones_like(probas, dtype=bool)
    mask[rows, y_true] = False
    nontarget = probas[mask]
    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones(n, dtype=int), np.zeros(nontarget.size, dtype=int)])
    return compute_eer(labels, scores)


def majority_vote_participant(
    participant_ids: List[int],
    y_true_seg: np.ndarray,
    y_pred_seg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate segment predictions to participant-level by majority vote."""

    from collections import defaultdict

    true_map = {}
    pred_votes = defaultdict(list)

    for pid, yt, yp in zip(
        participant_ids,
        y_true_seg,
        y_pred_seg,
    ):
        pid = int(pid)
        yt = int(yt)
        yp = int(yp)

        if pid not in true_map:
            true_map[pid] = yt

        pred_votes[pid].append(yp)

    pids = sorted(pred_votes.keys())

    y_true = np.asarray(
        [true_map[p] for p in pids],
        dtype=np.int64,
    )

    y_pred = np.asarray(
        [
            int(np.mean(pred_votes[p]) >= 0.5)
            for p in pids
        ],
        dtype=np.int64,
    )

    return y_true, y_pred