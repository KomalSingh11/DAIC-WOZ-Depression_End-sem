"""Embedding fusion for depression detection (speech).

Inputs: the dev-selected representation of each model (results/ssl/selected/<model>_speech.npz, already scaled on train)
and each model's per-classifier dev/test probabilities (results/ssl/preds/<model>_speech.npz).

Feature-level fusion (logistic regression, C chosen on dev; class-balanced):
  * pairwise concatenation of every pair of SSL models, with and without PCA-64 per model (PCA fitted on train),
  * all-model concatenation (raw / PCA-64 / PCA-32), also with SVM-RBF and the MLP.
Decision-level fusion (per model: the classifier with the best dev UAR):
  * mean probability of all models, of the top-3 models by dev UAR, dev-UAR-weighted mean, majority vote.
All choices on dev; test reported once. Segment level and participant level (mean probability).

    python experiments/fusion/run_fusion.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.common.data import RESULTS, segment_table
from experiments.common.metrics import aggregate_participants, binary_report, summarise_runs
from experiments.ssl.classify import GRIDS, SEEDS, fit_predict

SSL = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
OUT = RESULTS / "fusion"


def evaluate(pdv, pte, ydv, yte, pid_dv, pid_te):
    _, yd, sd, md, _ = aggregate_participants(pid_dv, ydv, pdv)
    _, yt, st, mt, _ = aggregate_participants(pid_te, yte, pte)
    return {"dev_segment": binary_report(ydv, (pdv >= .5).astype(int), pdv), "dev_participant": binary_report(yd, md, sd),
            "test_segment": binary_report(yte, (pte >= .5).astype(int), pte), "test_participant": binary_report(yt, mt, st)}


def lr_dev_select(Xtr, ytr, Xdv, ydv, Xte):
    best = None
    for C in GRIDS["LR"]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=4000).fit(Xtr, ytr)
        pdv = m.predict_proba(Xdv)[:, 1]
        u = binary_report(ydv, (pdv >= .5).astype(int))["UAR"]
        if best is None or u > best[0]:
            best = (u, C, pdv, m.predict_proba(Xte)[:, 1])
    return best


def main():
    for s in ("metrics", "figures", "logs"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    df = segment_table()
    sp = {s: df.split.values == s for s in ("train", "dev", "test")}
    y, pid = df.label.values, df.pid.values
    ytr, ydv, yte = y[sp["train"]], y[sp["dev"]], y[sp["test"]]
    ev = lambda pdv, pte: evaluate(pdv, pte, ydv, yte, pid[sp["dev"]], pid[sp["test"]])
    X = {m: np.load(RESULTS / "ssl" / "selected" / f"{m}_speech.npz") for m in SSL}

    def reduced(m, k):
        if k is None:
            return X[m]["Xtr"], X[m]["Xdv"], X[m]["Xte"]
        p = PCA(k, random_state=0).fit(X[m]["Xtr"])
        t = lambda a: p.transform(a)
        sc = StandardScaler().fit(t(X[m]["Xtr"]))
        return sc.transform(t(X[m]["Xtr"])), sc.transform(t(X[m]["Xdv"])), sc.transform(t(X[m]["Xte"]))

    res = {"single_LR": {}, "pairwise": {}, "all": {}, "decision": {}}
    cache = {(m, k): reduced(m, k) for m in SSL for k in (None, 64, 32)}
    for m in SSL:
        u, C, pdv, pte = lr_dev_select(cache[(m, 64)][0], ytr, cache[(m, 64)][1], ydv, cache[(m, 64)][2])
        res["single_LR"][f"{m}|pca64"] = {"C": C, **ev(pdv, pte)}
    for k in (None, 64):
        for a, b in itertools.combinations(SSL, 2):
            A, B = cache[(a, k)], cache[(b, k)]
            u, C, pdv, pte = lr_dev_select(np.hstack([A[0], B[0]]), ytr, np.hstack([A[1], B[1]]), ydv, np.hstack([A[2], B[2]]))
            key = f"{a}+{b}|{'raw' if k is None else 'pca%d' % k}"
            res["pairwise"][key] = {"C": C, **ev(pdv, pte)}
            print(f"pair {key}: dev UAR {u:.3f} test seg UAR {res['pairwise'][key]['test_segment']['UAR']:.3f}", flush=True)
    for k in (None, 64, 32):
        Xtr_, Xdv_, Xte_ = (np.hstack([cache[(m, k)][i] for m in SSL]) for i in range(3))
        tag = "raw" if k is None else f"pca{k}"
        for clf in ("LR", "SVM", "MLP"):
            grid = [(hp, fit_predict(clf, hp, 0, Xtr_, ytr, Xdv_, ydv, Xdv_)[0]) for hp in GRIDS[clf]]
            hp = max(grid, key=lambda g: binary_report(ydv, (g[1] >= .5).astype(int))["UAR"])[0]
            runs = []
            for sd in (SEEDS if clf == "MLP" else [0]):
                pdv, pte, _ = fit_predict(clf, hp, sd, Xtr_, ytr, Xdv_, ydv, Xte_)
                runs.append(ev(pdv, pte))
            res["all"][f"{clf}|{tag}"] = {"hp": str(hp), "dim": int(Xtr_.shape[1]),
                                          "summary": {l: summarise_runs([r[l] for r in runs]) for l in runs[0]}}
            s = res["all"][f"{clf}|{tag}"]["summary"]
            print(f"all-6 {clf}|{tag} dim={Xtr_.shape[1]}: test seg UAR {s['test_segment']['UAR']['mean']:.3f} "
                  f"part UAR {s['test_participant']['UAR']['mean']:.3f}", flush=True)
    # decision level
    best = {}
    for m in SSL:
        c = json.load(open(RESULTS / "ssl" / "metrics" / f"clf_{m}_speech.json"))["classifiers"]
        bc = max(c, key=lambda k: c[k]["summary"]["dev_segment"]["UAR"]["mean"])
        p = np.load(RESULTS / "ssl" / "preds" / f"{m}_speech.npz")
        best[m] = (bc, c[bc]["summary"]["dev_segment"]["UAR"]["mean"], p[f"{bc}_dev"], p[f"{bc}_test"])
    order = sorted(SSL, key=lambda m: -best[m][1])
    w = np.array([best[m][1] for m in SSL])
    Pd = np.stack([best[m][2] for m in SSL]); Pt = np.stack([best[m][3] for m in SSL])
    res["decision"]["per_model_choice"] = {m: {"classifier": best[m][0], "dev_UAR": best[m][1]} for m in SSL}
    res["decision"]["mean_all"] = ev(Pd.mean(0), Pt.mean(0))
    top = [SSL.index(m) for m in order[:3]]
    res["decision"]["mean_top3_dev"] = {"models": order[:3], **ev(Pd[top].mean(0), Pt[top].mean(0))}
    res["decision"]["weighted_devUAR"] = ev((w[:, None] * Pd).sum(0) / w.sum(), (w[:, None] * Pt).sum(0) / w.sum())
    # score = fraction of models voting 'depressed'; >= 0.5 (at least half of the models) -> depressed
    res["decision"]["majority_vote"] = ev((Pd >= .5).mean(0), (Pt >= .5).mean(0))
    for k, v in res["decision"].items():
        if "test_segment" in v:
            print(f"decision {k}: test seg UAR {v['test_segment']['UAR']:.3f} part UAR {v['test_participant']['UAR']:.3f}")
    json.dump(res, open(OUT / "metrics" / "fusion_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
