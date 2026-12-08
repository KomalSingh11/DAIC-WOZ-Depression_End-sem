"""Downstream depression classification on frozen SSL embeddings (and on the Resemblyzer GE2E d-vectors).

Protocol (identical for every model; all choices on dev, test touched once at the end):
  1. layer probe   : logistic regression (C=0.01, balanced) on every hidden layer (mean pooling, z-scored on train);
                     best layer = highest dev segment-level UAR.
  2. aggregation   : at that layer compare mean | mean+std pooling and per-layer | all-layer-average features,
                     and z-score | L2+z-score normalisation (logistic probe, dev UAR).
  3. classifiers   : LR (C grid), SVM-RBF (C grid), Random Forest (depth/features grid), MLP (PyTorch, weight-decay grid,
                     early stopping on dev macro-F1, full curves saved). Class-balanced weighting everywhere.
                     Hyperparameter = best dev UAR. RF and MLP are repeated over 5 seeds (mean +- std).
  4. test          : segment level and participant level (mean P(depressed) over the participant's segments, 0.5).
Scalers/PCA are fitted on the training partition only.

    python experiments/ssl/classify.py --model wavlm --rep speech
    python experiments/ssl/classify.py --model ge2e  --rep speech      # Resemblyzer d-vectors (main-paper features)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from experiments.common.data import RESULTS, load_cached_features, segment_table
from experiments.common.metrics import aggregate_participants, binary_report, summarise_runs
from experiments.common.trainer import predict_proba, save_json, train_logged

EMB = RESULTS / "ssl" / "embeddings"
OUT = RESULTS / "ssl"
SEEDS = [0, 1, 2, 3, 4]


def load_emb(model: str, rep: str):
    if model == "ge2e":
        E = load_cached_features(rep, ("embedding",))["embedding"].astype(np.float32)
        return E[:, None, :], np.zeros_like(E)[:, None, :]
    d = np.load(EMB / model / f"{rep}.npz")
    return d["mean"], d["std"]


def features(M, S, layer, pooling, layer_avg=False):
    X = M.mean(1) if layer_avg else M[:, layer]
    X = X.astype(np.float32)
    if pooling == "mean+std":
        X = np.concatenate([X, (S.mean(1) if layer_avg else S[:, layer]).astype(np.float32)], 1)
    return X


def prep(Xtr, others, norm):
    if norm == "l2+z":
        Xtr = normalize(Xtr); others = [normalize(o) for o in others]
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), [sc.transform(o) for o in others]


def uar(y, p):
    return binary_report(y, (p >= 0.5).astype(int))["UAR"]


class TorchMLP(torch.nn.Module):
    def __init__(self, d, h1=256, h2=128, p=0.3):
        super().__init__()
        self.fc1, self.fc2, self.out = torch.nn.Linear(d, h1), torch.nn.Linear(h1, h2), torch.nn.Linear(h2, 2)
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        h = self.drop(torch.relu(self.fc1(x)))
        h = self.drop(torch.relu(self.fc2(h)))
        return self.out(h)


def fit_predict(name, hp, seed, Xtr, ytr, Xdv, ydv, Xte, want_hist=False):
    """Returns (p_dev, p_test, extra)."""
    if name == "LR":
        m = LogisticRegression(C=hp, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
    elif name == "SVM":
        m = SVC(C=hp, kernel="rbf", gamma="scale", class_weight="balanced", probability=False,
                random_state=seed).fit(Xtr, ytr)
        # decision function -> pseudo-probability via logistic squashing (threshold 0 <-> 0.5)
        f = lambda X: 1 / (1 + np.exp(-m.decision_function(X)))
        return f(Xdv), f(Xte), {}
    elif name == "RF":
        depth, mf = hp
        m = RandomForestClassifier(n_estimators=500, max_depth=depth, max_features=mf, class_weight="balanced_subsample",
                                   min_samples_leaf=2, n_jobs=8, random_state=seed).fit(Xtr, ytr)
    elif name == "MLP":
        dev = torch.device("cuda")
        T = lambda a: torch.tensor(a, device=dev)
        torch.manual_seed(seed)
        net = TorchMLP(Xtr.shape[1]).to(dev)
        # weight decay applied through Adam on all layers: reuse fc_l2 hook on fc1/fc2
        r = train_logged(net, [T(Xtr)], T(ytr).long(), [T(Xdv)], T(ydv).long(), epochs=100, lr=1e-3, batch_size=128,
                         patience=15, fc_l2=hp, class_weights=True, select="MacroF1", seed=seed, log_every=0)
        pd_ = predict_proba(net, [T(Xdv)])[:, 1]; pt = predict_proba(net, [T(Xte)])[:, 1]
        extra = {"history": r["history"], "best_epoch": r["best_epoch"], "stopped_epoch": r["stopped_epoch"],
                 "early_stopped": r["early_stopped"]} if want_hist else {"best_epoch": r["best_epoch"]}
        return pd_, pt, extra
    return m.predict_proba(Xdv)[:, 1], m.predict_proba(Xte)[:, 1], {}


GRIDS = {"LR": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "SVM": [0.1, 1.0, 10.0],
         "RF": [(8, "sqrt"), (16, "sqrt"), (None, "sqrt"), (16, 0.1)], "MLP": [0.0, 1e-3, 1e-2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rep", default="speech")
    ap.add_argument("--classifiers", nargs="+", default=["LR", "SVM", "RF", "MLP"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    df = segment_table()
    sp = {s: df.split.values == s for s in ("train", "dev", "test")}
    y = df.label.values
    pid = df.pid.values
    M, S = load_emb(a.model, a.rep)
    L = M.shape[1]
    res = {"model": a.model, "rep": a.rep, "n_layers": L, "dim": int(M.shape[2])}

    # 1. layer probe ---------------------------------------------------------
    probe = []
    for l in range(L):
        Xtr, (Xdv,) = prep(features(M, S, l, "mean")[sp["train"]], [features(M, S, l, "mean")[sp["dev"]]], "z")
        m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000).fit(Xtr, y[sp["train"]])
        p = m.predict_proba(Xdv)[:, 1]
        r = binary_report(y[sp["dev"]], (p >= .5).astype(int), p)
        probe.append({"layer": l, "dev_UAR": r["UAR"], "dev_MacroF1": r["MacroF1"], "dev_AUC": r["AUC"]})
    best_layer = int(max(probe, key=lambda r: r["dev_UAR"])["layer"])
    res["layer_probe"], res["best_layer"] = probe, best_layer
    print(f"{a.model}/{a.rep}: best layer {best_layer} (dev UAR {probe[best_layer]['dev_UAR']:.3f})", flush=True)

    # 2. aggregation / normalisation ----------------------------------------
    agg = []
    for layer_avg in ([False, True] if L > 1 else [False]):
        for pooling in (["mean", "mean+std"] if a.model != "ge2e" else ["mean"]):
            for norm in ["z", "l2+z"]:
                X = features(M, S, best_layer, pooling, layer_avg)
                Xtr, (Xdv,) = prep(X[sp["train"]], [X[sp["dev"]]], norm)
                m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000).fit(Xtr, y[sp["train"]])
                p = m.predict_proba(Xdv)[:, 1]
                agg.append({"features": "all-layer average" if layer_avg else f"layer {best_layer}", "layer_avg": layer_avg,
                            "pooling": pooling, "norm": norm, "dim": int(X.shape[1]),
                            **{f"dev_{k}": v for k, v in binary_report(y[sp['dev']], (p >= .5).astype(int), p).items()
                               if k in ("UAR", "MacroF1", "AUC")}})
    cfg = max(agg, key=lambda r: r["dev_UAR"])
    res["aggregation"], res["selected"] = agg, cfg
    X = features(M, S, best_layer, cfg["pooling"], cfg["layer_avg"])
    Xtr, (Xdv, Xte) = prep(X[sp["train"]], [X[sp["dev"]], X[sp["test"]]], cfg["norm"])
    ytr, ydv, yte = y[sp["train"]], y[sp["dev"]], y[sp["test"]]
    print(f"  selected {cfg['features']} {cfg['pooling']} {cfg['norm']} dim={cfg['dim']}", flush=True)
    # save the selected representation for fusion / analysis
    np.savez(OUT / "selected" / f"{a.model}_{a.rep}.npz", Xtr=Xtr.astype(np.float32), Xdv=Xdv.astype(np.float32),
             Xte=Xte.astype(np.float32)) if (OUT / "selected").mkdir(exist_ok=True) is None else None

    # 3. classifiers -----------------------------------------------------------
    res["classifiers"] = {}
    preds = {}
    for clf in a.classifiers:
        grid = []
        for hp in GRIDS[clf]:
            pdv, _, _ = fit_predict(clf, hp, 0, Xtr, ytr, Xdv, ydv, Xdv)
            grid.append({"hp": str(hp), "dev": binary_report(ydv, (pdv >= .5).astype(int), pdv)})
        bi = int(np.argmax([g["dev"]["UAR"] for g in grid]))
        hp = GRIDS[clf][bi]
        seeds = SEEDS if clf in ("RF", "MLP") else [0]
        runs, pd_all, pt_all, hists = [], [], [], []
        for sd in seeds:
            pdv, pte, extra = fit_predict(clf, hp, sd, Xtr, ytr, Xdv, ydv, Xte, want_hist=True)
            pids_, yt_p, ys_p, ym_p, _ = aggregate_participants(pid[sp["test"]], yte, pte)
            _, yd_p, ysd_p, ymd_p, _ = aggregate_participants(pid[sp["dev"]], ydv, pdv)
            runs.append({"seed": sd, "dev_segment": binary_report(ydv, (pdv >= .5).astype(int), pdv),
                         "dev_participant": binary_report(yd_p, ymd_p, ysd_p),
                         "test_segment": binary_report(yte, (pte >= .5).astype(int), pte),
                         "test_participant": binary_report(yt_p, ym_p, ys_p), **{k: v for k, v in extra.items() if k != "history"}})
            if "history" in extra:
                hists.append({k: extra[k] for k in ("history", "best_epoch", "stopped_epoch", "early_stopped")})
            pd_all.append(pdv); pt_all.append(pte)
        preds[clf] = {"dev": np.mean(pd_all, 0), "test": np.mean(pt_all, 0)}
        res["classifiers"][clf] = {
            "grid": grid, "best_hp": str(hp), "runs": runs,
            "summary": {lvl: summarise_runs([r[lvl] for r in runs]) for lvl in
                        ("dev_segment", "dev_participant", "test_segment", "test_participant")}}
        if hists:
            save_json(hists, OUT / "logs" / f"mlp_history_{a.model}_{a.rep}{a.tag}.json")
        s = res["classifiers"][clf]["summary"]
        print(f"  {clf} hp={hp}: dev UAR {s['dev_segment']['UAR']['mean']:.3f} | TEST seg UAR {s['test_segment']['UAR']['mean']:.3f} "
              f"F1D {s['test_segment']['F1_D']['mean']:.3f} | part UAR {s['test_participant']['UAR']['mean']:.3f} "
              f"F1D {s['test_participant']['F1_D']['mean']:.3f}", flush=True)
    res["seconds"] = time.time() - t0
    np.savez(OUT / "preds" / f"{a.model}_{a.rep}{a.tag}.npz", **{f"{c}_{s}": v[s] for c, v in preds.items() for s in v}) \
        if (OUT / "preds").mkdir(exist_ok=True) is None else None
    save_json(res, OUT / "metrics" / f"clf_{a.model}_{a.rep}{a.tag}.json")


if __name__ == "__main__":
    (OUT / "metrics").mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(exist_ok=True)
    main()
