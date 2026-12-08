"""(New analysis) Gender as a confound for depression detection on DAIC-WOZ.

Train partition: 39 % of female vs 21 % of male participants are depressed; test: 29 % vs 30 %.
For every embedding (selected representation from classify.py):
  a) gender probe        : logistic regression train -> test, segment accuracy of predicting gender;
  b) gender-only baseline: depression predicted from gender alone (balanced LR on train);
  c) per-gender z-scoring: features standardised with per-gender training statistics, LR (C on dev), test UAR,
     compared with the ordinary (pooled) standardisation; plus test UAR within each gender.

    python experiments/ssl/gender_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from experiments.common.data import RESULTS, segment_table
from experiments.common.metrics import aggregate_participants, binary_report
from experiments.ssl.classify import GRIDS

MODELS = ["ge2e", "wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]


def genders():
    R = Path("/home/lokesh/DAIC-WOZ")
    g = {}
    for f in ["train_split_Depression_AVEC2017.csv", "dev_split_Depression_AVEC2017.csv", "full_test_split.csv"]:
        d = pd.read_csv(R / f); d.columns = [c.lower() for c in d.columns]
        pc = [c for c in d.columns if "participant" in c][0]
        for p, x in zip(d[pc], d["gender"]):
            g[int(p)] = int(x)
    return g


def lr_sel(Xtr, ytr, Xdv, ydv, Xte):
    best = None
    for C in GRIDS["LR"]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
        u = binary_report(ydv, m.predict(Xdv))["UAR"]
        if best is None or u > best[0]:
            best = (u, C, m.predict_proba(Xte)[:, 1])
    return best


def main():
    df = segment_table()
    G = genders()
    g = df.pid.map(G).values
    sp = {s: df.split.values == s for s in ("train", "dev", "test")}
    y = df.label.values
    out = {"gender_rates": {s: {int(k): float(y[sp[s] & (g == k)].mean()) for k in (0, 1)} for s in sp}}
    # gender-only baseline
    m = LogisticRegression(class_weight="balanced").fit(g[sp["train"], None], y[sp["train"]])
    pt = m.predict_proba(g[sp["test"], None])[:, 1]
    _, yt, ys, ym, _ = aggregate_participants(df.pid.values[sp["test"]], y[sp["test"]], pt)
    out["gender_only_baseline"] = {"test_segment": binary_report(y[sp["test"]], (pt >= .5).astype(int)),
                                   "test_participant": binary_report(yt, ym)}
    print("gender-only baseline test seg UAR", out["gender_only_baseline"]["test_segment"]["UAR"])
    for mod in MODELS:
        f = RESULTS / "ssl" / "selected" / f"{mod}_speech.npz"
        if not f.exists():
            continue
        d = np.load(f)
        X = {"train": d["Xtr"], "dev": d["Xdv"], "test": d["Xte"]}
        gs = {s: g[sp[s]] for s in sp}
        ys_ = {s: y[sp[s]] for s in sp}
        probe = LogisticRegression(C=0.01, max_iter=3000).fit(X["train"], gs["train"])
        r = {"gender_probe_test_acc": float(probe.score(X["test"], gs["test"]))}
        u, C, p = lr_sel(X["train"], ys_["train"], X["dev"], ys_["dev"], X["test"])
        r["pooled"] = {"C": C, "test_UAR": binary_report(ys_["test"], (p >= .5).astype(int))["UAR"],
                       **{f"test_UAR_gender{k}": binary_report(ys_["test"][gs["test"] == k], (p[gs["test"] == k] >= .5).astype(int))["UAR"]
                          for k in (0, 1)}}
        Xn = {}
        for s in sp:
            Xn[s] = X[s].copy()
            for k in (0, 1):
                mu = X["train"][gs["train"] == k].mean(0); sd = X["train"][gs["train"] == k].std(0) + 1e-6
                Xn[s][gs[s] == k] = (X[s][gs[s] == k] - mu) / sd
        u, C, p = lr_sel(Xn["train"], ys_["train"], Xn["dev"], ys_["dev"], Xn["test"])
        r["per_gender_norm"] = {"C": C, "test_UAR": binary_report(ys_["test"], (p >= .5).astype(int))["UAR"],
                                **{f"test_UAR_gender{k}": binary_report(ys_["test"][gs["test"] == k], (p[gs["test"] == k] >= .5).astype(int))["UAR"]
                                   for k in (0, 1)}}
        out[mod] = r
        print(mod, json.dumps(r))
    json.dump(out, open(RESULTS / "ssl" / "metrics" / "gender_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
