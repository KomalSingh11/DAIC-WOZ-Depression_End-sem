"""(New experiment, not in the paper) Speaker identifiability of SSL embeddings of speech and sine-wave speech.

Same protocol as main-paper Table 1 (scripts/run_speaker_clf.py): the identical 25 train / 15 test segments per
speaker (random_train_test_keys, seed 42, keys drawn from the speech index), 188 speakers, logistic regression on
standardised embeddings (scaler fitted on the training segments), EER from multi-class posteriors.
  matched   : train and test on the same representation
  unmatched : train on speech, test on the sine-wave representation
Embedding configurations per model: 'dep-layer' = the layer selected for depression detection on dev (speech),
'layer-avg' = mean over all hidden layers. GE2E (Resemblyzer) is included as the reference.

    python experiments/privacy/ssl_speaker_eer.py --models ge2e wav2vec2 ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.common.data import CACHE, REPS, RESULTS, load_segments
from experiments.common.metrics import multiclass_eer
from experiments.ssl.classify import load_emb

OUT = RESULTS / "privacy"


def speaker_keys():
    from run_speaker_clf import load_items, random_train_test_keys
    items = load_items(CACHE / "features", "speech")
    by_spk = {}
    for it in items:
        by_spk.setdefault(int(it["participant_id"]), []).append(it)
    tr, te, meta = random_train_test_keys(by_spk, 25, 15, 42)
    pos = {(int(s["participant_id"]), int(s["segment_id"])): i for i, s in enumerate(load_segments())}
    return np.array([pos[k] for k in tr]), np.array([pos[k] for k in te]), meta


def feats(model, rep, layer_cfg, layer):
    M, _ = load_emb(model, rep)
    return (M.mean(1) if layer_cfg == "layer-avg" else M[:, layer]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ge2e", "wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"])
    ap.add_argument("--reps", nargs="+", default=REPS)
    a = ap.parse_args()
    tr, te, meta = speaker_keys()
    pids = np.array([int(s["participant_id"]) for s in load_segments()])
    classes = np.unique(pids[tr]); cidx = {p: i for i, p in enumerate(classes)}
    ytr = np.array([cidx[p] for p in pids[tr]]); yte = np.array([cidx[p] for p in pids[te]])
    f = OUT / "metrics_ssl_speaker_eer.json"
    res = json.load(open(f)) if f.exists() else {"protocol": {**meta, "n_train": len(tr), "n_test": len(te)}}
    for m in a.models:
        layer = 0 if m == "ge2e" else json.load(open(RESULTS / "ssl" / "metrics" / f"clf_{m}_speech.json"))["best_layer"]
        for cfg in (["dep-layer"] if m == "ge2e" else ["dep-layer", "layer-avg"]):
            key = f"{m}|{cfg}"
            res.setdefault(key, {"layer": layer if cfg == "dep-layer" else "avg"})
            Xs = feats(m, "speech", cfg, layer)
            sc_s = StandardScaler().fit(Xs[tr])
            clf_s = LogisticRegression(max_iter=2000).fit(sc_s.transform(Xs[tr]), ytr)
            for rep in a.reps:
                if rep in res[key]:
                    continue
                try:
                    X = Xs if rep == "speech" else feats(m, rep, cfg, layer)
                except FileNotFoundError:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = clf_s if rep == "speech" else LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), ytr)
                r = {"matched_EER": 100 * multiclass_eer(yte, clf.predict_proba((sc_s if rep == "speech" else sc).transform(X[te]))),
                     "matched_top1": float((clf.predict((sc_s if rep == "speech" else sc).transform(X[te])) == yte).mean())}
                if rep != "speech":
                    r["unmatched_EER"] = 100 * multiclass_eer(yte, clf_s.predict_proba(sc_s.transform(X[te])))
                res[key][rep] = r
                print(f"{key:22s} {rep:12s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
                json.dump(res, open(f, "w"), indent=1)


if __name__ == "__main__":
    main()
