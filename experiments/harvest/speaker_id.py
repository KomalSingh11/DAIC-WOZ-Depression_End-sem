"""Stage 1c — speaker identification (paper Table 1) on pYIN vs Harvest sine-wave d-vectors, with the original
protocol and with standardisation + validation-only hyper-parameter selection.

Segments: the identical 25 train / 15 test segments per speaker as Table 1 (scripts/run_speaker_clf.py,
random_train_test_keys, seed 42; 188 speakers). The 15 test segments are used once per final model.

Protocols
  baseline : the original code path (scripts/run_speaker_clf.py: eval_matched_unmatched; raw d-vectors,
             LogisticRegression(C=1), DNN 128-64-128 lr 1e-3, 200 epochs, batch 16). Run here for Harvest; the
             pYIN numbers are the existing Table 1 file (LR is deterministic and re-checked here).
  tuned    : StandardScaler (fitted on training segments) + hyper-parameters chosen on a VALIDATION split carved out
             of the training segments only (5 of 25 per speaker, seed 0; 20 % for the 52 speakers with fewer segments).
             LR: C in {1e-3 .. 1e2}. DNN (paper architecture 128-64-128 ReLU, unchanged): lr x weight decay grid,
             early stopping on validation loss (patience 30, <= 300 epochs), batch 32. Criterion: validation EER.
             The final model is refit on all 25 training segments (DNN: for the selected number of epochs) and
             evaluated on the test segments; DNN over 5 seeds. Unmatched = speech-trained tuned model on sine test.
Metrics: EER (multiclass posteriors, experiments/common/metrics.multiclass_eer) and top-1 accuracy.

    python experiments/harvest/speaker_id.py
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.common.data import REPS, load_cached_features, load_segments
from experiments.common.metrics import multiclass_eer
from experiments.privacy.ssl_speaker_eer import speaker_keys
from src.models.networks import SpeakerDNN

OUT = ROOT / "results" / "harvest"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
DNN_GRID = list(itertools.product([1e-3, 3e-4, 1e-4], [0.0, 1e-4, 1e-3]))   # (lr, weight decay)
SEEDS = [0, 1, 2, 3, 4]


def emb(variant, rep):
    if variant == "pyin":
        d = load_cached_features(rep); return d["embedding"].astype(np.float32), d["present"]
    d = np.load(OUT / "embeddings" / f"harvest_{rep}.npz"); return d["E"], d["present"]


def inner_split(tr, y, seed=0):
    rng = np.random.default_rng(seed); fit, val = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = 5 if len(idx) >= 25 else max(1, int(round(0.2 * len(idx)))) if len(idx) >= 3 else 0
        val += list(idx[:k]); fit += list(idx[k:])
    return np.array(sorted(fit)), np.array(sorted(val))


def top1(y, p):
    return float((p.argmax(1) == y).mean())


# ----------------------------------------------------------------------------------------------- DNN (tuned)
def train_dnn(Xf, yf, n_cls, lr, wd, epochs, seed, Xv=None, yv=None, patience=30):
    torch.manual_seed(seed); np.random.seed(seed)
    m = SpeakerDNN(Xf.shape[1], n_cls).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    X = torch.tensor(Xf, device=DEV); Y = torch.tensor(yf, device=DEV)
    if Xv is not None:
        XV = torch.tensor(Xv, device=DEV); YV = torch.tensor(yv, device=DEV)
    best, best_ep, best_state, bad, hist = 1e9, 0, None, 0, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, epochs + 1):
        m.train()
        for idx in torch.randperm(len(X), generator=g).split(32):
            idx = idx.to(DEV)
            loss = nn.functional.cross_entropy(m(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        if Xv is not None:
            m.eval()
            with torch.no_grad():
                vl = float(nn.functional.cross_entropy(m(XV), YV))
            hist.append(vl)
            if vl < best - 1e-4:
                best, best_ep, bad = vl, ep, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        m.load_state_dict(best_state)
    return m, best_ep, hist


def proba(m, X):
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(X, device=DEV)), -1).cpu().numpy()


def tune(X, tr, ytr, n_cls):
    """All selection on the inner validation split of the TRAINING segments."""
    fit, val = inner_split(tr, ytr)
    sc = StandardScaler().fit(X[tr][fit]); Xf, Xv = sc.transform(X[tr][fit]), sc.transform(X[tr][val])
    lr_trials = []
    for C in C_GRID:
        p = LogisticRegression(C=C, max_iter=3000).fit(Xf, ytr[fit]).predict_proba(Xv)
        lr_trials.append(dict(C=C, val_EER=100 * multiclass_eer(ytr[val], p), val_top1=top1(ytr[val], p)))
    best_lr = min(lr_trials, key=lambda r: (r["val_EER"], -r["val_top1"]))
    dnn_trials = []
    for lr, wd in DNN_GRID:
        m, ep, hist = train_dnn(Xf.astype(np.float32), ytr[fit], n_cls, lr, wd, 300, 0, Xv.astype(np.float32), ytr[val])
        p = proba(m, Xv.astype(np.float32))
        dnn_trials.append(dict(lr=lr, wd=wd, best_epoch=ep, epochs_run=len(hist), val_loss=min(hist),
                               val_EER=100 * multiclass_eer(ytr[val], p), val_top1=top1(ytr[val], p)))
    best_dnn = min(dnn_trials, key=lambda r: (r["val_EER"], -r["val_top1"]))
    return dict(n_fit=len(fit), n_val=len(val), lr_trials=lr_trials, lr_selected=best_lr,
                dnn_trials=dnn_trials, dnn_selected=best_dnn)


def fit_final(X, tr, ytr, n_cls, sel):
    sc = StandardScaler().fit(X[tr]); Xt = sc.transform(X[tr]).astype(np.float32)
    lr = LogisticRegression(C=sel["lr_selected"]["C"], max_iter=3000).fit(Xt, ytr)
    d = sel["dnn_selected"]; ep = max(1, d["best_epoch"])
    dnns = [train_dnn(Xt, ytr, n_cls, d["lr"], d["wd"], ep, s)[0] for s in SEEDS]
    return sc, lr, dnns


def evaluate(sc, lr, dnns, X, te, yte):
    Xt = sc.transform(X[te]).astype(np.float32)
    p = lr.predict_proba(Xt)
    r = dict(LR_EER=100 * multiclass_eer(yte, p), LR_top1=100 * top1(yte, p))
    e = [(100 * multiclass_eer(yte, q), 100 * top1(yte, q)) for q in (proba(m, Xt) for m in dnns)]
    e = np.array(e)
    r.update(DNN_EER=float(e[:, 0].mean()), DNN_EER_std=float(e[:, 0].std()), DNN_top1=float(e[:, 1].mean()),
             DNN_top1_std=float(e[:, 1].std()), DNN_EER_seeds=e[:, 0].tolist())
    return r


# ----------------------------------------------------------------------------------------------- baseline protocol
def baseline_original(variant, tr, te, pids):
    """The original scripts/run_speaker_clf.py code path (raw features, LR C=1, DNN lr 1e-3 x 200 epochs)."""
    from run_speaker_clf import eval_matched_unmatched
    from src.config import load_config
    cfg = load_config(str(ROOT / "config_ruleE.yaml"))
    Xs, _ = emb(variant, "speech"); out = {}
    for rep in REPS:
        X, _ = emb(variant, rep)
        do_u = rep != "speech"
        r = eval_matched_unmatched(X[tr], pids[tr], X[te], pids[te], Xs[tr] if do_u else None, pids[tr] if do_u else None,
                                   X[te] if do_u else None, pids[te] if do_u else None, cfg, DEV, do_unmatched=do_u)
        out[rep] = r; print(variant, "baseline", rep, json.dumps(r["matched"]), json.dumps(r["unmatched"]), flush=True)
    return out


def main():
    t_start = time.time()
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    tr, te, meta = speaker_keys()
    pids = np.array([int(s["participant_id"]) for s in load_segments()])
    classes = np.unique(pids[tr]); cidx = {p: i for i, p in enumerate(classes)}
    ytr = np.array([cidx[p] for p in pids[tr]]); yte = np.array([cidx[p] for p in pids[te]])
    n_cls = len(classes)
    res = {"protocol": {**meta, "n_train": int(len(tr)), "n_test": int(len(te)), "C_grid": C_GRID,
                        "dnn_grid_lr_wd": DNN_GRID, "dnn_batch": 32, "dnn_max_epochs": 300, "dnn_patience": 30,
                        "final_dnn_seeds": SEEDS, "inner_validation": "5 of 25 training segments per speaker (seed 0)",
                        "selection_criterion": "validation EER (ties: validation top-1)", "test_used": "once per final model"},
           "pyin": {}, "harvest": {}}
    # sanity: the original LR on cached pYIN reproduces Table 1 exactly
    Xs, _ = emb("pyin", "speech")
    p = LogisticRegression(max_iter=2000).fit(Xs[tr], ytr).predict_proba(Xs[te])
    res["protocol"]["check_pyin_speech_LR_C1_raw_EER"] = 100 * multiclass_eer(yte, p)
    print("check pyin speech LR EER (Table 1 file: 2.7186):", res["protocol"]["check_pyin_speech_LR_C1_raw_EER"], flush=True)

    res["harvest"]["baseline"] = baseline_original("harvest", tr, te, pids)
    old = json.load(open(ROOT / "outputs_ruleE" / "metrics" / "speaker_results.json"))["representations"]
    res["pyin"]["baseline"] = {"source": "outputs_ruleE/metrics/speaker_results.json (Table 1 run)", **old}

    cache_speech = None
    for variant in ["pyin", "harvest"]:
        res[variant]["tuned"] = {}
        Xs, _ = emb(variant, "speech")
        if cache_speech is None:
            t0 = time.time(); sel_s = tune(Xs, tr, ytr, n_cls); fin_s = fit_final(Xs, tr, ytr, n_cls, sel_s)
            cache_speech = (sel_s, fin_s, time.time() - t0)
        sel_s, fin_s, dt_s = cache_speech
        for rep in REPS:
            t0 = time.time()
            X, present = emb(variant, rep)
            assert present[tr].all() and present[te].all(), rep
            if rep == "speech":
                sel, fin = sel_s, fin_s
            else:
                sel = tune(X, tr, ytr, n_cls); fin = fit_final(X, tr, ytr, n_cls, sel)
            r = {"selection": sel, "matched": evaluate(*fin, X, te, yte)}
            if rep != "speech":
                r["unmatched"] = evaluate(*fin_s, X, te, yte)
            r["seconds"] = time.time() - t0 + (dt_s if rep == "speech" else 0)
            res[variant]["tuned"][rep] = r
            print(variant, "tuned", rep, "C", sel["lr_selected"]["C"], "dnn", sel["dnn_selected"]["lr"], sel["dnn_selected"]["wd"],
                  sel["dnn_selected"]["best_epoch"], "| matched", {k: round(v, 2) for k, v in r["matched"].items() if not isinstance(v, list)},
                  "| unmatched", {k: round(v, 2) for k, v in r.get("unmatched", {}).items() if not isinstance(v, list)}, flush=True)
            json.dump(res, open(OUT / "metrics" / "speaker_id.json", "w"), indent=1)
    res["protocol"]["total_seconds"] = time.time() - t_start
    json.dump(res, open(OUT / "metrics" / "speaker_id.json", "w"), indent=1)
    print("done", round(time.time() - t_start), "s")


if __name__ == "__main__":
    main()
