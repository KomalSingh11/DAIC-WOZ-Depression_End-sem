"""FVTC-CNN (Huang, Epps & Joachim, ICASSP 2020) on DAIC-WOZ, whole-file setting.

Correlation matrix (Eq. 1, 4, 5): per participant, every feature contour is z-normalised over the speech frames
(ASSUMPTION: Eq. 1 calls r 'normalised'; with zero-mean contours sqrt(r0_ii r0_jj) = T * std_i * std_j), then
    r^d_ij = sum_{t=0}^{T-d-1} x_i[t] x_j[t+d] / sqrt(r^0_ii r^0_jj),  d = 0..D
and all K^2 streams R_ij = [r^0_ij .. r^D_ij] are stacked into a (K^2, D+1) input.

Network: src.models.networks.DilatedCNN (Fig. 2) with in_channels = K^2, n_delays = D+1, dropout as given.
Training (Sec. 4.1): Adam, batch 107 (= full train set), <=200 epochs, early stopping on dev F1(D), patience 50,
class weights (ASSUMPTION: inverse class frequency, 'empirically set' in the paper), l2 0.01 on the FC layers.

Huang trains on train and early-stops/reports on dev. We report:
  dev  = the paper-comparable number (dev is also used for checkpoint selection -> optimistic),
  test = held-out AVEC test partition (47 speakers), never used for any choice -> unbiased estimate.

Studies (--study):
  grid   : Table 1. lr {1e-3,3e-4,1e-4,3e-5,1e-5,1e-6} x dropout {.2,.3,.4} x 3 runs; best dev F1(D) per feature set.
  table2 : Table 2. lr 3e-5, dropout 0.4, D=100, 30 runs; mean +- std.
  dsweep : Fig. 3. D = 20..100 step 10, lr 3e-5, dropout 0.4, 6 runs; mean F1(D).
  tsweep : (extension) test/dev files truncated to the first T seconds of speech, model from table2 setting.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.common.data import RESULTS, participant_labels
from experiments.common.metrics import binary_report
from experiments.common.trainer import predict_proba, save_json, train_logged
from src.models.networks import DilatedCNN

FEATS = ["fmt", "scf", "mfcc", "dmfcc"]
FRAMES = RESULTS / "fvtc_cnn" / "frames"
OUT = RESULTS / "fvtc_cnn"


def fvtc_matrix(X: np.ndarray, D: int = 100) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    T, K = X.shape
    R = np.zeros((K, K, D + 1))
    for d in range(D + 1):
        if d < T:
            R[:, :, d] = X[: T - d].T @ X[d:]
    R /= T                                    # sqrt(r0_ii r0_jj) = T for z-normalised contours
    return R.reshape(K * K, D + 1).astype(np.float32)


def build(feat: str, D: int = 100, max_sec: float | None = None):
    labs = participant_labels()
    data = {s: ([], [], []) for s in ("train", "dev", "test")}
    for pid, (split, y, _) in sorted(labs.items()):
        f = FRAMES / f"{pid}.npz"
        X = np.load(f)[feat]
        if max_sec:
            X = X[: int(max_sec * 100)]
        data[split][0].append(fvtc_matrix(X, D)); data[split][1].append(y); data[split][2].append(pid)
    return {s: (np.stack(a), np.array(b), np.array(c)) for s, (a, b, c) in data.items()}


def matrices(feat, D=100, max_sec=None):
    p = OUT / "matrices" / f"{feat}_D{D}{'_T%g' % max_sec if max_sec else ''}.npz"
    if p.exists():
        d = np.load(p)
        return {s: (d[f"{s}_X"], d[f"{s}_y"], d[f"{s}_pid"]) for s in ("train", "dev", "test")}
    m = build(feat, D, max_sec)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **{f"{s}_{k}": v for s, t in m.items() for k, v in zip("X y pid".split(), t)})
    return m


def run_one(m, lr, dropout, seed, epochs=200, patience=50, batch=107, log=print, D=None, select="F1_D"):
    dev = torch.device("cuda")
    T = lambda a: torch.tensor(a, device=dev)
    Xtr, ytr = T(m["train"][0]), T(m["train"][1]).long()
    Xdv, ydv = T(m["dev"][0]), T(m["dev"][1]).long()
    torch.manual_seed(seed)
    model = DilatedCNN(Xtr.shape[1], n_delays=Xtr.shape[2], dropout=dropout).to(dev)
    r = train_logged(model, [Xtr], ytr, [Xdv], ydv, epochs=epochs, lr=lr, batch_size=batch, patience=patience,
                     fc_l2=0.01, class_weights=True, select=select, seed=seed, log_every=0, log_fn=log)
    out = {k: v for k, v in r.items()}
    for s in ("dev", "test"):
        p = predict_proba(model, [T(m[s][0])])[:, 1]
        out[s] = binary_report(m[s][1], (p >= 0.5).astype(int), p)
        out[f"{s}_p"] = np.round(p, 5).tolist()
    return out, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["grid", "table2", "dsweep", "tsweep"], required=True)
    ap.add_argument("--feats", nargs="+", default=FEATS)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--select", default="F1_D", help="dev metric for early stopping (paper: F1_D)")
    a = ap.parse_args()
    (OUT / "metrics").mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    logf = open(OUT / "logs" / f"{a.study}_{a.select}.log", "a")

    def P(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    for feat in a.feats:
        sfx = "" if a.select == "F1_D" else f"_sel{a.select}"
        res_path = OUT / "metrics" / f"{a.study}{sfx}_{feat}.json"
        if res_path.exists():
            P(f"skip {res_path.name}"); continue
        results = []
        if a.study == "grid":
            m = matrices(feat, 100)
            for lr in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6]:
                for dp in [0.2, 0.3, 0.4]:
                    for run in range(a.runs or 3):
                        seed = 7 + run
                        r, _ = run_one(m, lr, dp, seed)
                        results.append(dict(lr=lr, dropout=dp, seed=seed, history=r["history"], best_epoch=r["best_epoch"],
                                            dev=r["dev"], test=r["test"]))
                        P(f"{feat} lr={lr:g} dp={dp} seed={seed} best_ep={r['best_epoch']} dev F1D={r['dev']['F1_D']:.3f} "
                          f"acc={r['dev']['Acc']:.3f} | test F1D={r['test']['F1_D']:.3f} acc={r['test']['Acc']:.3f}")
        elif a.study == "table2":
            m = matrices(feat, 100)
            for run in range(a.runs or 30):
                r, model = run_one(m, 3e-5, 0.4, seed=run, select=a.select)
                results.append(dict(seed=run, **r))
                if run == 0:
                    torch.save(model.state_dict(), OUT / "checkpoints" / f"table2_{feat}_s0.pt")
                P(f"{feat} run {run} best_ep={r['best_epoch']} dev F1D={r['dev']['F1_D']:.3f} F1C={r['dev']['F1_C']:.3f} "
                  f"acc={r['dev']['Acc']:.3f} UAR={r['dev']['UAR']:.3f} | test F1D={r['test']['F1_D']:.3f} UAR={r['test']['UAR']:.3f}")
        elif a.study == "dsweep":
            for D in range(20, 101, 10):
                m = matrices(feat, 100)
                mD = {s: (x[:, :, : D + 1], y, p) for s, (x, y, p) in m.items()}
                for run in range(a.runs or 6):
                    r, _ = run_one(mD, 3e-5, 0.4, seed=run)
                    results.append(dict(D=D, seed=run, best_epoch=r["best_epoch"], dev=r["dev"], test=r["test"]))
                P(f"{feat} D={D} mean dev F1D={np.mean([x['dev']['F1_D'] for x in results if x['D']==D]):.3f} "
                  f"test F1D={np.mean([x['test']['F1_D'] for x in results if x['D']==D]):.3f}")
        else:  # tsweep: train on full files, evaluate on truncated dev/test files
            full = matrices(feat, 100)
            for Tsec in [10, 20, 30, 60, 120, 240]:
                mt = matrices(feat, 100, max_sec=Tsec)
                mix = {"train": full["train"], "dev": mt["dev"], "test": mt["test"]}
                for run in range(a.runs or 6):
                    r, _ = run_one(mix, 3e-5, 0.4, seed=run)
                    results.append(dict(T=Tsec, seed=run, dev=r["dev"], test=r["test"]))
                P(f"{feat} T={Tsec}s mean dev F1D={np.mean([x['dev']['F1_D'] for x in results if x['T']==Tsec]):.3f}")
        save_json(results, res_path)


if __name__ == "__main__":
    main()
