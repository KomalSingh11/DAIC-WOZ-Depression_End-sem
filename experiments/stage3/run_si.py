"""Stage 3 — speaker-invariant training for depression detection (approved by the user 2026-11-26).

Question: does removing speaker information from the learned representation let the Stage 2 models generalise to
unseen speakers? (Stage 2/2b: test UAR at chance; speaker memorisation is the dominant failure mode.)

Arms (pYIN pipeline, the canonical baseline features; Harvest made no difference in Stage 2):
  base     Stage 2 models and inputs, no invariance (control under the identical Stage 3 protocol)
  psn      per-speaker normalisation: every participant's d-vectors and FVTC matrices are z-scored with that participant's
           own mean/std (per dimension), in every split. Unsupervised (no labels); at test time it needs a set of segments
           of the test speaker (transductive per speaker). It also removes any per-speaker constant — including a
           speaker-constant depression cue — so only within-speaker variation is left.
  adv      adversarial speaker loss with a gradient-reversal layer on the last hidden layer (trainer_si.py),
           adversary = 106-way train-speaker classifier, lam linearly warmed up over 20 epochs.
Protocol (all arms): class-weighted CE, Adam, batch 16, l2 0.01 on fc1/fc2, <= 200 epochs; checkpoint = epoch of best dev
segment UAR (ties: lower dev loss) among epochs >= 20; patience 50 counted from epoch 20; deterministic cuDNN.
Search (dev only, seeds 42/43): lr {1e-4, 1e-5}; adv additionally lam {0.3, 1.0}.  Selection per (rep, model, arm): max mean
dev UAR (4 decimals), ties -> mean dev macro-F1.  Final: seeds 42-46 of the selected config; test evaluated once per final run.
Final runs also get a dev speaker probe: multinomial logistic regression on the frozen last hidden layer, trained on half of
each dev speaker's segments and tested on the other half (2 folds, 35 speakers, chance 1/35).

Outputs: results/stage3_speaker_invariant/{config.json, runs/, checkpoints/, final/, logs/}

    python experiments/stage3/run_si.py --phase search --workers 8
    python experiments/stage3/run_si.py --phase final  --workers 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

from experiments.stage2 import run_search as S2

OUT = ROOT / "results" / "stage3_speaker_invariant"
PIPE = "pyin"
REPS = S2.REPS
MODELS = S2.MODELS
ARMS = ["base", "psn", "adv"]
LRS = [1e-4, 1e-5]
LAMS = {"base": [0.0], "psn": [0.0], "adv": [0.3, 1.0]}
SEARCH_SEEDS = [42, 43]
FINAL_SEEDS = [42, 43, 44, 45, 46]
FIXED = dict(epochs=200, patience=50, batch_size=16, fc_l2=0.01, class_weights=True, select="UAR", min_epoch=20, warmup=20)
RULE = "max mean segment-level dev UAR over search seeds 42/43 (4 decimals); ties -> mean dev macro-F1"


def run_name(rep, model, arm, lr, lam, seed):
    return f"{PIPE}_{rep}_{model}_{arm}_lr{lr:g}_lam{lam:g}_s{seed}"


def configs(arm):
    return [(lr, lam) for lr in LRS for lam in LAMS[arm]]


def speaker_norm(X, pid, eps=1e-6):
    X = X.copy()
    for q in np.unique(pid):
        m = pid == q
        mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / (sd + eps)
    return X


_DATA = {}


def get_data(rep, psn):
    import torch
    from experiments.common.data import segment_table
    if (rep, psn) not in _DATA:
        _DATA.clear()
        df = segment_table()
        E, F, present = S2.load_inputs(PIPE, rep)
        dev = torch.device("cuda")
        T = lambda a: torch.tensor(a, device=dev)
        d = {}
        for s in ("train", "dev", "test"):
            m = (df.split.values == s) & present
            e, f, pid = E[m], F[m], df.pid.values[m]
            if psn:
                e, f = speaker_norm(e, pid), speaker_norm(f, pid)
            d[s] = dict(E=T(e.astype(np.float32)), F=T(f.astype(np.float32)), y=T(df.label.values[m]).long(), pid=pid)
        spk = {q: i for i, q in enumerate(sorted(np.unique(d["train"]["pid"])))}
        d["train"]["spk"] = T(np.array([spk[q] for q in d["train"]["pid"]])).long()
        _DATA[(rep, psn)] = d
    return _DATA[(rep, psn)]


def make_model(kind, data):
    from experiments.stage3.trainer_si import SINet
    base, key = S2.make_model(kind, data)
    return SINet(base, kind), key


def speaker_probe(model, data, key, s="dev"):
    """Speaker identity left in the frozen last hidden layer: 2-fold within-speaker split, logistic regression."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    model.eval()
    with torch.no_grad():
        H = torch.cat([model.hid(*[data[s][k][i:i + 1024] for k in key])[1] for i in range(0, len(data[s]["y"]), 1024)]).cpu().numpy()
    pid = data[s]["pid"]
    fold = np.zeros(len(pid), int)
    for q in np.unique(pid):
        ix = np.where(pid == q)[0]; fold[ix[1::2]] = 1
    accs = []
    for a in (0, 1):
        tr, te = fold == a, fold != a
        sc = StandardScaler().fit(H[tr])
        clf = LogisticRegression(max_iter=3000).fit(sc.transform(H[tr]), pid[tr])
        accs.append(float((clf.predict(sc.transform(H[te])) == pid[te]).mean()))
    return dict(acc=float(np.mean(accs)), folds=accs, n_speakers=int(len(np.unique(pid))), chance=1.0 / len(np.unique(pid)),
                dim=int(H.shape[1]))


def job(args):
    rep, kind, arm, lr, lam, seed, final = args
    import torch
    from experiments.common.trainer import save_json, set_seed
    from experiments.stage3.trainer_si import train_si
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    name = run_name(rep, kind, arm, lr, lam, seed)
    rp, cp = OUT / "runs" / f"{name}.json", OUT / "checkpoints" / f"{name}.pt"
    res = json.load(open(rp)) if rp.exists() else None
    if res is not None and (not final or "test" in res):
        return name, "exists", 0.0
    t0 = time.time()
    data = get_data(rep, arm == "psn")
    set_seed(seed)
    model, key = make_model(kind, data)
    model = model.cuda()
    if res is None:
        logf = open(OUT / "logs" / "runs" / f"{name}.log", "a")
        P = lambda s: (logf.write(s + "\n"), logf.flush())
        fx = {k: v for k, v in FIXED.items()}
        r = train_si(model, [data["train"][k] for k in key], data["train"]["y"], data["train"]["spk"],
                     [data["dev"][k] for k in key], data["dev"]["y"], adv_lambda=lam, lr=lr, seed=seed, log_fn=P, **fx)
        res = {"pipeline": PIPE, "rep": rep, "model": kind, "arm": arm, "lr": lr, "adv_lambda": lam, "seed": seed, **r}
        res["dev"], res["dev_pred"] = S2.evaluate(model, data, key, "dev")
        torch.save(model.state_dict(), cp)
        status = "trained"
    else:
        model.load_state_dict(torch.load(cp, map_location="cuda"))
        chk, _ = S2.evaluate(model, data, key, "dev")
        if abs(chk["segment"]["UAR"] - res["dev"]["segment"]["UAR"]) > 1e-6:
            raise RuntimeError(f"{name}: reloaded dev UAR {chk['segment']['UAR']} != stored {res['dev']['segment']['UAR']}")
        status = "reloaded"
    if final:
        res["dev_speaker_probe"] = speaker_probe(model, data, key, "dev")
        res["test"], res["test_pred"] = S2.evaluate(model, data, key, "test")
        res["test_evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        status += "+test"
    save_json(res, rp)
    return name, status, time.time() - t0


def pool_run(jobs, workers, log):
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
        for i, (name, st, dt) in enumerate(pool.imap_unordered(job, jobs), 1):
            log(f"[{i}/{len(jobs)}] {name}: {st} in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)")


def select(rep, kind, arm):
    rows = []
    for lr, lam in configs(arm):
        rs = [json.load(open(OUT / "runs" / f"{run_name(rep, kind, arm, lr, lam, s)}.json")) for s in SEARCH_SEEDS]
        rows.append(dict(lr=lr, adv_lambda=lam,
                         dev_UAR=float(np.mean([r["dev"]["segment"]["UAR"] for r in rs])),
                         dev_UAR_seeds=[r["dev"]["segment"]["UAR"] for r in rs],
                         dev_MacroF1=float(np.mean([r["dev"]["segment"]["MacroF1"] for r in rs])),
                         dev_F1_D=float(np.mean([r["dev"]["segment"]["F1_D"] for r in rs])),
                         dev_frac_pred_D=float(np.mean([r["dev"]["frac_pred_depressed_segment"] for r in rs])),
                         best_epochs=[r["best_epoch"] for r in rs]))
    best = max(rows, key=lambda r: (round(r["dev_UAR"], 4), r["dev_MacroF1"]))
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["search", "final"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for sub in ("runs", "checkpoints", "final", "logs/runs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "logs" / f"{a.phase}.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    json.dump(dict(pipeline=PIPE, reps=REPS, models=MODELS, arms=ARMS, lr_grid=LRS, lambda_grid=LAMS,
                   search_seeds=SEARCH_SEEDS, final_seeds=FINAL_SEEDS, fixed=FIXED, selection=RULE,
                   checkpoint="epoch of best dev segment UAR among epochs >= min_epoch; ties lower dev loss",
                   adversary="GRL on last hidden layer; Linear(d,128)-ReLU-Linear(128,106 train speakers); lam warm-up 20 epochs",
                   psn="per-participant z-score of d-vectors and FVTC (every split, no labels)",
                   speaker_probe="dev, logistic regression on frozen last hidden layer, 2 within-speaker folds"),
              open(OUT / "config.json", "w"), indent=1)
    if a.phase == "search":
        jobs = [(r, m, arm, lr, lam, s, False) for m in MODELS for r in REPS for arm in ARMS
                for lr, lam in configs(arm) for s in SEARCH_SEEDS]
        log(f"search: {len(jobs)} runs, {a.workers} workers")
        pool_run(jobs, a.workers, log)
        log("search done")
    else:
        jobs, chosen = [], {}
        for r, m, arm in itertools.product(REPS, MODELS, ARMS):
            rows, best = select(r, m, arm)
            chosen[(r, m, arm)] = (rows, best)
            log(f"selected {r} {m} {arm}: lr {best['lr']:g} lam {best['adv_lambda']:g} dev UAR {best['dev_UAR']:.3f}")
            jobs += [(r, m, arm, best["lr"], best["adv_lambda"], s, True) for s in FINAL_SEEDS]
        jobs.sort(key=lambda j: (MODELS.index(j[1]), j[5] < 44))
        log(f"final: {len(jobs)} runs, {a.workers} workers")
        pool_run(jobs, a.workers, log)
        for (r, m, arm), (rows, best) in chosen.items():
            runs = [json.load(open(OUT / "runs" / f"{run_name(r, m, arm, best['lr'], best['adv_lambda'], s)}.json"))
                    for s in FINAL_SEEDS]
            json.dump(dict(pipeline=PIPE, rep=r, model=m, arm=arm, rule=RULE, search_table=rows, selected=best,
                           seeds=FINAL_SEEDS, best_epochs=[x["best_epoch"] for x in runs],
                           stopped_epochs=[x["stopped_epoch"] for x in runs],
                           runs=[{k: x[k] for k in ("seed", "best_epoch", "best_val", "dev", "dev_speaker_probe", "test")}
                                 for x in runs]),
                      open(OUT / "final" / f"{r}_{m}_{arm}.json", "w"), indent=1)
        log("final done")


if __name__ == "__main__":
    main()
