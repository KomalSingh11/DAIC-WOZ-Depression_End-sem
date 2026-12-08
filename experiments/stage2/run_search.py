"""Stage 2 — depression detection with a controlled development-set search, pYIN vs Harvest pipelines.

Identical for both pipelines: rule-E segments, official AVEC splits, models (src/models/networks.py: DepressionDNN,
DilatedCNN, CombinedDepressionNet), inputs (raw Resemblyzer d-vectors; 'centered' FVTC from the representation's own
re-estimated formants — the variant used by results/main_paper), Adam, batch 16, <= 200 epochs, l2 0.01 on FC weights,
trainer experiments/common/trainer.py:train_logged.

Searched on the development set only (selection metric: segment-level dev F1 of the depressed class, F1-D):
    learning rate      {1e-4, 3e-5, 1e-5}
    class weights      {none, inverse class frequency on train}
    early stopping     checkpoint = epoch of best dev F1-D, patience 50 (see README: patience is not a free choice
                       under best-checkpoint selection — a longer patience can only find an equal or better dev F1-D)
Search seeds 42, 43; config chosen per (pipeline, representation, model) by the mean dev F1-D over the search seeds
(ties: mean dev UAR). Final: the chosen config with seeds 42–46 (42/43 reused from the search, 44–46 trained);
the test set is evaluated only for these final models, once each.

Inputs
  pyin   : results/main_paper/cache/<rep>_centered.npz (read only; the cached pYIN features of the baselines)
  harvest: results/harvest/embeddings/harvest_<rep>.npz + results/stage2_depression/formants_harvest/<rep>/<pid>.npz
Outputs (results/stage2_depression/)
  runs/<pipe>_<rep>_<model>_lr<lr>_cw<0|1>_s<seed>.json   history, best epoch, dev metrics (+ test for final configs)
  checkpoints/<same>.pt        final/<pipe>_<rep>_<model>.json  (selection table + chosen config + test runs)
  logs/search.log

    python experiments/stage2/run_search.py --phase search --workers 8
    python experiments/stage2/run_search.py --phase final  --workers 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

OUT = ROOT / "results" / "stage2_depression"
PIPES = ["pyin", "harvest"]
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
MODELS = ["cnn", "combined", "dnn"]             # longest first for load balancing
LRS = [1e-4, 3e-5, 1e-5]
CWS = [False, True]
SEARCH_SEEDS = [42, 43]
FINAL_SEEDS = [42, 43, 44, 45, 46]
FIXED = dict(epochs=200, patience=50, batch_size=16, fc_l2=0.01, select="F1_D")


def run_name(pipe, rep, model, lr, cw, seed):
    return f"{pipe}_{rep}_{model}_lr{lr:g}_cw{int(cw)}_s{seed}"


def build_harvest_cache(rep):
    from experiments.common.data import load_segments
    from diagnose_fvtc import centered_fvtc
    f = OUT / "cache" / f"harvest_{rep}_centered.npz"
    if f.exists():
        return
    segs = load_segments()
    d = np.load(ROOT / "results" / "harvest" / "embeddings" / f"harvest_{rep}.npz")
    E, present_e = d["E"], d["present"]
    F = np.zeros((len(segs), 9, 101), np.float32); present_f = np.zeros(len(segs), bool)
    cur, fd = None, None
    for i, s in enumerate(segs):
        pid = int(s["participant_id"])
        if pid != cur:
            cur, fd = pid, np.load(OUT / "formants_harvest" / rep / f"{pid}.npz")
        k = f"seg_{s['segment_id']}"
        if k in fd.files:
            F[i] = centered_fvtc(fd[k], 100); present_f[i] = True
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, E=E, F=F, present=present_e & present_f, present_e=present_e, present_f=present_f)


def load_inputs(pipe, rep):
    f = (ROOT / "results" / "main_paper" / "cache" / f"{rep}_centered.npz") if pipe == "pyin" \
        else (OUT / "cache" / f"harvest_{rep}_centered.npz")
    d = np.load(f)
    return d["E"].astype(np.float32), d["F"].astype(np.float32), d["present"]


_DATA = {}


def get_data(pipe, rep):
    import torch
    from experiments.common.data import segment_table
    if (pipe, rep) not in _DATA:
        _DATA.clear()
        df = segment_table()
        E, F, present = load_inputs(pipe, rep)
        dev = torch.device("cuda")
        m = {s: (df.split.values == s) & present for s in ("train", "dev", "test")}
        T = lambda a: torch.tensor(a, device=dev)
        _DATA[(pipe, rep)] = {s: dict(E=T(E[m[s]]), F=T(F[m[s]]), y=T(df.label.values[m[s]]).long(),
                                      pid=df.pid.values[m[s]]) for s in m}
    return _DATA[(pipe, rep)]


def make_model(kind, data):
    from src.models.networks import CombinedDepressionNet, DepressionDNN, DilatedCNN
    E, F = data["train"]["E"], data["train"]["F"]
    if kind == "dnn":
        return DepressionDNN(E.shape[1]), ("E",)
    if kind == "cnn":
        return DilatedCNN(F.shape[1], n_delays=F.shape[2]), ("F",)
    return CombinedDepressionNet(E.shape[1], F.shape[1], F.shape[2]), ("E", "F")


def evaluate(model, data, key, s):
    from experiments.common.metrics import aggregate_participants, binary_report
    from experiments.common.trainer import predict_proba
    p = predict_proba(model, [data[s][k] for k in key])[:, 1]
    y = data[s]["y"].cpu().numpy()
    pids, yt, ys, ymean, yvote = aggregate_participants(data[s]["pid"], y, p)
    pred = (p >= 0.5).astype(int)
    return {"segment": binary_report(y, pred, p), "participant_vote": binary_report(yt, yvote, ys),
            "participant_meanprob": binary_report(yt, ymean, ys),
            "frac_pred_depressed_segment": float(pred.mean()), "frac_pred_depressed_participant_vote": float(np.mean(yvote))}, \
        {"pid": data[s]["pid"].tolist(), "y": y.tolist(), "p": np.round(p, 5).tolist()}


def job(args):
    """Train (if needed) one run; optionally evaluate the test set (final configs only)."""
    pipe, rep, kind, lr, cw, seed, with_test = args
    import torch
    from experiments.common.trainer import save_json, set_seed, train_logged
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True   # repeatable runs per seed (baselines did not set this)
    torch.backends.cudnn.benchmark = False
    name = run_name(pipe, rep, kind, lr, cw, seed)
    rp, cp = OUT / "runs" / f"{name}.json", OUT / "checkpoints" / f"{name}.pt"
    res = json.load(open(rp)) if rp.exists() else None
    if res is not None and (not with_test or "test" in res):
        return name, "exists", 0.0
    t0 = time.time()
    data = get_data(pipe, rep)
    set_seed(seed)
    model, key = make_model(kind, data)
    model = model.cuda()
    logf = open(OUT / "logs" / "runs" / f"{name}.log", "a")
    P = lambda s: (logf.write(s + "\n"), logf.flush())
    if res is None:
        r = train_logged(model, [data["train"][k] for k in key], data["train"]["y"],
                         [data["dev"][k] for k in key], data["dev"]["y"], lr=lr, class_weights=cw, seed=seed,
                         log_fn=P, **FIXED)
        res = {"pipeline": pipe, "rep": rep, "model": kind, "lr": lr, "class_weights": cw, "seed": seed, **r}
        res["dev"], res["dev_pred"] = evaluate(model, data, key, "dev")
        torch.save(model.state_dict(), cp)
    else:
        model.load_state_dict(torch.load(cp, map_location="cuda"))
    if with_test:
        res["test"], res["test_pred"] = evaluate(model, data, key, "test")
        res["test_evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(res, rp)
    return name, "done", time.time() - t0


def pool_run(jobs, workers, log):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(workers, maxtasksperchild=8) as pool:
        for i, (name, st, dt) in enumerate(pool.imap_unordered(job, jobs), 1):
            log(f"[{i}/{len(jobs)}] {name}: {st} in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)")


def select(pipe, rep, kind):
    rows = []
    for lr, cw in itertools.product(LRS, CWS):
        rs = [json.load(open(OUT / "runs" / f"{run_name(pipe, rep, kind, lr, cw, s)}.json")) for s in SEARCH_SEEDS]
        rows.append(dict(lr=lr, class_weights=cw,
                         dev_F1_D=float(np.mean([r["dev"]["segment"]["F1_D"] for r in rs])),
                         dev_F1_D_seeds=[r["dev"]["segment"]["F1_D"] for r in rs],
                         dev_UAR=float(np.mean([r["dev"]["segment"]["UAR"] for r in rs])),
                         dev_frac_pred_D=float(np.mean([r["dev"]["frac_pred_depressed_segment"] for r in rs])),
                         best_epochs=[r["best_epoch"] for r in rs]))
    best = max(rows, key=lambda r: (round(r["dev_F1_D"], 4), r["dev_UAR"]))
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["search", "final"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pipes", nargs="+", default=PIPES)
    ap.add_argument("--reps", nargs="+", default=REPS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    for sub in ("runs", "checkpoints", "final", "logs/runs", "cache"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "logs" / f"{a.phase}.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    json.dump(dict(pipelines=PIPES, reps=REPS, models=MODELS, lr_grid=LRS, class_weight_grid=CWS,
                   search_seeds=SEARCH_SEEDS, final_seeds=FINAL_SEEDS, fixed=FIXED,
                   selection="max mean segment-level dev F1-D over search seeds; ties -> dev UAR",
                   fvtc_variant="centered", embeddings="Resemblyzer d-vector, raw (no standardisation, as original)",
                   threshold=0.5, participant_level="majority vote of segment decisions (primary) and mean probability"),
              open(OUT / "config.json", "w"), indent=1)
    if "harvest" in a.pipes:
        for rep in a.reps:
            build_harvest_cache(rep)
    if a.phase == "search":
        jobs = [(p, r, m, lr, cw, s, False) for m in a.models for r in a.reps for lr, cw in itertools.product(LRS, CWS)
                for s in SEARCH_SEEDS for p in a.pipes]
        log(f"search: {len(jobs)} runs, {a.workers} workers")
        pool_run(jobs, a.workers, log)
    else:
        jobs, chosen = [], {}
        for p, r, m in itertools.product(a.pipes, a.reps, a.models):
            rows, best = select(p, r, m)
            chosen[(p, r, m)] = (rows, best)
            log(f"selected {p} {r} {m}: lr {best['lr']:g} cw {best['class_weights']} dev F1-D {best['dev_F1_D']:.3f}")
            jobs += [(p, r, m, best["lr"], best["class_weights"], s, True) for s in FINAL_SEEDS]
        jobs.sort(key=lambda j: MODELS.index(j[2]))
        log(f"final: {len(jobs)} runs, {a.workers} workers")
        pool_run(jobs, a.workers, log)
        for (p, r, m), (rows, best) in chosen.items():
            runs = [json.load(open(OUT / "runs" / f"{run_name(p, r, m, best['lr'], best['class_weights'], s)}.json"))
                    for s in FINAL_SEEDS]
            json.dump(dict(pipeline=p, rep=r, model=m, search_table=rows, selected=best,
                           seeds=FINAL_SEEDS, best_epochs=[x["best_epoch"] for x in runs],
                           stopped_epochs=[x["stopped_epoch"] for x in runs],
                           runs=[{k: x[k] for k in ("seed", "best_epoch", "best_val", "dev", "test")} for x in runs]),
                      open(OUT / "final" / f"{p}_{r}_{m}.json", "w"), indent=1)
        log("final done")


if __name__ == "__main__":
    main()
