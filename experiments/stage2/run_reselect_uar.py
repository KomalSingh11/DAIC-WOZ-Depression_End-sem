"""Stage 2b — re-selection of the Stage 2 search by development-set UAR (approved by the user 2026-11-26).

Rule (fixed before any test result of a changed configuration was seen): per (pipeline, representation, model) cell, the
configuration (lr x class weights) with the highest mean segment-level dev UAR over search seeds 42/43; ties at 4 decimals ->
higher mean dev macro-F1. Search runs are REUSED unchanged: their checkpoints are still the epoch of best dev F1-D (changing the
checkpoint rule would require re-running the whole search — not approved). Final: seeds 42-46 of the selected configuration.

Sources (read only): results/stage2_depression/{runs,checkpoints}. Nothing in results/stage2_depression is written.
Per final run:
  * selected config == Stage 2 (F1-D) selection -> test metrics already exist; copied (test NOT re-evaluated).
  * seed 42/43 of a newly selected config        -> stage 2 checkpoint loaded, test evaluated once.
  * seed 44-46 of a newly selected config        -> trained here with the Stage 2 trainer/config, test evaluated once.
Outputs (results/stage2_uar_selection/): selection.json, runs/<name>.json (with "source"), checkpoints/ (new runs only),
final/<pipe>_<rep>_<model>.json, logs/.

    python experiments/stage2/run_reselect_uar.py --workers 8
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

SRC = S2.OUT
OUT = ROOT / "results" / "stage2_uar_selection"
RULE = "max mean segment-level dev UAR over search seeds 42/43; ties (4 decimals) -> mean dev macro-F1"


def select(pipe, rep, kind):
    rows = []
    for lr, cw in itertools.product(S2.LRS, S2.CWS):
        rs = [json.load(open(SRC / "runs" / f"{S2.run_name(pipe, rep, kind, lr, cw, s)}.json")) for s in S2.SEARCH_SEEDS]
        rows.append(dict(lr=lr, class_weights=cw,
                         dev_UAR=float(np.mean([r["dev"]["segment"]["UAR"] for r in rs])),
                         dev_UAR_seeds=[r["dev"]["segment"]["UAR"] for r in rs],
                         dev_MacroF1=float(np.mean([r["dev"]["segment"]["MacroF1"] for r in rs])),
                         dev_F1_D=float(np.mean([r["dev"]["segment"]["F1_D"] for r in rs])),
                         dev_frac_pred_D=float(np.mean([r["dev"]["frac_pred_depressed_segment"] for r in rs])),
                         best_epochs=[r["best_epoch"] for r in rs]))
    best = max(rows, key=lambda r: (round(r["dev_UAR"], 4), r["dev_MacroF1"]))
    return rows, best


def job(args):
    pipe, rep, kind, lr, cw, seed = args
    import torch
    from experiments.common.trainer import save_json, set_seed, train_logged
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    name = S2.run_name(pipe, rep, kind, lr, cw, seed)
    out = OUT / "runs" / f"{name}.json"
    if out.exists():
        return name, "exists", 0.0
    t0 = time.time()
    src = SRC / "runs" / f"{name}.json"
    if src.exists():
        res = json.load(open(src))
        if "test" in res:          # already the Stage 2 final model: copy, do not evaluate test again
            res["source"] = f"copied from {src.relative_to(ROOT)} (test evaluated in Stage 2 at {res.get('test_evaluated_at')})"
            save_json(res, out)
            return name, "copied", time.time() - t0
        data = S2.get_data(pipe, rep)
        model, key = S2.make_model(kind, data)
        model = model.cuda()
        model.load_state_dict(torch.load(SRC / "checkpoints" / f"{name}.pt", map_location="cuda"))
        dev_chk, _ = S2.evaluate(model, data, key, "dev")
        if abs(dev_chk["segment"]["UAR"] - res["dev"]["segment"]["UAR"]) > 1e-6:
            raise RuntimeError(f"{name}: reloaded checkpoint dev UAR {dev_chk['segment']['UAR']} != stored {res['dev']['segment']['UAR']}")
        res["test"], res["test_pred"] = S2.evaluate(model, data, key, "test")
        res["test_evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        res["source"] = f"search run {src.relative_to(ROOT)} (checkpoint reused; dev re-checked; test evaluated here, once)"
        save_json(res, out)
        return name, "test-evaluated", time.time() - t0
    data = S2.get_data(pipe, rep)
    set_seed(seed)
    model, key = S2.make_model(kind, data)
    model = model.cuda()
    logf = open(OUT / "logs" / "runs" / f"{name}.log", "a")
    P = lambda s: (logf.write(s + "\n"), logf.flush())
    r = train_logged(model, [data["train"][k] for k in key], data["train"]["y"],
                     [data["dev"][k] for k in key], data["dev"]["y"], lr=lr, class_weights=cw, seed=seed,
                     log_fn=P, **S2.FIXED)
    res = {"pipeline": pipe, "rep": rep, "model": kind, "lr": lr, "class_weights": cw, "seed": seed, **r}
    res["dev"], res["dev_pred"] = S2.evaluate(model, data, key, "dev")
    torch.save(model.state_dict(), OUT / "checkpoints" / f"{name}.pt")
    res["test"], res["test_pred"] = S2.evaluate(model, data, key, "test")
    res["test_evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["source"] = "trained here (Stage 2 trainer and fixed config, deterministic cuDNN)"
    save_json(res, out)
    return name, "trained", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for sub in ("runs", "checkpoints", "final", "logs/runs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "logs" / "reselect.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    chosen, jobs = {}, []
    for p, r, m in itertools.product(S2.PIPES, S2.REPS, S2.MODELS):
        rows, best = select(p, r, m)
        old = json.load(open(SRC / "final" / f"{p}_{r}_{m}.json"))["selected"]
        best["same_as_f1d_selection"] = (old["lr"], old["class_weights"]) == (best["lr"], best["class_weights"])
        chosen[(p, r, m)] = (rows, best)
        log(f"selected {p} {r} {m}: lr {best['lr']:g} cw {best['class_weights']} dev UAR {best['dev_UAR']:.3f}"
            f"{'' if best['same_as_f1d_selection'] else '  (changed from F1-D selection)'}")
        jobs += [(p, r, m, best["lr"], best["class_weights"], s) for s in S2.FINAL_SEEDS]
    json.dump(dict(rule=RULE, source=str(SRC.relative_to(ROOT)), fixed=S2.FIXED,
                   checkpoint_rule="unchanged from Stage 2: epoch of best dev F1-D (search runs reused)",
                   cells={f"{p}|{r}|{m}": dict(selected=b, search_table=rows) for (p, r, m), (rows, b) in chosen.items()}),
              open(OUT / "selection.json", "w"), indent=1)
    jobs.sort(key=lambda j: (S2.MODELS.index(j[2]), j[5] < 44))
    log(f"final: {len(jobs)} runs, {a.workers} workers")
    S2_OUT_LOG = log
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool:
        for i, (name, st, dt) in enumerate(pool.imap_unordered(job, jobs), 1):
            S2_OUT_LOG(f"[{i}/{len(jobs)}] {name}: {st} in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)")
    for (p, r, m), (rows, best) in chosen.items():
        runs = [json.load(open(OUT / "runs" / f"{S2.run_name(p, r, m, best['lr'], best['class_weights'], s)}.json"))
                for s in S2.FINAL_SEEDS]
        json.dump(dict(pipeline=p, rep=r, model=m, rule=RULE, search_table=rows, selected=best, seeds=S2.FINAL_SEEDS,
                       best_epochs=[x["best_epoch"] for x in runs], stopped_epochs=[x["stopped_epoch"] for x in runs],
                       sources=[x["source"] for x in runs],
                       runs=[{k: x[k] for k in ("seed", "best_epoch", "best_val", "dev", "test")} for x in runs]),
                  open(OUT / "final" / f"{p}_{r}_{m}.json", "w"), indent=1)
    log("final done")


if __name__ == "__main__":
    main()
