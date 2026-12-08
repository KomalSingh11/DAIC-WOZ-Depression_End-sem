"""Stage 3 output verification — read only, independent of run_si.py's bookkeeping.

Per run: history epochs 1..stopped_epoch, finite values; best_epoch/best_val == trainer rule re-applied to the history
(dev segment UAR, epochs >= min_epoch, ties lower dev loss); early stop == min(200, best + 50); adversarial runs:
lambda warm-up schedule and adversary fields present, non-adversarial runs: none; dev metrics (segment + participant vote)
re-computed with numpy from dev_pred (experiments/stage2/verify_outputs.check_pred, labels vs the official CSV);
stored dev UAR == best_val; checkpoint exists; test only on final runs.
Selection: independent arg-max of mean dev UAR (4 decimals; ties mean macro-F1) per (rep, model, arm) == final/*.json;
5 final seeds each with test (re-computed from test_pred, labels vs full_test_split.csv) and a dev speaker probe;
final summary entries equal the run files; no unexpected run files.
Writes results/stage3_speaker_invariant/verification.json; exit 1 on any error.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "stage2"))
import numpy as np

import verify_outputs as V  # noqa: E402

OUT = ROOT / "results" / "stage3_speaker_invariant"
REPS, MODELS, ARMS = V.REPS, V.MODELS, ["base", "psn", "adv"]
LRS, LAMS = [1e-4, 1e-5], {"base": [0.0], "psn": [0.0], "adv": [0.3, 1.0]}
SEARCH, FINAL = [42, 43], [42, 43, 44, 45, 46]
MIN_EPOCH, PATIENCE, EPOCHS, WARMUP = 20, 50, 200, 20


def name(r, m, a, lr, lam, s):
    return f"pyin_{r}_{m}_{a}_lr{lr:g}_lam{lam:g}_s{s}"


def check_run(r, n, final, errs, warns):
    h = r["history"]
    if [e["epoch"] for e in h] != list(range(1, len(h) + 1)) or len(h) != r["stopped_epoch"]:
        errs.append(f"{n}: history epochs not 1..stopped_epoch")
    for e in h:
        if any(isinstance(v, float) and not math.isfinite(v) for v in e.values()):
            errs.append(f"{n}: non-finite value at epoch {e['epoch']}"); break
    best, be, bl = -np.inf, 0, np.inf
    for e in h:
        if e["epoch"] < MIN_EPOCH:
            continue
        sc = e["val_UAR"]
        if sc > best + 1e-9 or (abs(sc - best) <= 1e-9 and e["val_loss"] < bl):
            best, be, bl = sc, e["epoch"], e["val_loss"]
    if be != r["best_epoch"] or abs(best - r["best_val"]) > V.TOL:
        errs.append(f"{n}: best_epoch/best_val {r['best_epoch']}/{r['best_val']:.4f} vs history {be}/{best:.4f}")
    if r["best_epoch"] < MIN_EPOCH:
        errs.append(f"{n}: best epoch {r['best_epoch']} < min_epoch")
    if r["stopped_epoch"] != min(EPOCHS, r["best_epoch"] + PATIENCE):
        errs.append(f"{n}: stopped {r['stopped_epoch']} but rule implies {min(EPOCHS, r['best_epoch'] + PATIENCE)}")
    lam = r["adv_lambda"]
    if r["arm"] == "adv":
        exp = [lam * min(1.0, e["epoch"] / WARMUP) for e in h]
        got = [e.get("adv_lambda") for e in h]
        if any(g is None or abs(g - x) > 1e-12 for g, x in zip(got, exp)) or "train_spk_acc_running" not in h[-1]:
            errs.append(f"{n}: adversary schedule/fields wrong")
    elif lam != 0 or "adv_lambda" in h[0]:
        errs.append(f"{n}: adversary active in a non-adversarial arm")
    if abs(r["dev"]["segment"]["UAR"] - r["best_val"]) > 2.0 / V.N_DEV:
        errs.append(f"{n}: dev UAR {r['dev']['segment']['UAR']:.4f} != best_val {r['best_val']:.4f}")
    V.check_pred(r["dev"], r["dev_pred"], V.DEV_Y, V.N_DEV, V.P_DEV, n + " dev", errs)
    if not (OUT / "checkpoints" / f"{n}.pt").exists():
        errs.append(f"{n}: checkpoint missing")
    if final:
        if "test" not in r or "test_pred" not in r or "dev_speaker_probe" not in r:
            errs.append(f"{n}: final run without test metrics / speaker probe")
        else:
            V.check_pred(r["test"], r["test_pred"], V.TEST_Y, V.N_TEST, V.P_TEST, n + " test", errs)
            pr = r["dev_speaker_probe"]
            if pr["n_speakers"] != V.P_DEV or not 0 <= pr["acc"] <= 1 or abs(np.mean(pr["folds"]) - pr["acc"]) > 1e-12:
                errs.append(f"{n}: speaker probe malformed {pr}")
    elif "test" in r:
        errs.append(f"{n}: test evaluated on a non-final run")


def main():
    errs, warns = [], []
    finals, n_checked = set(), 0
    for r, m, a in itertools.product(REPS, MODELS, ARMS):
        rows = []
        for lr, lam in itertools.product(LRS, LAMS[a]):
            rs = [json.load(open(OUT / "runs" / f"{name(r, m, a, lr, lam, s)}.json")) for s in SEARCH]
            rows.append((lr, lam, float(np.mean([x["dev"]["segment"]["UAR"] for x in rs])),
                         float(np.mean([x["dev"]["segment"]["MacroF1"] for x in rs]))))
        lr, lam, _, _ = max(rows, key=lambda t: (round(t[2], 4), t[3]))
        f = OUT / "final" / f"{r}_{m}_{a}.json"
        if not f.exists():
            errs.append(f"missing {f.name}"); continue
        fj = json.load(open(f))
        if (fj["selected"]["lr"], fj["selected"]["adv_lambda"]) != (lr, lam):
            errs.append(f"{f.name}: selected {fj['selected']['lr']}/{fj['selected']['adv_lambda']} != arg-max {lr}/{lam}")
        if [x["seed"] for x in fj["runs"]] != FINAL:
            errs.append(f"{f.name}: seeds {[x['seed'] for x in fj['runs']]}")
        for x in fj["runs"]:
            run = json.load(open(OUT / "runs" / f"{name(r, m, a, lr, lam, x['seed'])}.json"))
            if any(x[k] != run[k] for k in ("best_epoch", "best_val", "dev", "dev_speaker_probe", "test")):
                errs.append(f"{f.name}: seed {x['seed']} summary differs from run file")
        finals |= {name(r, m, a, lr, lam, s) for s in FINAL}
    expected_search = {name(r, m, a, lr, lam, s) for r, m, a in itertools.product(REPS, MODELS, ARMS)
                       for lr, lam in itertools.product(LRS, LAMS[a]) for s in SEARCH}
    files = {f.stem for f in (OUT / "runs").glob("*.json")}
    for n in sorted(expected_search | finals):
        if n not in files:
            errs.append(f"missing run {n}"); continue
        check_run(json.load(open(OUT / "runs" / f"{n}.json")), n, n in finals, errs, warns)
        n_checked += 1
    for n in sorted(files - expected_search - finals):
        errs.append(f"unexpected run file {n}")
    rep = dict(runs_checked=n_checked, expected_search=len(expected_search), final_runs=len(finals),
               final_new=len(finals - expected_search), n_errors=len(errs), errors=errs, n_warnings=len(warns),
               warnings=warns, passed=not errs)
    json.dump(rep, open(OUT / "verification.json", "w"), indent=1)
    print(f"checked {n_checked} runs (search {len(expected_search)}, final {len(finals)}, new {len(finals - expected_search)})")
    print(f"errors {len(errs)}, warnings {len(warns)}")
    for e in errs[:40]:
        print("  ERR ", e)
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
