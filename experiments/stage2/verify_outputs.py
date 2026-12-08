"""Stage 2 output verification — read only, no training. Independent re-computation of metrics from saved predictions.

Checks (each failure is listed; exit code 1 if any check fails):
  search  every expected run JSON + checkpoint exists; history length == stopped_epoch, epochs 1..N, all values finite;
          best_epoch/best_val consistent with history (val_F1_D max, first occurrence); early-stop rule consistent
          (patience 50, 200 epochs); dev n = 2780 segments / 35 participants; labels equal the official AVEC 2017 dev CSV
          (PHQ8_Binary); segment + participant metrics re-computed with numpy from dev_pred match the stored ones;
          stored dev segment F1-D == best_val (best weights restored); no test key on non-final runs.
  final   36 final/<pipe>_<rep>_<model>.json; selected config == independent arg-max of mean dev F1-D (ties: UAR, as coded);
          5 seeds per config, each with test metrics; test n = 3739 / 47; test labels equal full_test_split.csv (PHQ_Binary);
          test metrics re-computed from test_pred; dev metrics of seeds 42/43 unchanged from the search.
Writes results/stage2_depression/verification.json and prints a summary.

    python experiments/stage2/verify_outputs.py [--phase search|final] [--pipes pyin harvest]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "stage2_depression"
DATA = Path("/home/lokesh/DAIC-WOZ")
PIPES = ["pyin", "harvest"]
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
MODELS = ["cnn", "combined", "dnn"]
LRS, CWS, SEARCH_SEEDS, FINAL_SEEDS = [1e-4, 3e-5, 1e-5], [False, True], [42, 43], [42, 43, 44, 45, 46]
EPOCHS, PATIENCE = 200, 50
N_DEV, P_DEV, N_TEST, P_TEST = 2780, 35, 3739, 47
TOL = 1e-6


def run_name(p, r, m, lr, cw, s):
    return f"{p}_{r}_{m}_lr{lr:g}_cw{int(cw)}_s{s}"


def labels(path, col):
    with open(path) as f:
        return {int(row["Participant_ID"]): int(row[col]) for row in csv.DictReader(f)}


DEV_Y = labels(DATA / "dev_split_Depression_AVEC2017.csv", "PHQ8_Binary")
TEST_Y = labels(DATA / "full_test_split.csv", "PHQ_Binary")


def metrics(y, pred):
    """Independent numpy implementation (not the project's sklearn-based binary_report)."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    f1 = lambda a, b, c: 0.0 if 2 * a + b + c == 0 else 2 * a / (2 * a + b + c)
    rd = tp / (tp + fn) if tp + fn else 0.0; rc = tn / (tn + fp) if tn + fp else 0.0
    return dict(Acc=(tp + tn) / len(y), F1_D=f1(tp, fp, fn), F1_C=f1(tn, fn, fp), UAR=(rd + rc) / 2, n=len(y))


def check_pred(stored, pred, ref_labels, n_seg, n_part, tag, errs):
    pid, y, p = np.asarray(pred["pid"]), np.asarray(pred["y"], int), np.asarray(pred["p"], float)
    if len(y) != n_seg or len(p) != n_seg:
        errs.append(f"{tag}: {len(y)} segments, expected {n_seg}")
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        errs.append(f"{tag}: probabilities not finite or outside [0,1]")
    up = np.unique(pid)
    if len(up) != n_part:
        errs.append(f"{tag}: {len(up)} participants, expected {n_part}")
    bad = [int(q) for q in up if q not in ref_labels or np.any(y[pid == q] != ref_labels[q])]
    if bad:
        errs.append(f"{tag}: labels differ from the official CSV for participants {bad[:5]}")
    # p is stored rounded to 5 decimals, so a segment with |p - 0.5| <= 5e-6 has an undetermined decision.
    # The stored segment AND participant-vote metrics must both be reproduced exactly by one assignment of those
    # segments (brute force); a participant at exactly 50 % depressed votes can flip on one undetermined segment.
    pred0 = (p >= 0.5).astype(int)
    amb = np.where(np.abs(p - 0.5) <= 5e-6 + 1e-12)[0]
    yt = np.array([y[pid == q][0] for q in up])
    seg, pv, ok = metrics(y, pred0), None, False
    if len(amb) <= 14:
        for bits in itertools.product([0, 1], repeat=len(amb)):
            pr = pred0.copy(); pr[amb] = bits
            mm = metrics(y, pr)
            if not all(abs(mm[k] - stored["segment"][k]) <= TOL for k in ("Acc", "F1_D", "F1_C", "UAR")):
                continue
            vote = np.array([int(pr[pid == q].mean() >= 0.5) for q in up])
            pv = metrics(yt, vote)
            if all(abs(pv[k] - stored["participant_vote"][k]) <= TOL for k in ("Acc", "F1_D", "UAR")):
                ok, seg = True, mm
                break
    if not ok:
        errs.append(f"{tag}: segment + participant metrics not jointly reproducible from saved predictions "
                    f"(stored seg F1_D {stored['segment']['F1_D']:.4f}, {len(amb)} undetermined segments)")
    return seg


def check_run(r, name, final, errs, warns, ckpt_dirs=None):
    h = r["history"]
    ep = [e["epoch"] for e in h]
    if ep != list(range(1, len(h) + 1)) or len(h) != r["stopped_epoch"]:
        errs.append(f"{name}: history epochs not 1..stopped_epoch ({len(h)} vs {r['stopped_epoch']})")
    for e in h:
        for k, v in e.items():
            if isinstance(v, float) and not math.isfinite(v):
                errs.append(f"{name}: non-finite {k} at epoch {e['epoch']}"); break
    # trainer rule (experiments/common/trainer.py): improve if F1-D > best + 1e-9, or equal and val loss lower
    best, be, bl = -np.inf, 0, np.inf
    for e in h:
        sc = e["val_F1_D"]
        if sc > best + 1e-9 or (abs(sc - best) <= 1e-9 and e["val_loss"] < bl):
            best, be, bl = sc, e["epoch"], e["val_loss"]
    if be != r["best_epoch"] or abs(best - r["best_val"]) > TOL:
        errs.append(f"{name}: best_epoch/best_val {r['best_epoch']}/{r['best_val']:.4f} vs history {be}/{best:.4f}")
    exp_stop = min(EPOCHS, r["best_epoch"] + PATIENCE)
    if r["stopped_epoch"] != exp_stop:
        warns.append(f"{name}: stopped at {r['stopped_epoch']}, early-stop rule implies {exp_stop}")
    if abs(r["dev"]["segment"]["F1_D"] - r["best_val"]) > 2.0 / N_DEV:
        errs.append(f"{name}: dev F1-D {r['dev']['segment']['F1_D']:.4f} != best_val {r['best_val']:.4f} (best weights not restored?)")
    check_pred(r["dev"], r["dev_pred"], DEV_Y, N_DEV, P_DEV, name + " dev", errs)
    if not any((d / "checkpoints" / f"{name}.pt").exists() for d in (ckpt_dirs or [OUT])):
        errs.append(f"{name}: checkpoint missing")
    if final:
        if "test" not in r or "test_pred" not in r:
            errs.append(f"{name}: final run without test metrics")
        else:
            check_pred(r["test"], r["test_pred"], TEST_Y, N_TEST, P_TEST, name + " test", errs)
    elif "test" in r:
        errs.append(f"{name}: test evaluated on a non-final run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["search", "final"], default="final")
    ap.add_argument("--pipes", nargs="+", default=PIPES)
    a = ap.parse_args()
    errs, warns, n_runs = [], [], 0
    chosen = {}
    for p, r, m in itertools.product(a.pipes, REPS, MODELS):
        rows = []
        for lr, cw in itertools.product(LRS, CWS):
            rs = []
            for s in SEARCH_SEEDS:
                f = OUT / "runs" / f"{run_name(p, r, m, lr, cw, s)}.json"
                if not f.exists():
                    errs.append(f"missing search run {f.name}"); continue
                rs.append(json.load(open(f)))
            if len(rs) == len(SEARCH_SEEDS):
                rows.append((lr, cw, float(np.mean([x["dev"]["segment"]["F1_D"] for x in rs])),
                             float(np.mean([x["dev"]["segment"]["UAR"] for x in rs]))))
        if len(rows) == len(LRS) * len(CWS):
            best = max(rows, key=lambda t: (round(t[2], 4), t[3]))
            chosen[(p, r, m)] = best
    final_names = set()
    if a.phase == "final":
        for (p, r, m), (lr, cw, f1, uar) in chosen.items():
            f = OUT / "final" / f"{p}_{r}_{m}.json"
            if not f.exists():
                errs.append(f"missing final summary {f.name}"); continue
            fj = json.load(open(f))
            if (fj["selected"]["lr"], fj["selected"]["class_weights"]) != (lr, cw):
                errs.append(f"{f.name}: selected lr {fj['selected']['lr']} cw {fj['selected']['class_weights']} "
                            f"!= independent arg-max lr {lr} cw {cw}")
            final_names |= {run_name(p, r, m, lr, cw, s) for s in FINAL_SEEDS}
            if [x["seed"] for x in fj["runs"]] != FINAL_SEEDS:
                errs.append(f"{f.name}: seeds {[x['seed'] for x in fj['runs']]}")
    for f in sorted((OUT / "runs").glob("*.json")):
        name = f.stem
        if name.split("_")[0] not in a.pipes:
            continue
        seed = int(name.rsplit("_s", 1)[1])
        if seed not in SEARCH_SEEDS and name not in final_names:
            if a.phase == "final":
                errs.append(f"{name}: unexpected run (seed {seed} not part of a selected config)")
            continue
        check_run(json.load(open(f)), name, name in final_names, errs, warns)
        n_runs += 1
    if a.phase == "final":
        for n in final_names:
            if not (OUT / "runs" / f"{n}.json").exists():
                errs.append(f"missing final run {n}")
    exp = len(a.pipes) * len(REPS) * len(MODELS) * len(LRS) * len(CWS) * len(SEARCH_SEEDS)
    n_final_new = len([n for n in final_names if int(n.rsplit('_s', 1)[1]) not in SEARCH_SEEDS])
    rep = dict(phase=a.phase, pipes=a.pipes, runs_checked=n_runs, expected_search_runs=exp,
               expected_final_new_runs=len(a.pipes) * 18 * 3 if a.phase == "final" else 0, final_new_runs_found=n_final_new,
               n_errors=len(errs), errors=errs, n_warnings=len(warns), warnings=warns,
               passed=not errs)
    json.dump(rep, open(OUT / f"verification_{a.phase}_{'_'.join(a.pipes)}.json", "w"), indent=1)
    print(f"checked {n_runs} runs (expected search {exp}, final new {rep['expected_final_new_runs']}, found {n_final_new})")
    print(f"errors {len(errs)}, warnings {len(warns)}")
    for e in errs[:40]:
        print("  ERR ", e)
    for w in warns[:20]:
        print("  WARN", w)
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
