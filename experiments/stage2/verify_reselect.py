"""Verification of Stage 2b (re-selection by dev UAR) — read only.

Checks: the selection is the independent arg-max of mean dev UAR (ties: macro-F1) recomputed from the Stage 2 search runs;
every cell has seeds 42-46 of that configuration; each final run passes the Stage 2 per-run checks (history, early stop,
checkpoint, labels vs official CSVs, metrics re-computed from saved predictions); copied runs are identical to their Stage 2
source; reused search runs keep the source history/dev metrics; counts of copied / test-evaluated / trained runs.
Writes results/stage2_uar_selection/verification.json.

    python experiments/stage2/verify_reselect.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stage2 import verify_outputs as V  # noqa: E402

SRC, OUT = ROOT / "results" / "stage2_depression", ROOT / "results" / "stage2_uar_selection"


def main():
    errs, warns, kinds = [], [], {"copied": 0, "test-evaluated": 0, "trained": 0}
    for p, r, m in itertools.product(V.PIPES, V.REPS, V.MODELS):
        rows = []
        for lr, cw in itertools.product(V.LRS, V.CWS):
            rs = [json.load(open(SRC / "runs" / f"{V.run_name(p, r, m, lr, cw, s)}.json")) for s in V.SEARCH_SEEDS]
            rows.append((lr, cw, float(np.mean([x["dev"]["segment"]["UAR"] for x in rs])),
                         float(np.mean([x["dev"]["segment"]["MacroF1"] for x in rs]))))
        lr, cw, _, _ = max(rows, key=lambda t: (round(t[2], 4), t[3]))
        f = OUT / "final" / f"{p}_{r}_{m}.json"
        if not f.exists():
            errs.append(f"missing {f.name}"); continue
        fj = json.load(open(f))
        if (fj["selected"]["lr"], fj["selected"]["class_weights"]) != (lr, cw):
            errs.append(f"{f.name}: selection differs from independent arg-max (lr {lr}, cw {cw})")
        if [x["seed"] for x in fj["runs"]] != V.FINAL_SEEDS:
            errs.append(f"{f.name}: seeds {[x['seed'] for x in fj['runs']]}")
        for s in V.FINAL_SEEDS:
            name = V.run_name(p, r, m, lr, cw, s)
            rp = OUT / "runs" / f"{name}.json"
            if not rp.exists():
                errs.append(f"missing run {name}"); continue
            x = json.load(open(rp))
            V.check_run(x, name, True, errs, warns, ckpt_dirs=[OUT, SRC])
            src = SRC / "runs" / f"{name}.json"
            src_x = json.load(open(src)) if src.exists() else None
            if x["source"].startswith("copied"):
                kinds["copied"] += 1
                if src_x is None or src_x.get("test") != x["test"] or src_x["dev"] != x["dev"]:
                    errs.append(f"{name}: copied run differs from its Stage 2 source")
            elif x["source"].startswith("search run"):
                kinds["test-evaluated"] += 1
                if src_x is None or "test" in src_x or src_x["dev"] != x["dev"] or src_x["history"] != x["history"]:
                    errs.append(f"{name}: reused search run inconsistent with source (or source already had test)")
            elif x["source"].startswith("trained"):
                kinds["trained"] += 1
                if src_x is not None:
                    errs.append(f"{name}: trained here although a Stage 2 run exists")
            else:
                errs.append(f"{name}: unknown source")
    n_files = len(list((OUT / "runs").glob("*.json")))
    if n_files != 180:
        errs.append(f"{n_files} run files in {OUT / 'runs'}, expected 180")
    rep = dict(runs=sum(kinds.values()), kinds=kinds, n_errors=len(errs), errors=errs, n_warnings=len(warns), warnings=warns,
               passed=not errs)
    json.dump(rep, open(OUT / "verification.json", "w"), indent=1)
    print(f"runs {rep['runs']} {kinds}; errors {len(errs)}, warnings {len(warns)}")
    for e in errs[:40]:
        print("  ERR ", e)
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
