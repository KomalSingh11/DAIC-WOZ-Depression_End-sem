"""Stage 2b summary — selection by dev UAR vs the Stage 2 selection by dev F1-D. Reads saved JSON only (no training).

Sources: results/stage2_uar_selection/{final,runs}/*.json (this stage), results/stage2_depression/final/*.json (Stage 2).
Outputs: results/stage2_uar_selection/STAGE2B_RESULTS.md, stage2b_test_metrics.csv, key_facts.json, figures/
(curves/<pipe>_<rep>_<model> per cell, uar_vs_f1d_selection_{segment,participant_vote}).

    python experiments/stage2/summarize_uar.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.common import viz
from experiments.stage2.run_search import FINAL_SEEDS, PIPES, REPS, run_name
from experiments.stage2.summarize import FULL, full_metrics, level_decisions, trivial_baselines

OUT = ROOT / "results" / "stage2_uar_selection"
SRC = ROOT / "results" / "stage2_depression"
MODELS = ["dnn", "cnn", "combined"]
LEVELS = {"segment": "Segment", "participant_vote": "Participant (majority vote)"}
FIG = OUT / "figures"


def load(base):
    F = {}
    for p in PIPES:
        for r in REPS:
            for m in MODELS:
                fj = json.load(open(base / "final" / f"{p}_{r}_{m}.json"))
                sel = fj["selected"]
                fj["full_runs"] = [json.load(open(base / "runs" / f"{run_name(p, r, m, sel['lr'], sel['class_weights'], s)}.json"))
                                   for s in FINAL_SEEDS]
                F[(p, r, m)] = fj
    return F


def cell_metrics(fj, level, split="test"):
    per = [full_metrics(*level_decisions(x[f"{split}_pred"], level)) for x in fj["full_runs"]]
    return {k: (float(np.mean([d[k] for d in per])), float(np.std([d[k] for d in per]))) for k in FULL}


def f(m, s=None, nd=3):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def main():
    FIG.mkdir(parents=True, exist_ok=True); (FIG / "curves").mkdir(exist_ok=True)
    U, D = load(OUT), load(SRC)
    ver = json.load(open(OUT / "verification.json"))
    runsU = [x for fj in U.values() for x in fj["full_runs"]]
    runsD = [x for fj in D.values() for x in fj["full_runs"]]
    deg = lambda rs: sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in rs)
    ep1 = lambda rs: sum(x["best_epoch"] == 1 for x in rs)
    M = {lv: {k: cell_metrics(U[k], lv) for k in U} for lv in LEVELS}
    MD = {lv: {k: cell_metrics(D[k], lv) for k in D} for lv in LEVELS}
    changed = [k for k in U if not U[k]["selected"]["same_as_f1d_selection"]]
    facts = dict(
        cells=len(U), changed=len(changed), runs=len(runsU), kinds=ver["kinds"], verification_passed=ver["passed"],
        selected_dev_UAR_range=[min(U[k]["selected"]["dev_UAR"] for k in U), max(U[k]["selected"]["dev_UAR"] for k in U)],
        selected_class_weights=sum(U[k]["selected"]["class_weights"] for k in U),
        all_depressed_runs=dict(uar_sel=deg(runsU), f1d_sel=deg(runsD)),
        epoch1_runs=dict(uar_sel=ep1(runsU), f1d_sel=ep1(runsD)),
        **{f"{lv}_{k}": dict(
            uar_sel_range=[min(M[lv][c][k][0] for c in U), max(M[lv][c][k][0] for c in U)],
            f1d_sel_range=[min(MD[lv][c][k][0] for c in U), max(MD[lv][c][k][0] for c in U)],
            mean_delta_uar_minus_f1d=float(np.mean([M[lv][c][k][0] - MD[lv][c][k][0] for c in U])),
            mean_delta_changed_cells=float(np.mean([M[lv][c][k][0] - MD[lv][c][k][0] for c in changed])),
            cells_above_half=sum(M[lv][c][k][0] > 0.5 for c in U) if k == "UAR" else None)
           for lv in LEVELS for k in ("UAR", "F1_D")},
        harvest_minus_pyin_seg_UAR=float(np.mean([M["segment"][("harvest", r, m)]["UAR"][0] - M["segment"][("pyin", r, m)]["UAR"][0]
                                                  for r in REPS for m in MODELS])),
        best_cell_segment_UAR=max(((c, M["segment"][c]["UAR"][0]) for c in U), key=lambda t: t[1]),
        dev_to_test=dict(pearson_dev_sel_vs_test_seg_UAR=float(np.corrcoef([U[c]["selected"]["dev_UAR"] for c in U],
                                                                          [M["segment"][c]["UAR"][0] for c in U])[0, 1])))
    nd = [x["test"]["segment"]["UAR"] for x in runsU if x["test"]["frac_pred_depressed_segment"] < 0.95]
    facts["non_degenerate_runs"] = dict(n=len(nd), mean_seg_UAR=float(np.mean(nd)), range=[min(nd), max(nd)])
    facts["best_cell_segment_UAR"] = ["/".join(facts["best_cell_segment_UAR"][0]), facts["best_cell_segment_UAR"][1]]
    json.dump(facts, open(OUT / "key_facts.json", "w"), indent=1)

    # csv
    with open(OUT / "stage2b_test_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pipeline", "rep", "model", "lr", "class_weights", "changed", "level"] + [f"{k}_{s}" for k in FULL for s in ("mean", "std")])
        for c in U:
            for lv in LEVELS:
                w.writerow([*c, U[c]["selected"]["lr"], U[c]["selected"]["class_weights"], c in changed, lv]
                           + [v for k in FULL for v in M[lv][c][k]])

    # figures
    for lv in LEVELS:
        for pipe in PIPES:
            groups = [f"{m}\n{r.replace('sine_', 's-')}" for m in MODELS for r in REPS]
            viz.grouped_bars(groups, {"F1-D selection (Stage 2)": [MD[lv][(pipe, r, m)]["UAR"][0] for m in MODELS for r in REPS],
                                      "UAR selection (Stage 2b)": [M[lv][(pipe, r, m)]["UAR"][0] for m in MODELS for r in REPS]},
                             FIG / f"uar_vs_f1d_selection_{pipe}_{lv}", f"{pipe}: test UAR, {LEVELS[lv].lower()} (5 seeds)", "UAR",
                             errors={"F1-D selection (Stage 2)": [MD[lv][(pipe, r, m)]["UAR"][1] for m in MODELS for r in REPS],
                                     "UAR selection (Stage 2b)": [M[lv][(pipe, r, m)]["UAR"][1] for m in MODELS for r in REPS]},
                             ref=0.5, ref_label="chance", ylim=(0.3, 0.7), figsize=(14, 4.4))
    for c in changed:
        viz.training_curves(U[c]["full_runs"], FIG / "curves" / "_".join(c), f"{' / '.join(c)} — UAR-selected config, 5 seeds")

    # markdown
    L = ["# Stage 2b — re-selection of the Stage 2 search by development-set UAR", "",
         "Generated by `experiments/stage2/summarize_uar.py` from `results/stage2_uar_selection/{final,runs}` and "
         "`results/stage2_depression/final`. Training/selection: `experiments/stage2/run_reselect_uar.py`; verification: "
         f"`experiments/stage2/verify_reselect.py` → `verification.json` (**{'PASS' if ver['passed'] else 'FAIL'}**, "
         f"{ver['n_errors']} errors; runs: {ver['kinds']['copied']} copied from Stage 2, {ver['kinds']['test-evaluated']} reused "
         f"search checkpoints evaluated on test once, {ver['kinds']['trained']} trained).", "",
         "**Protocol.** Same 432 Stage 2 search runs (dev only). Rule fixed before any new test result: per cell the configuration with "
         "the highest mean segment-level dev UAR over seeds 42/43 (ties → dev macro-F1). **Checkpoints unchanged** (epoch of best "
         "dev F1-D; changing that needs a new search). Final: seeds 42–46 of the selected configuration, test once per run. "
         "Threshold 0.5; participant = majority vote.", "",
         f"**Changed cells:** {len(changed)} of {len(U)}. Selected dev UAR {f(facts['selected_dev_UAR_range'][0])}–"
         f"{f(facts['selected_dev_UAR_range'][1])} (dev chance = 0.5). Runs labelling every test segment depressed: "
         f"{deg(runsU)} / 180 (F1-D selection: {deg(runsD)}); epoch-1 checkpoints: {ep1(runsU)} (F1-D selection: {ep1(runsD)}).", "",
         "## A. Selection (dev only)", "",
         "| Pipeline | Model | Rep | lr | class w. | changed | search dev UAR (42/43) | dev % pred. D (search) | best epochs (42–46) |",
         "|---|---|---|---:|---|---|---:|---:|---|"]
    for p in PIPES:
        for m in MODELS:
            for r in REPS:
                s = U[(p, r, m)]["selected"]
                L.append(f"| {p} | {m} | {r} | {s['lr']:g} | {'on' if s['class_weights'] else 'off'} | "
                         f"{'yes' if (p, r, m) in changed else '–'} | {f(s['dev_UAR'])} | {100*s['dev_frac_pred_D']:.1f} | "
                         f"{', '.join(map(str, U[(p, r, m)]['best_epochs']))} |")
    for lv, title in LEVELS.items():
        ref = next(iter(U.values()))["full_runs"][0]["test_pred"]
        L += ["", f"## B. Test — {title} (5 seeds, mean ± std)", "",
              "| Pipeline | Model | Rep | % pred. D | F1-D | F1-C | UAR | Acc | UAR (F1-D selection) | Δ UAR |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for nm, b in trivial_baselines(ref, lv).items():
            L.append(f"| baseline | {nm} | – | {b['pct_pred_D']:.1f} | {f(b['F1_D'])} | {f(b['F1_C'])} | {f(b['UAR'])} | {f(b['Acc'])} | – | – |")
        for p in PIPES:
            for m in MODELS:
                for r in REPS:
                    x, y = M[lv][(p, r, m)], MD[lv][(p, r, m)]
                    L.append(f"| {p} | {m} | {r} | {x['pct_pred_D'][0]:.1f} | {f(*x['F1_D'])} | {f(*x['F1_C'])} | {f(*x['UAR'])} | "
                             f"{f(*x['Acc'])} | {f(y['UAR'][0])} | {x['UAR'][0] - y['UAR'][0]:+.3f} |")
    s_, p_ = facts["segment_UAR"], facts["participant_vote_UAR"]
    L += ["", "## C. Summary", "",
          f"- Test UAR per cell: segment {f(s_['uar_sel_range'][0])}–{f(s_['uar_sel_range'][1])} "
          f"({s_['cells_above_half']} of 36 cells above 0.5; F1-D selection {f(s_['f1d_sel_range'][0])}–{f(s_['f1d_sel_range'][1])}); "
          f"participant {f(p_['uar_sel_range'][0])}–{f(p_['uar_sel_range'][1])} ({p_['cells_above_half']} of 36 above 0.5).",
          f"- Mean change vs F1-D selection, segment UAR: {s_['mean_delta_uar_minus_f1d']:+.3f} over all cells, "
          f"{s_['mean_delta_changed_cells']:+.3f} over the {len(changed)} changed cells; participant UAR "
          f"{p_['mean_delta_uar_minus_f1d']:+.3f} / {p_['mean_delta_changed_cells']:+.3f}.",
          f"- Best cell (segment UAR): {facts['best_cell_segment_UAR'][0]} = {f(facts['best_cell_segment_UAR'][1])}.",
          f"- Non-degenerate runs (< 95 % predicted depressed): {facts['non_degenerate_runs']['n']}, mean segment UAR "
          f"{f(facts['non_degenerate_runs']['mean_seg_UAR'])} (range {f(facts['non_degenerate_runs']['range'][0])}–"
          f"{f(facts['non_degenerate_runs']['range'][1])}).",
          f"- Harvest − pYIN, mean segment UAR: {facts['harvest_minus_pyin_seg_UAR']:+.3f}.",
          f"- Correlation of selected dev UAR with test segment UAR over the 36 cells: "
          f"r = {facts['dev_to_test']['pearson_dev_sel_vs_test_seg_UAR']:+.2f}.", "",
          "## Figures (`figures/`, PNG + PDF)", "",
          "- `uar_vs_f1d_selection_<pipeline>_<level>`: test UAR per cell under both selection rules.",
          "- `curves/<pipeline>_<rep>_<model>`: training/dev curves of the changed cells (mean ± std over 5 seeds)."]
    (OUT / "STAGE2B_RESULTS.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "STAGE2B_RESULTS.md")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
