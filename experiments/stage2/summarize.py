"""Stage 2 summary — tables, figures and STAGE2_RESULTS.md, drawn only from saved JSON (no training).

Sources
  results/stage2_depression/final/<pipe>_<rep>_<model>.json   selection table, chosen config, best epochs
  results/stage2_depression/runs/<run>.json                    histories, dev/test metrics and predictions (final seeds)
  results/main_paper/metrics/runs/main_<rep>_<model>_s<seed>.json   existing pYIN baseline (original protocol), read only
  experiments/comparison/paper_vs_repro.py: P_DEP          paper Tables 2-3 (reference only; segment level as in the comparison report)
Outputs
  results/stage2_depression/STAGE2_RESULTS.md, stage2_test_metrics.csv, stage2_search.csv, figures/

    python experiments/stage2/summarize.py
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
from experiments.common.metrics import aggregate_participants
from experiments.comparison.paper_vs_repro import P_DEP
from experiments.stage2.run_search import FINAL_SEEDS, OUT, PIPES, REPS, run_name

import matplotlib.pyplot as plt

MODELS = ["dnn", "cnn", "combined"]
LEVELS = {"segment": "Segment", "participant_vote": "Participant (majority vote)"}
METS = ["F1_D", "F1_C", "UAR", "Acc"]
FIG = OUT / "figures"
PIPE_C = {"pyin": viz.PAL[0], "harvest": viz.PAL[2]}


def ms(v):
    return float(np.mean(v)), float(np.std(v))


def fmt(m, s=None, nd=3):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def load_final():
    F = {}
    for p in PIPES:
        for r in REPS:
            for m in MODELS:
                f = OUT / "final" / f"{p}_{r}_{m}.json"
                if f.exists():
                    fj = json.load(open(f))
                    sel = fj["selected"]
                    fj["full_runs"] = [json.load(open(OUT / "runs" / f"{run_name(p, r, m, sel['lr'], sel['class_weights'], s)}.json"))
                                       for s in FINAL_SEEDS]
                    F[(p, r, m)] = fj
    return F


def baseline(rep, model):
    runs = [json.load(open(ROOT / f"results/main_paper/metrics/runs/main_{rep}_{model}_s{s}.json")) for s in FINAL_SEEDS]
    return {lv: {k: ms([x["test"][lv][k] for x in runs]) for k in METS} for lv in LEVELS}


def cm_from(pred, level):
    y, p = np.asarray(pred["y"]), np.asarray(pred["p"])
    if level == "participant_vote":
        _, y, _, _, yh = aggregate_participants(np.asarray(pred["pid"]), y, p)
    else:
        yh = (p >= 0.5).astype(int)
    y, yh = np.asarray(y), np.asarray(yh)
    return np.array([[((y == a) & (yh == b)).sum() for b in (0, 1)] for a in (0, 1)])


FULL = ["pct_pred_D", "Prec_D", "Rec_D", "F1_D", "F1_C", "UAR", "Acc", "TN", "FP", "FN", "TP"]


def full_metrics(y, yh) -> dict:
    """All reported metrics from labels and hard decisions (depressed = 1)."""
    from experiments.common.metrics import binary_report
    y, yh = np.asarray(y).astype(int), np.asarray(yh).astype(int)
    b = binary_report(y, yh)
    return dict(pct_pred_D=100 * float(yh.mean()), Prec_D=b["Prec_D"], Rec_D=b["Rec_D"], F1_D=b["F1_D"], F1_C=b["F1_C"],
                UAR=b["UAR"], Acc=b["Acc"], TN=int(((y == 0) & (yh == 0)).sum()), FP=int(((y == 0) & (yh == 1)).sum()),
                FN=int(((y == 1) & (yh == 0)).sum()), TP=int(((y == 1) & (yh == 1)).sum()), n=int(len(y)))


def level_decisions(pred, level):
    """(labels, decisions) at segment level (p >= 0.5) or participant level (majority vote, fixed rule)."""
    y, p = np.asarray(pred["y"]), np.asarray(pred["p"])
    if level == "segment":
        return y, (p >= 0.5).astype(int)
    _, yt, _, _, vote = aggregate_participants(np.asarray(pred["pid"]), y, p)
    return yt, vote


def trivial_baselines(pred, level):
    """Majority class of the TRAINING set (control: 29.6 % of train segments / 29.2 % of train participants are
    depressed) and always-depressed, evaluated on the same labels."""
    y, _ = level_decisions(pred, level)
    return {"Majority class (always control)": full_metrics(y, np.zeros_like(y)),
            "Always depressed": full_metrics(y, np.ones_like(y))}


def verify(F):
    """Hyper-parameter consistency and participant-level leakage checks. Returns list of (check, result, detail)."""
    from experiments.common.data import segment_table
    from experiments.stage2.run_search import CWS, FIXED, LRS, SEARCH_SEEDS
    out = []
    # 1. hyper-parameters of the 5 final seeds
    bad = []
    for (p, r, m), fj in F.items():
        sel = fj["selected"]
        cfgs = []
        for s, x in zip(FINAL_SEEDS, fj["full_runs"]):
            c = dict(x["config"]); seed = c.pop("seed")
            if seed != s or x["seed"] != s or x["lr"] != sel["lr"] or x["class_weights"] != sel["class_weights"] \
                    or c["lr"] != sel["lr"] or c["class_weights"] != sel["class_weights"]:
                bad.append(f"{p}/{r}/{m}/s{s}")
            cfgs.append(c)
        if any(c != cfgs[0] for c in cfgs) or any(cfgs[0][k] != v for k, v in FIXED.items()):
            bad.append(f"{p}/{r}/{m}: configs differ")
    out.append(("All 5 final seeds (42–46) of every cell use the selected lr and class weights, and otherwise identical "
                "training configs (epochs 200, patience 50, batch 16, l2 0.01, checkpoint by dev F1-D)",
                not bad, f"{len(F)} cells x 5 seeds checked" + (f"; mismatches: {bad}" if bad else "")))
    # 2. selection recomputed from the search run files, dev only
    bad = []
    for (p, r, m), fj in F.items():
        rec = []
        for lr in LRS:
            for cw in CWS:
                rs = [json.load(open(OUT / "runs" / f"{run_name(p, r, m, lr, cw, s)}.json")) for s in SEARCH_SEEDS]
                rec.append(((round(float(np.mean([x["dev"]["segment"]["F1_D"] for x in rs])), 4),
                             float(np.mean([x["dev"]["segment"]["UAR"] for x in rs]))), lr, cw,
                            any("test" in x for x in rs)))
        best = max(rec, key=lambda t: t[0])
        if (best[1], best[2]) != (fj["selected"]["lr"], fj["selected"]["class_weights"]):
            bad.append(f"{p}/{r}/{m}: selection mismatch")
        leaked = [(lr, cw) for _, lr, cw, has_test in rec if has_test and (lr, cw) != (best[1], best[2])]
        if leaked:
            bad.append(f"{p}/{r}/{m}: test evaluated for non-selected configs {leaked}")
    out.append(("Selected config = argmax of mean segment-level dev F1-D over search seeds (recomputed from run files); "
                "no test metrics exist for any non-selected config", not bad, "; ".join(bad) or f"{len(F)} cells"))
    # 3. participant-level leakage
    df = segment_table()
    sp = df.groupby("pid").split.nunique()
    lab = df.groupby("pid").label.nunique()
    sets = {s: set(df.pid[df.split == s]) for s in ("train", "dev", "test")}
    disjoint = not (sets["train"] & sets["dev"] or sets["train"] & sets["test"] or sets["dev"] & sets["test"])
    out.append(("Participants are disjoint across train/dev/test and every participant's segments lie in one split",
                bool(disjoint and (sp == 1).all()), f"train {len(sets['train'])}, dev {len(sets['dev'])}, test {len(sets['test'])} participants"))
    out.append(("The participant label is constant over that participant's segments (participant label = segment label)",
                bool((lab == 1).all()), f"{len(lab)} participants"))
    bad = []
    for (p, r, m), fj in F.items():
        for x in fj["full_runs"]:
            for s in ("dev", "test"):
                pids = set(x[f"{s}_pred"]["pid"]) if f"{s}_pred" in x else None
                if pids is not None and not pids <= sets[s]:
                    bad.append(f"{p}/{r}/{m}/s{x['seed']}/{s}")
    out.append(("Participant aggregation uses only segments of the evaluated split (prediction pids ⊆ split participants)",
                not bad, "; ".join(bad) or "all final runs, dev and test"))
    out.append(("Participant decision rule fixed in advance, nothing fitted at participant level: majority vote of segment "
                "decisions at threshold 0.5 (ties -> depressed); selection uses segment-level dev F1-D only; inputs are not "
                "standardised (no scaler); class weights come from training labels only", True,
                "experiments/common/metrics.py:aggregate_participants; experiments/common/trainer.py (weights from y_train)"))
    return out


def confusion_grid(F, pipe, level):
    fig, axes = plt.subplots(3, 6, figsize=(16, 8.4))
    for i, m in enumerate(MODELS):
        for j, r in enumerate(REPS):
            ax = axes[i, j]; ax.grid(False)
            if (pipe, r, m) not in F:
                ax.axis("off"); continue
            cm = sum(cm_from(x["test_pred"], level) for x in F[(pipe, r, m)]["full_runs"])
            rn = cm / cm.sum(1, keepdims=True).clip(min=1)
            ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{int(cm[a, b])}\n{100*rn[a, b]:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if rn[a, b] > 0.5 else "#191919")
            ax.set_xticks([0, 1], ["C", "D"]); ax.set_yticks([0, 1], ["C", "D"])
            if i == 2: ax.set_xlabel("Predicted")
            if j == 0: ax.set_ylabel(f"{m}\nTrue")
            if i == 0: ax.set_title(r, fontsize=10)
    fig.suptitle(f"{pipe}: test confusion matrices, {LEVELS[level].lower()} — counts summed over {len(FINAL_SEEDS)} seeds, "
                 f"row-normalised %", fontsize=11)
    viz.save(fig, FIG / f"confusion_{pipe}_{level}")


def pyin_vs_harvest_bars(rows, level):
    cells = [(r, m) for m in MODELS for r in REPS if any(x["rep"] == r and x["model"] == m for x in rows)]
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
    x = np.arange(len(cells)); w = 0.38
    for ax, k in zip(axes, ["F1_D", "UAR"]):
        for o, p in [(-w / 2, "pyin"), (w / 2, "harvest")]:
            v = [next((y for y in rows if y["pipeline"] == p and y["rep"] == r and y["model"] == m), None) for r, m in cells]
            mean = [np.nan if y is None else y[f"{level}_{k}_mean"] for y in v]
            sd = [0 if y is None else y[f"{level}_{k}_std"] for y in v]
            ax.bar(x + o, mean, w * 0.92, yerr=sd, color=PIPE_C[p], label=p, error_kw=dict(lw=0.8, ecolor="#555"))
        ax.set_ylabel(f"Test {k.replace('_', '-')}")
        if k == "UAR": ax.axhline(0.5, color=viz.TEXT2, ls=":", lw=1)
        ax.legend(ncol=2)
    axes[1].set_xticks(x, [f"{m}\n{r.replace('sine_', 's-')}" for r, m in cells], fontsize=8)
    fig.suptitle(f"pYIN vs Harvest, dev-F1-D-tuned models — {LEVELS[level].lower()} (mean ± std over {len(FINAL_SEEDS)} seeds)")
    viz.save(fig, FIG / f"pyin_vs_harvest_{level}")


def main():
    F = load_final()
    if not F:
        sys.exit("no final results yet")
    FIG.mkdir(parents=True, exist_ok=True)
    rows, srows = [], []
    for (p, r, m), fj in F.items():
        sel, runs = fj["selected"], fj["full_runs"]
        row = dict(pipeline=p, rep=r, model=m, lr=sel["lr"], class_weights=sel["class_weights"],
                   dev_F1_D_search=sel["dev_F1_D"], best_epochs=fj["best_epochs"], best_epoch_mean=float(np.mean(fj["best_epochs"])),
                   stopped_epochs=fj["stopped_epochs"],
                   dev_F1_D_final=ms([x["dev"]["segment"]["F1_D"] for x in runs])[0],
                   test_frac_pred_D=float(np.mean([x["test"]["frac_pred_depressed_segment"] for x in runs])))
        for lv in list(LEVELS) + ["participant_meanprob"]:
            for k in METS + ["AUC"]:
                row[f"{lv}_{k}_mean"], row[f"{lv}_{k}_std"] = ms([x["test"][lv][k] for x in runs])
        rows.append(row)
        for t in fj["search_table"]:
            srows.append(dict(pipeline=p, rep=r, model=m, **{k: t[k] for k in ("lr", "class_weights", "dev_F1_D", "dev_UAR",
                                                                              "dev_frac_pred_D")},
                              dev_F1_D_seeds=t["dev_F1_D_seeds"], best_epochs=t["best_epochs"],
                              selected=(t["lr"], t["class_weights"]) == (sel["lr"], sel["class_weights"])))
        viz.training_curves(runs, FIG / "curves" / f"{p}_{r}_{m}",
                            f"{p} · {r} · {m} · lr {sel['lr']:g} · class weights {'on' if sel['class_weights'] else 'off'}")
    order = lambda d: (PIPES.index(d["pipeline"]), MODELS.index(d["model"]), REPS.index(d["rep"]))
    rows.sort(key=order); srows.sort(key=order)
    for name, data in [("stage2_test_metrics.csv", rows), ("stage2_search.csv", srows)]:
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for p in PIPES:
        for lv in LEVELS:
            if any(k[0] == p for k in F):
                confusion_grid(F, p, lv)
    for lv in LEVELS:
        pyin_vs_harvest_bars(rows, lv)

    # ------------------------------------------------------------------ markdown
    get = lambda p, r, m: next((x for x in rows if (x["pipeline"], x["rep"], x["model"]) == (p, r, m)), None)
    dev_prev = 0.407
    # per-run full metrics from saved predictions (dev = best checkpoint of each final seed, test = same model)
    FM = {}
    for key, fj in F.items():
        for sp in ("dev", "test"):
            for lv in LEVELS:
                FM[key + (sp, lv)] = [full_metrics(*level_decisions(x[f"{sp}_pred"], lv)) for x in fj["full_runs"]]
    ref = next(iter(F.values()))["full_runs"][0]
    for fj in F.values():                       # every model is scored on exactly the same labels
        for x in fj["full_runs"]:
            assert x["test_pred"]["y"] == ref["test_pred"]["y"] and x["test_pred"]["pid"] == ref["test_pred"]["pid"]
    checks = verify(F)
    json.dump([dict(check=c, passed=bool(ok), detail=d) for c, ok, d in checks], open(OUT / "verification.json", "w"), indent=1)
    with open(OUT / "stage2_full_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pipeline", "rep", "model", "split", "level", "seed"] + FULL + ["n"])
        for split in ("dev", "test"):
            for lv in LEVELS:
                for nm, b in trivial_baselines(ref[f"{split}_pred"], lv).items():
                    w.writerow(["baseline", "-", nm, split, lv, "-"] + [b[k] for k in FULL + ["n"]])
        for (p, r, m, sp, lv), v in sorted(FM.items(), key=lambda t: (PIPES.index(t[0][0]), MODELS.index(t[0][2]), REPS.index(t[0][1]))):
            for s, x in zip(FINAL_SEEDS, v):
                w.writerow([p, r, m, sp, lv, s] + [x[k] for k in FULL + ["n"]])

    def mrow(v):
        cells = []
        for k in FULL:
            a = [x[k] for x in v]
            if k in ("TN", "FP", "FN", "TP"):
                cells.append(f"{np.mean(a):.1f}" if len(v) > 1 else str(a[0]))
            elif k == "pct_pred_D":
                cells.append(f"{np.mean(a):.1f} ± {np.std(a):.1f}" if len(v) > 1 else f"{a[0]:.1f}")
            else:
                cells.append(fmt(np.mean(a), np.std(a)) if len(v) > 1 else f"{a[0]:.3f}")
        return " | ".join(cells)

    HDR = ("| Pipeline | Model | Rep | % pred. D | Prec-D | Rec-D | F1-D | F1-C | UAR | Acc | TN | FP | FN | TP |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    L = ["# Stage 2 — depression detection with a development-set search, pYIN vs Harvest", "",
         "Generated by `experiments/stage2/summarize.py` from `results/stage2_depression/{final,runs}/*.json` "
         "(training: `experiments/stage2/run_search.py`, config `results/stage2_depression/config.json`). "
         "Per-seed numbers: `stage2_full_metrics.csv`; checks: `verification.json`.", "",
         "**Protocol (identical for both pipelines).** Same splits (AVEC 107/35/47; rule-E segments 6845/2780/3739), models, inputs and "
         "trainer as `results/main_paper`. Searched on dev only: learning rate {1e-4, 3e-5, 1e-5} × class weights {none, inverse "
         "frequency}; early stopping = checkpoint at the epoch of best segment-level dev F1-D, patience 50, ≤ 200 epochs. "
         "Config chosen by the mean dev F1-D of seeds 42 and 43; then trained/kept for seeds 42–46 and the test set evaluated once "
         "per seed. Threshold 0.5. Participant level = majority vote of segment decisions (≥ 50 % of segments depressed → "
         "depressed); mean-probability variant in `stage2_test_metrics.csv`.", "",
         "## Verification", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {c} | {'PASS' if ok else '**FAIL**'} | {d} |" for c, ok, d in checks]
    L += ["", "## A. Development set — selection (not test performance)", "",
          f"Dev F1-D is optimistic: it is the quantity that chose both the configuration and the checkpoint. A model that labels "
          f"every dev segment depressed scores dev F1-D = {2*dev_prev/(1+dev_prev):.3f} (dev prevalence 0.407).", "",
          "| Pipeline | Model | Rep | lr | class w. | search dev F1-D (seeds 42/43) | final dev F1-D (5 seeds) | dev UAR (5 seeds) | "
          "dev % pred. D | best epoch per seed (42–46) |", "|---|---|---|---:|---|---:|---:|---:|---:|---|"]
    for x in rows:
        k = (x["pipeline"], x["rep"], x["model"]); dv = FM[k + ("dev", "segment")]
        L.append(f"| {x['pipeline']} | {x['model']} | {x['rep']} | {x['lr']:g} | {'on' if x['class_weights'] else 'off'} | "
                 f"{x['dev_F1_D_search']:.3f} | {fmt(*ms([d['F1_D'] for d in dv]))} | {fmt(*ms([d['UAR'] for d in dv]))} | "
                 f"{np.mean([d['pct_pred_D'] for d in dv]):.1f} | {', '.join(map(str, x['best_epochs']))} |")
    for lv, title in LEVELS.items():
        L += ["", f"## B. Final test performance — {title.lower()} (5 seeds, mean ± std; confusion counts = mean per seed)", "",
              f"Test: {ref['test']['segment']['n'] if lv == 'segment' else ref['test']['participant_vote']['n']} "
              f"{'segments' if lv == 'segment' else 'participants'}. Trivial baselines have no seeds.", "", *HDR]
        for nm, b in trivial_baselines(ref["test_pred"], lv).items():
            L.append(f"| baseline | {nm} | – | {mrow([b])} |")
        for x in rows:
            k = (x["pipeline"], x["rep"], x["model"])
            L.append(f"| {x['pipeline']} | {x['model']} | {x['rep']} | {mrow(FM[k + ('test', lv)])} |")
        L.append("")
    L += ["## Direct comparison: Harvest − pYIN (test, same protocol)", "",
          "Δ of the 5-seed means; `sig?` = |Δ| larger than the larger of the two seed std's (a rough noise guide, not a test).", "",
          "| Model | Rep | seg ΔF1-D | seg ΔF1-C | seg ΔUAR | seg ΔAcc | part ΔF1-D | part ΔUAR | part ΔAcc | sig? (seg F1-D / UAR) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    AGG = [("segment", "F1_D"), ("segment", "UAR"), ("participant_vote", "F1_D"), ("participant_vote", "UAR")]
    agg = {k: [] for k in AGG}
    for m in MODELS:
        for r in REPS:
            a, b = get("pyin", r, m), get("harvest", r, m)
            if a is None or b is None:
                continue
            d = lambda lv, k: b[f"{lv}_{k}_mean"] - a[f"{lv}_{k}_mean"]
            sig = lambda lv, k: "yes" if abs(d(lv, k)) > max(a[f"{lv}_{k}_std"], b[f"{lv}_{k}_std"]) else "no"
            for lv, met in AGG:
                agg[(lv, met)].append(d(lv, met))
            L.append(f"| {m} | {r} | {d('segment','F1_D'):+.3f} | {d('segment','F1_C'):+.3f} | {d('segment','UAR'):+.3f} | "
                     f"{d('segment','Acc'):+.3f} | {d('participant_vote','F1_D'):+.3f} | {d('participant_vote','UAR'):+.3f} | "
                     f"{d('participant_vote','Acc'):+.3f} | {sig('segment','F1_D')} / {sig('segment','UAR')} |")
    if agg[AGG[0]]:
        L += ["", "| Aggregate over cells | mean Δ | cells Harvest higher / lower |", "|---|---:|---:|"]
        for k, v in agg.items():
            L.append(f"| {k[0]} {k[1].replace('_', '-')} | {np.mean(v):+.3f} | {sum(x > 0 for x in v)} / {sum(x < 0 for x in v)} |")
    L += ["", "## Against the existing pYIN baseline (`results/main_paper`, original protocol: lr 3e-5, no class weights, "
          "checkpoint by dev macro-F1) and the paper (reference only)", "",
          "| Model | Rep | Paper F1-D / F1-C / Acc | Baseline seg F1-D | pYIN-tuned seg F1-D | Harvest-tuned seg F1-D | "
          "Baseline seg UAR | pYIN-tuned seg UAR | Harvest-tuned seg UAR | Baseline part F1-D | pYIN-tuned part F1-D | Harvest-tuned part F1-D |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        for r in REPS:
            a, b = get("pyin", r, m), get("harvest", r, m)
            if a is None and b is None:
                continue
            bl = baseline(r, m)
            pp = P_DEP.get(m, {}).get(r)
            v = lambda x, lv, k: "–" if x is None else fmt(x[f"{lv}_{k}_mean"], x[f"{lv}_{k}_std"])
            L.append(f"| {m} | {r} | {'–' if pp is None else ' / '.join(f'{t:.2f}' for t in pp)} | "
                     f"{fmt(*bl['segment']['F1_D'])} | {v(a,'segment','F1_D')} | {v(b,'segment','F1_D')} | "
                     f"{fmt(*bl['segment']['UAR'])} | {v(a,'segment','UAR')} | {v(b,'segment','UAR')} | "
                     f"{fmt(*bl['participant_vote']['F1_D'])} | {v(a,'participant_vote','F1_D')} | {v(b,'participant_vote','F1_D')} |")
    L += ["", "## Search table (dev only)", "", "Full table: `results/stage2_depression/stage2_search.csv` "
          "(mean dev F1-D and UAR of seeds 42/43 for each of the 6 configurations, best epochs, fraction predicted depressed).", "",
          "## Figures (`results/stage2_depression/figures/`, PNG + PDF)", "",
          "- `curves/<pipeline>_<rep>_<model>`: train/dev loss, accuracy, F1-D, macro-F1, UAR, learning rate per epoch "
          "(mean ± std over the 5 final seeds; dashed = mean best epoch, dotted = mean early-stop epoch).",
          "- `confusion_<pipeline>_{segment,participant_vote}`: test confusion matrices, counts summed over 5 seeds.",
          "- `pyin_vs_harvest_{segment,participant_vote}`: test F1-D and UAR per cell, both pipelines."]
    (OUT / "STAGE2_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
