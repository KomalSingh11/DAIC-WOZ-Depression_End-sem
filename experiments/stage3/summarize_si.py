"""Stage 3 summary — speaker-invariant training. Reads saved, verified JSON only (no depression-model training).

Also computes (dev set only, no depression labels used) an input-level speaker probe: how well the 35 dev speakers can be
identified from the raw vs per-speaker-normalised model inputs (same probe as the representation probe in run_si.py).
Outputs (results/stage3_speaker_invariant/): STAGE3_RESULTS.md, stage3_test_metrics.csv, key_facts.json, input_probe.json,
figures/{test_uar_by_arm_segment, test_uar_by_arm_participant_vote, probe_vs_test_uar, adversary_speaker_acc}.{png,pdf}

    python experiments/stage3/summarize_si.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

from experiments.common import viz
from experiments.stage3 import run_si as R

OUT = R.OUT
FIG = OUT / "figures"
MODELS = ["dnn", "cnn", "combined"]
ARMS = R.ARMS
ARM_NAME = {"base": "No invariance (control)", "psn": "Per-speaker normalisation", "adv": "Adversarial speaker loss"}
LEVELS = {"segment": "Segment", "participant_vote": "Participant (majority vote)"}
B2 = ROOT / "results" / "stage2_uar_selection" / "final"


def f(m, s=None, nd=3):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def load():
    F = {}
    for r in R.REPS:
        for m in MODELS:
            for a in ARMS:
                fj = json.load(open(OUT / "final" / f"{r}_{m}_{a}.json"))
                s = fj["selected"]
                fj["full_runs"] = [json.load(open(OUT / "runs" / f"{R.run_name(r, m, a, s['lr'], s['adv_lambda'], q)}.json"))
                                   for q in R.FINAL_SEEDS]
                F[(r, m, a)] = fj
    return F


def cell(fj, lv, k):
    v = [x["test"][lv][k] for x in fj["full_runs"]]
    return float(np.mean(v)), float(np.std(v))


def probe_matrix(H, pid):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fold = np.zeros(len(pid), int)
    for q in np.unique(pid):
        ix = np.where(pid == q)[0]; fold[ix[1::2]] = 1
    acc = []
    for a in (0, 1):
        tr, te = fold == a, fold != a
        sc = StandardScaler().fit(H[tr])
        acc.append(float((LogisticRegression(max_iter=3000).fit(sc.transform(H[tr]), pid[tr]).predict(sc.transform(H[te])) == pid[te]).mean()))
    return float(np.mean(acc))


def input_probe():
    p = OUT / "input_probe.json"
    if p.exists():
        return json.load(open(p))
    res = {}
    for r in R.REPS:
        for psn in (False, True):
            d = R.get_data(r, psn)["dev"]
            pid = d["pid"]
            res[f"{r}|{'psn' if psn else 'raw'}"] = dict(
                dvector=probe_matrix(d["E"].cpu().numpy(), pid),
                fvtc=probe_matrix(d["F"].cpu().numpy().reshape(len(pid), -1), pid))
    json.dump(res, open(p, "w"), indent=1)
    return res


def main():
    from scipy.stats import wilcoxon
    FIG.mkdir(parents=True, exist_ok=True)
    F = load()
    ver = json.load(open(OUT / "verification.json"))
    chk = json.load(open(OUT / "checks" / "equivalence.json"))
    IP = input_probe()
    cells = [(r, m) for m in MODELS for r in R.REPS]
    runs = {a: [x for (r, m, aa), fj in F.items() if aa == a for x in fj["full_runs"]] for a in ARMS}
    deg = lambda rs: sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in rs)
    deg_c = lambda rs: sum(x["test"]["frac_pred_depressed_segment"] <= 0.001 for x in rs)
    b2 = {c: float(np.mean([x["test"]["segment"]["UAR"] for x in json.load(open(B2 / f"pyin_{c[0]}_{c[1]}.json"))["runs"]]))
          for c in cells}

    facts = dict(verification_passed=ver["passed"], runs_checked=ver["runs_checked"], n_errors=ver["n_errors"],
                 pre_run_checks={k: v.get("passed") for k, v in chk.items() if isinstance(v, dict) and "passed" in v},
                 arms={})
    for a in ARMS:
        A = {}
        for lv in LEVELS:
            for k in ("UAR", "F1_D"):
                vals = [cell(F[(*c, a)], lv, k)[0] for c in cells]
                A[f"{lv}_{k}"] = dict(mean=float(np.mean(vals)), range=[min(vals), max(vals)],
                                      cells_above_half=sum(v > 0.5 for v in vals) if k == "UAR" else None)
                if a != "base":
                    dlt = [cell(F[(*c, a)], lv, k)[0] - cell(F[(*c, "base")], lv, k)[0] for c in cells]
                    A[f"{lv}_{k}"].update(mean_delta_vs_base=float(np.mean(dlt)), cells_better=sum(d > 0 for d in dlt),
                                          wilcoxon_p=float(wilcoxon(dlt).pvalue) if any(dlt) else 1.0)
        A["dev_UAR_selected_range"] = [min(F[(*c, a)]["selected"]["dev_UAR"] for c in cells),
                                       max(F[(*c, a)]["selected"]["dev_UAR"] for c in cells)]
        A["all_depressed_runs"], A["all_control_runs"], A["runs"] = deg(runs[a]), deg_c(runs[a]), len(runs[a])
        A["mean_best_epoch"] = float(np.mean([x["best_epoch"] for x in runs[a]]))
        A["dev_speaker_probe"] = {m: float(np.mean([x["dev_speaker_probe"]["acc"] for (r, mm, aa), fj in F.items()
                                                    if aa == a and mm == m for x in fj["full_runs"]])) for m in MODELS}
        A["selected_lr"] = {f"{lr:g}": sum(F[(*c, a)]["selected"]["lr"] == lr for c in cells) for lr in R.LRS}
        if a == "adv":
            A["selected_lambda"] = {f"{l:g}": sum(F[(*c, a)]["selected"]["adv_lambda"] == l for c in cells) for l in R.LAMS["adv"]}
            A["adversary_train_spk_acc_at_best_epoch"] = float(np.mean(
                [x["history"][x["best_epoch"] - 1]["train_spk_acc_running"] for x in runs[a]]))
        nd = [x["test"]["segment"]["UAR"] for x in runs[a] if 0.05 < x["test"]["frac_pred_depressed_segment"] < 0.95]
        A["non_degenerate"] = dict(n=len(nd), mean_seg_UAR=float(np.mean(nd)))
        A["best_cell_segment_UAR"] = max(([f"{c[0]}/{c[1]}", cell(F[(*c, a)], "segment", "UAR")[0]] for c in cells), key=lambda t: t[1])
        facts["arms"][a] = A
    facts["stage2b_pyin_reference_seg_UAR_mean"] = float(np.mean(list(b2.values())))
    allp = [(x["dev_speaker_probe"]["acc"], x["test"]["segment"]["UAR"]) for a in ARMS for x in runs[a]]
    facts["pearson_probe_vs_test_seg_UAR"] = float(np.corrcoef(*zip(*allp))[0, 1])
    facts["input_probe_mean"] = {k: float(np.mean([IP[f"{r}|{k}"][t] for r in R.REPS])) for k in ("raw", "psn") for t in ("dvector",)}
    facts["input_probe_mean"].update({f"{k}_fvtc": float(np.mean([IP[f"{r}|{k}"]["fvtc"] for r in R.REPS])) for k in ("raw", "psn")})
    json.dump(facts, open(OUT / "key_facts.json", "w"), indent=1)

    with open(OUT / "stage3_test_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rep", "model", "arm", "lr", "adv_lambda", "dev_UAR_selected", "level", "UAR_mean", "UAR_std", "F1_D_mean",
                    "F1_D_std", "pct_pred_D_mean", "dev_speaker_probe_acc_mean", "stage2b_seg_UAR"])
        for c in cells:
            for a in ARMS:
                fj = F[(*c, a)]
                for lv in LEVELS:
                    fr = "frac_pred_depressed_segment" if lv == "segment" else "frac_pred_depressed_participant_vote"
                    w.writerow([*c, a, fj["selected"]["lr"], fj["selected"]["adv_lambda"], fj["selected"]["dev_UAR"], lv,
                                *cell(fj, lv, "UAR"), *cell(fj, lv, "F1_D"),
                                100 * np.mean([x["test"][fr] for x in fj["full_runs"]]),
                                np.mean([x["dev_speaker_probe"]["acc"] for x in fj["full_runs"]]), b2[c]])

    groups = [f"{m}\n{r.replace('sine_', 's-')}" for r, m in cells]
    for lv in LEVELS:
        viz.grouped_bars(groups, {ARM_NAME[a]: [cell(F[(*c, a)], lv, "UAR")[0] for c in cells] for a in ARMS},
                         FIG / f"test_uar_by_arm_{lv}", f"Test UAR, {LEVELS[lv].lower()} (5 seeds, mean ± std)", "UAR",
                         errors={ARM_NAME[a]: [cell(F[(*c, a)], lv, "UAR")[1] for c in cells] for a in ARMS},
                         ref=0.5, ref_label="chance", ylim=(0.3, 0.7), figsize=(14, 4.4))
    plt = viz.plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, a in enumerate(ARMS):
        ax.scatter([x["dev_speaker_probe"]["acc"] for x in runs[a]], [x["test"]["segment"]["UAR"] for x in runs[a]],
                   s=14, alpha=0.7, color=viz.PAL[i], label=ARM_NAME[a])
    ax.axhline(0.5, color=viz.TEXT2, ls="--", lw=1)
    ax.axvline(1 / 35, color=viz.TEXT2, ls=":", lw=1)
    ax.set_xlabel("Dev speaker-probe accuracy of the learned representation (chance 1/35)")
    ax.set_ylabel("Test UAR (segment)"); ax.set_title("Speaker information left vs depression test UAR (each final run)")
    ax.legend(fontsize=8)
    viz.save(fig, FIG / "probe_vs_test_uar")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, m in zip(axes, MODELS):
        rs = [x for (r, mm, aa), fj in F.items() if aa == "adv" and mm == m for x in fj["full_runs"]]
        ep, mu, sd = viz._stack(rs, "train_spk_acc_running")
        viz._band(ax, ep, mu, sd, viz.PAL[2], "adversary train speaker acc.")
        ax.axhline(1 / 106, color=viz.TEXT2, ls=":", lw=1, label="chance 1/106")
        ax.set_title(f"{m} (adversarial arm, {len(rs)} final runs)"); ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy"); axes[0].legend(fontsize=8)
    viz.save(fig, FIG / "adversary_speaker_acc")

    A = facts["arms"]
    L = ["# Stage 3 — speaker-invariant training", "",
         "Generated by `experiments/stage3/summarize_si.py` from `results/stage3_speaker_invariant/{final,runs}`. Training: "
         "`experiments/stage3/run_si.py` (trainer `trainer_si.py`); verification `verify_si.py` → `verification.json` "
         f"(**{'PASS' if ver['passed'] else 'FAIL'}**, {ver['runs_checked']} runs, {ver['n_errors']} errors); pre-run checks "
         f"`check_equivalence.py` → `checks/equivalence.json` ({', '.join(f'{k}: {v}' for k, v in facts['pre_run_checks'].items())}).", "",
         "**Protocol (identical for all arms).** pYIN features of the baselines; 6 representations × 3 models; class-weighted CE, Adam, "
         "batch 16, l2 0.01 on fc1/fc2, ≤ 200 epochs; checkpoint = epoch of best dev segment UAR among epochs ≥ 20 (ties: lower dev "
         "loss), patience 50 from epoch 20; deterministic cuDNN. Search on dev only (seeds 42/43): lr {1e-4, 1e-5}, adversarial arm "
         "also λ {0.3, 1.0}; selection = max mean dev UAR (ties macro-F1). Final: seeds 42–46, test evaluated once per run. "
         "Threshold 0.5; participant = majority vote.", "",
         "**Arms.** *base*: no invariance (control under this protocol). *psn*: each participant's d-vectors and FVTC z-scored with "
         "that participant's own statistics (all splits, no labels). *adv*: 106-way train-speaker classifier on the last hidden layer "
         "through a gradient-reversal layer (λ warmed up linearly over 20 epochs).", "",
         "## A. Summary by arm (18 cells each, 90 final runs)", "",
         "| Arm | test UAR seg. (mean of cells) | range | cells > 0.5 | Δ vs base (cells better, Wilcoxon p) | test UAR part. | Δ part. vs base | "
         "all-depressed runs | all-control runs | selected dev UAR | dev speaker probe dnn/cnn/comb. |",
         "|---|---:|---|---:|---|---:|---:|---:|---:|---|---|"]
    for a in ARMS:
        s, p = A[a]["segment_UAR"], A[a]["participant_vote_UAR"]
        dl = "–" if a == "base" else f"{s['mean_delta_vs_base']:+.3f} ({s['cells_better']}/18, p={s['wilcoxon_p']:.2f})"
        dp = "–" if a == "base" else f"{p['mean_delta_vs_base']:+.3f} ({p['cells_better']}/18)"
        pr = A[a]["dev_speaker_probe"]
        L.append(f"| {ARM_NAME[a]} | {f(s['mean'])} | {f(s['range'][0])}–{f(s['range'][1])} | {s['cells_above_half']} | {dl} | "
                 f"{f(p['mean'])} | {dp} | {A[a]['all_depressed_runs']} | {A[a]['all_control_runs']} | "
                 f"{f(A[a]['dev_UAR_selected_range'][0])}–{f(A[a]['dev_UAR_selected_range'][1])} | "
                 f"{pr['dnn']:.2f} / {pr['cnn']:.2f} / {pr['combined']:.2f} |")
    L += ["", f"Reference (different protocol, F1-D checkpoints): Stage 2b pYIN mean segment test UAR {f(facts['stage2b_pyin_reference_seg_UAR_mean'])}. "
          f"Dev speaker probe chance = 1/35 = 0.029. Correlation of probe accuracy with test UAR over all final runs: "
          f"r = {facts['pearson_probe_vs_test_seg_UAR']:.2f}.", ""]
    for lv, title in LEVELS.items():
        L += [f"## B. Test — {title} (5 seeds, mean ± std)", "",
              "| Model | Rep | " + " | ".join(f"{a} UAR" for a in ARMS) + " | " + " | ".join(f"{a} F1-D" for a in ARMS) +
              (" | Stage 2b UAR |" if lv == "segment" else " |"),
              "|---|---|" + "---:|" * (2 * len(ARMS) + (1 if lv == "segment" else 0))]
        for r, m in cells:
            row = f"| {m} | {r} | " + " | ".join(f(*cell(F[(r, m, a)], lv, "UAR")) for a in ARMS) + " | " + \
                  " | ".join(f(*cell(F[(r, m, a)], lv, "F1_D")) for a in ARMS)
            L.append(row + (f" | {f(b2[(r, m)])} |" if lv == "segment" else " |"))
        L.append("")
    L += ["## C. Selection (dev only)", "", "| Model | Rep | Arm | lr | λ | search dev UAR (42/43) | final best epochs |",
          "|---|---|---|---:|---:|---:|---|"]
    for r, m in cells:
        for a in ARMS:
            s = F[(r, m, a)]["selected"]
            L.append(f"| {m} | {r} | {a} | {s['lr']:g} | {s['adv_lambda']:g} | {f(s['dev_UAR'])} | "
                     f"{', '.join(map(str, F[(r, m, a)]['best_epochs']))} |")
    L += ["", "## D. Speaker information (dev, 35 speakers, logistic-regression probe, 2 within-speaker folds; chance 0.029)", "",
          "Inputs (no model):", "", "| Rep | d-vector raw | d-vector psn | FVTC raw | FVTC psn |", "|---|---:|---:|---:|---:|"]
    for r in R.REPS:
        L.append(f"| {r} | {IP[r+'|raw']['dvector']:.3f} | {IP[r+'|psn']['dvector']:.3f} | {IP[r+'|raw']['fvtc']:.3f} | {IP[r+'|psn']['fvtc']:.3f} |")
    L += ["", "Learned last hidden layer (mean over the 5 final seeds):", "", "| Model | Rep | base | psn | adv |", "|---|---|---:|---:|---:|"]
    for r, m in cells:
        L.append(f"| {m} | {r} | " + " | ".join(f"{np.mean([x['dev_speaker_probe']['acc'] for x in F[(r, m, a)]['full_runs']]):.3f}"
                                                for a in ARMS) + " |")
    L += ["", f"Adversary accuracy on the training batches at the checkpoint epoch (adv arm, mean of 90 runs): "
          f"{A['adv']['adversary_train_spk_acc_at_best_epoch']:.3f} (chance 1/106 = 0.009).", "",
          "Figures: `figures/test_uar_by_arm_{segment,participant_vote}`, `figures/probe_vs_test_uar`, `figures/adversary_speaker_acc`."]
    (OUT / "STAGE3_RESULTS.md").write_text("\n".join(L) + "\n")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
