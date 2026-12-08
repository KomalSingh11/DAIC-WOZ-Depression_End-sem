"""Tables and figures for the main-paper reproduction (Dumpala et al., SMM 2021).

Reads results/main_paper/metrics/runs/*.json (logged re-runs), outputs_ruleE/metrics/speaker_results.json (Table 1,
rule E, computed before the takeover) and the cached Resemblyzer embeddings (Figure 1).
Writes results/main_paper/metrics/{tables.md, summary.json} and results/main_paper/figures/*.

    python experiments/main_paper/summarize.py [--tag main]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

from experiments.common.data import REP_LABEL, REPS, RESULTS, load_cached_features, segment_table
from experiments.common.metrics import aggregate_participants, binary_report
from experiments.common.viz import PAL, confusion, grouped_bars, loss_comparison, plt, roc_pr, save, training_curves

OUT = RESULTS / "main_paper"
MODELS = {"dnn": "Spk-Emb DNN", "cnn": "FVTC-Formants dilated CNN", "combined": "Combined (Fig. 2)"}
# Published values: (F1(D), F1(C), Acc)
PAPER = {
    "dnn": {"speech": (.32, .74, .63), "sine_F1": (0, .82, .58), "sine_F2": (0, .82, .58), "sine_F3": (0, .82, .58),
            "sine_F1F2": (.12, .73, .57), "sine_F1F2F3": (.26, .73, .60)},
    "cnn": {"speech": (.41, .78, .68), "sine_F1": (0, .82, .58), "sine_F2": (0, .82, .58), "sine_F3": (0, .82, .58),
            "sine_F1F2": (.32, .74, .62), "sine_F1F2F3": (.38, .75, .65)},
    "combined": {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)},
}
PAPER_T1 = {"speech": (1.29, .97, None, None), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
            "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09),
            "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), v.std()


def fmt(m, s):
    return f"{m:.2f}±{s:.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="main"); a = ap.parse_args()
    fig_dir = OUT / "figures"
    runs = {}
    for f in sorted(glob.glob(str(OUT / "metrics" / "runs" / f"{a.tag}_*.json"))):
        r = json.load(open(f))
        runs.setdefault((r["rep"], r["model"]), []).append(r)
    old = json.load(open(ROOT / "outputs_ruleE" / "metrics" / "depression_seeds_ruleE.json"))["reps"]
    summary, lines = {}, []
    lines += ["# Main paper reproduction — depression detection (Tables 2 and 3)", "",
              f"Logged GPU re-run (tag `{a.tag}`), rule-E segments, TEST partition, mean ± std over seeds. "
              "Paper values in brackets. Participant level = majority vote over segments (as in the earlier runs).", ""]
    for level, key in [("segment", "segment"), ("participant (vote)", "participant_vote")]:
        lines += [f"## {level} level", "", "| Representation | Model | seeds | F1(D) | F1(C) | Acc | UAR | AUC | paper F1(D)/F1(C)/Acc | Δ F1(D) | earlier 3-seed run F1(D)/F1(C)/Acc |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rep in REPS:
            for m in MODELS:
                rs = runs.get((rep, m))
                if not rs:
                    continue
                t = [r["test"][key] for r in rs]
                vals = {k: ms([x[k] for x in t]) for k in ("F1_D", "F1_C", "Acc", "UAR", "AUC")}
                summary.setdefault(rep, {}).setdefault(m, {})[key] = {k: {"mean": v[0], "std": v[1]} for k, v in vals.items()}
                pp = PAPER.get(m, {}).get(rep)
                pstr = "/".join(f"{x:.2f}" for x in pp) if pp else "–"
                dstr = f"{vals['F1_D'][0]-pp[0]:+.2f}" if pp else "–"
                lvl = "segment_level" if key == "segment" else "participant_level"
                o = old.get(rep, {}).get("summary", {}).get(m, {}).get(lvl)
                ostr = "/".join(f"{o[k][0]:.2f}" for k in ("F1_D", "F1_C", "Acc")) if o else "–"
                lines.append(f"| {REP_LABEL[rep]} | {MODELS[m]} | {len(rs)} | {fmt(*vals['F1_D'])} | {fmt(*vals['F1_C'])} | "
                             f"{fmt(*vals['Acc'])} | {fmt(*vals['UAR'])} | {fmt(*vals['AUC'])} | {pstr} | {dstr} | {ostr} |")
        lines.append("")
    # trivial baselines on test
    df = segment_table(); te = df.split.values == "test"
    yt = df.label.values[te]
    lines += ["Reference: predicting 'control' for everything on TEST gives segment Acc "
              f"{(yt == 0).mean():.3f}, participant Acc {np.mean([v == 0 for v in df[te].groupby('pid').label.first()]):.3f}, F1(D)=0, UAR=0.50.", ""]
    # epochs
    lines += ["## Training dynamics", "", "| Representation | Model | best epoch (mean) | epochs run (mean) | final train acc | dev macro-F1 at best |",
              "|---|---|---|---|---|---|"]
    for (rep, m), rs in sorted(runs.items()):
        lines.append(f"| {REP_LABEL[rep]} | {MODELS[m]} | {np.mean([r['best_epoch'] for r in rs]):.0f} | "
                     f"{np.mean([len(r['history']) for r in rs]):.0f} | {np.mean([r['history'][-1]['train_Acc'] for r in rs]):.3f} | "
                     f"{np.mean([r['best_val'] for r in rs]):.3f} |")
        tit = f"{MODELS[m]} — {REP_LABEL[rep]} (depression, dev = validation)"
        training_curves(rs, fig_dir / "curves" / f"{rep}_{m}", tit)
        loss_comparison(rs, fig_dir / "curves" / f"loss_{rep}_{m}", f"Train vs validation loss — {MODELS[m]}, {REP_LABEL[rep]}")
        r0 = rs[0]
        p = np.array(r0["test_pred"]["p"]); y = np.array(r0["test_pred"]["y"])
        confusion(confusion_matrix(y, (p >= .5).astype(int)), fig_dir / "confusion" / f"{rep}_{m}_segment",
                  f"{MODELS[m]}, {REP_LABEL[rep]}\nTEST segments (seed {r0['seed']})")
        _, ytp, ysp, _, yv = aggregate_participants(r0["test_pred"]["pid"], y, p)
        confusion(confusion_matrix(ytp, yv), fig_dir / "confusion" / f"{rep}_{m}_participant",
                  f"{MODELS[m]}, {REP_LABEL[rep]}\nTEST participants, vote (seed {r0['seed']})")
    lines.append("")
    # ROC / PR (mean prob over seeds) per model
    for m in MODELS:
        curves = {}
        for rep in REPS:
            rs = runs.get((rep, m))
            if rs:
                curves[REP_LABEL[rep]] = (np.array(rs[0]["test_pred"]["y"]), np.mean([r["test_pred"]["p"] for r in rs], 0))
        if curves:
            roc_pr(curves, fig_dir / f"roc_pr_{m}", f"{MODELS[m]}: TEST segments (probability averaged over seeds)")
    # bar charts ours vs paper
    for m in MODELS:
        reps = [r for r in REPS if (r, m) in runs]
        if not reps:
            continue
        for k, lab, idx in [("F1_D", "F1 (depressed)", 0), ("Acc", "Accuracy", 2)]:
            ser = {"this work, segment": [summary[r][m]["segment"][k]["mean"] for r in reps],
                   "this work, participant": [summary[r][m]["participant_vote"][k]["mean"] for r in reps],
                   "paper": [PAPER[m][r][idx] if r in PAPER[m] else np.nan for r in reps]}
            err = {"this work, segment": [summary[r][m]["segment"][k]["std"] for r in reps],
                   "this work, participant": [summary[r][m]["participant_vote"][k]["std"] for r in reps]}
            grouped_bars([REP_LABEL[r] for r in reps], ser, fig_dir / f"bars_{m}_{k}", f"{MODELS[m]}: {lab} on TEST vs paper",
                         lab, errors=err, ref=(yt == 0).mean() if k == "Acc" else None,
                         ref_label="all-control accuracy (segments)", ylim=(0, 1))

    # Table 1 (speaker) -------------------------------------------------------
    spk = json.load(open(ROOT / "outputs_ruleE" / "metrics" / "speaker_results.json"))["representations"]
    lines += ["# Table 1 — speaker classification EER (%) (rule E, computed before takeover; see ASSUMPTIONS §5)", "",
              "| Representation | matched LR | matched DNN | paper LR/DNN | unmatched LR | unmatched DNN | paper LR/DNN |", "|---|---|---|---|---|---|---|"]
    t1 = {}
    for rep in REPS:
        s = spk[rep]; mt = s["matched"]; um = s.get("unmatched") or {}
        p = PAPER_T1[rep]
        t1[rep] = dict(m_lr=100 * mt["logistic_eer"], m_dnn=100 * mt["dnn_eer"],
                       u_lr=100 * um["logistic_eer"] if um else None, u_dnn=100 * um["dnn_eer"] if um else None)
        u = lambda v: f"{v:.2f}" if v is not None else "–"
        lines.append(f"| {REP_LABEL[rep]} | {t1[rep]['m_lr']:.2f} | {t1[rep]['m_dnn']:.2f} | {p[0]}/{p[1]} | {u(t1[rep]['u_lr'])} | "
                     f"{u(t1[rep]['u_dnn'])} | {u(p[2])}/{u(p[3])} |")
    summary["table1"] = t1
    grouped_bars([REP_LABEL[r] for r in REPS], {"this work LR": [t1[r]["m_lr"] for r in REPS], "this work DNN": [t1[r]["m_dnn"] for r in REPS],
                                                 "paper LR": [PAPER_T1[r][0] for r in REPS], "paper DNN": [PAPER_T1[r][1] for r in REPS]},
                 fig_dir / "table1_matched_eer", "Speaker identification EER, matched condition (lower = more identifiable)", "EER (%)")
    sr = REPS[1:]
    grouped_bars([REP_LABEL[r] for r in sr], {"this work LR": [t1[r]["u_lr"] for r in sr], "this work DNN": [t1[r]["u_dnn"] for r in sr],
                                               "paper LR": [PAPER_T1[r][2] for r in sr], "paper DNN": [PAPER_T1[r][3] for r in sr]},
                 fig_dir / "table1_unmatched_eer", "Speaker identification EER, unmatched (train speech, test sine-wave)", "EER (%)",
                 ref=50, ref_label="chance (50 %)")

    # Figure 1: t-SNE of d-vectors, speech vs sine-F1F2F3, 10 speakers ----------
    rng = np.random.default_rng(0)
    pids = np.array(sorted(df.pid.unique()))
    chosen = rng.choice(pids[[(df.pid == p).sum() >= 40 for p in pids]], 8, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, rep in zip(axes, ["speech", "sine_F1F2F3"]):
        E = load_cached_features(rep, ("embedding",))["embedding"]
        idx = np.concatenate([rng.choice(np.flatnonzero(df.pid.values == p), 40, replace=False) for p in chosen])
        Z = TSNE(2, perplexity=30, random_state=0, init="pca", metric="cosine").fit_transform(E[idx])
        for k, p in enumerate(chosen):
            mm = df.pid.values[idx] == p
            ax.scatter(Z[mm, 0], Z[mm, 1], s=12, color=PAL[k], label=f"speaker {p}")
        ax.set_title(f"({'a' if rep == 'speech' else 'b'}) {REP_LABEL[rep]}"); ax.set_xticks([]); ax.set_yticks([])
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle("Figure 1 reproduction: t-SNE of GE2E-family speaker embeddings (8 speakers × 40 segments)")
    save(fig, fig_dir / "figure1_tsne")
    (OUT / "metrics" / "tables.md").write_text("\n".join(lines))
    json.dump(summary, open(OUT / "metrics" / "summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
