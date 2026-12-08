"""Tables/figures for the FVTC-CNN validation (Huang et al., ICASSP 2020) on DAIC-WOZ.

    python experiments/fvtc_cnn/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.common.data import RESULTS
from experiments.common.viz import PAL, TEXT2, grouped_bars, loss_comparison, plt, roc_pr, save, training_curves

OUT = RESULTS / "fvtc_cnn"
FEATS = {"fmt": "Formants", "scf": "SCF", "mfcc": "MFCCs", "dmfcc": "delta MFCCs"}
P_T1 = {"fmt": (.615, 85.7), "scf": (.500, 82.9), "mfcc": (.700, 82.9), "dmfcc": (.588, 80.0)}      # best of grid, dev
P_T2 = {"fmt": (.46, .82, 73.5, .656), "scf": (.42, .78, 69.6, .646), "mfcc": (.40, .84, 74.8, .633),
        "dmfcc": (.37, .77, 75.2, .595)}                                                             # mean of 30 runs, dev


def load(study, f):
    p = OUT / "metrics" / f"{study}_{f}.json"
    return json.load(open(p)) if p.exists() else None


def m_s(rs, part, k):
    v = np.array([r[part][k] for r in rs]); return v.mean(), v.std()


def main():
    L = ["# FVTC-CNN on DAIC-WOZ (Huang et al. 2020) — validation", "",
         "Dev = Huang's evaluation set (also used for early stopping, as in the paper: optimistic). "
         "Test = held-out AVEC test partition, never used for any choice.", ""]
    # Table 1 (grid, best)
    L += ["## Table 1 analogue: best configuration of the lr × dropout grid (3 runs each)", "",
          "| Features | paper dev F1(D) / Acc | best dev F1(D) | its Acc | lr | dropout | same config: test F1(D) / Acc | grid mean dev F1(D) |",
          "|---|---|---|---|---|---|---|---|"]
    for f, nm in FEATS.items():
        g = load("grid", f)
        if not g:
            continue
        b = max(g, key=lambda r: (r["dev"]["F1_D"], r["dev"]["Acc"]))
        L.append(f"| {nm} | {P_T1[f][0]:.3f} / {P_T1[f][1]:.1f}% | {b['dev']['F1_D']:.3f} | {100*b['dev']['Acc']:.1f}% | {b['lr']:g} | "
                 f"{b['dropout']} | {b['test']['F1_D']:.3f} / {100*b['test']['Acc']:.1f}% | {np.mean([r['dev']['F1_D'] for r in g]):.3f} |")
    L += ["", "Chance-level F1(D) on dev (predict all depressed): 0.511 for 12/35 depressed; Huang quote 0.286 "
          "(F1 of a random 50/50 guesser with prevalence 12/35 ≈ 0.41). Selecting the maximum over 54 runs on the 35-speaker dev set is "
          "strongly optimistic.", ""]
    # Table 2
    L += ["## Table 2 analogue: lr 3e-5, dropout 0.4, D = 100, 30 runs (mean ± std)", "",
          "| Features | paper F1(D)/F1(H)/Acc/UAR (dev) | dev F1(D) | dev F1(H) | dev Acc | dev UAR | test F1(D) | test F1(H) | test Acc | test UAR | best epoch |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    t2 = {}
    for f, nm in FEATS.items():
        rs = load("table2", f)
        if not rs:
            continue
        t2[f] = rs
        c = lambda part, k, s=1: "%.2f±%.2f" % tuple(np.array(m_s(rs, part, k)) * s)
        p = P_T2[f]
        L.append(f"| {nm} | {p[0]:.2f}/{p[1]:.2f}/{p[2]:.1f}%/{p[3]:.3f} | {c('dev','F1_D')} | {c('dev','F1_C')} | {c('dev','Acc',100)}% | "
                 f"{c('dev','UAR')} | {c('test','F1_D')} | {c('test','F1_C')} | {c('test','Acc',100)}% | {c('test','UAR')} | "
                 f"{np.mean([r['best_epoch'] for r in rs]):.0f} |")
        training_curves(rs, OUT / "figures" / "curves" / f"table2_{f}",
                        f"FVTC-CNN ({nm}), DAIC-WOZ whole files, batch 107, lr 3e-5, dropout 0.4", "Class-weighted cross-entropy")
        loss_comparison(rs, OUT / "figures" / "curves" / f"loss_table2_{f}", f"FVTC-CNN ({nm}): train vs dev loss",
                        "Class-weighted cross-entropy")
    if t2:
        ks = list(t2)
        grouped_bars([FEATS[k] for k in ks], {"paper (dev)": [P_T2[k][0] for k in ks],
                                              "this work, dev": [m_s(t2[k], "dev", "F1_D")[0] for k in ks],
                                              "this work, test": [m_s(t2[k], "test", "F1_D")[0] for k in ks]},
                     OUT / "figures" / "table2_f1d", "FVTC-CNN on DAIC-WOZ: F1(depressed), mean of 30 runs", "F1 (depressed)",
                     errors={"this work, dev": [m_s(t2[k], "dev", "F1_D")[1] for k in ks],
                             "this work, test": [m_s(t2[k], "test", "F1_D")[1] for k in ks]}, ylim=(0, 1))
        grouped_bars([FEATS[k] for k in ks], {"paper (dev)": [P_T2[k][3] for k in ks],
                                              "this work, dev": [m_s(t2[k], "dev", "UAR")[0] for k in ks],
                                              "this work, test": [m_s(t2[k], "test", "UAR")[0] for k in ks]},
                     OUT / "figures" / "table2_uar", "FVTC-CNN on DAIC-WOZ: UAR, mean of 30 runs", "UAR",
                     errors={"this work, dev": [m_s(t2[k], "dev", "UAR")[1] for k in ks],
                             "this work, test": [m_s(t2[k], "test", "UAR")[1] for k in ks]}, ref=0.5, ref_label="chance", ylim=(0, 1))
        y = np.load(OUT / "matrices" / f"{ks[0]}_D100.npz")["test_y"]
        curves = {FEATS[k]: (y, np.mean([r["test_p"] for r in t2[k]], 0)) for k in ks}
        roc_pr(curves, OUT / "figures" / "roc_pr_test", "FVTC-CNN, TEST participants (probability averaged over 30 runs)")
    # Table 2 with early stopping on dev UAR (extension)
    rows = [(f, nm, load("table2_selUAR", f)) for f, nm in FEATS.items()]
    if any(r for _, _, r in rows):
        L += ["", "## Extension: same as Table 2 but early stopping on dev UAR instead of F1(D) (30 runs)", "",
              "| Features | dev F1(D) | dev UAR | test F1(D) | test F1(H) | test Acc | test UAR | test AUC |", "|---|---|---|---|---|---|---|---|"]
        for f, nm, rs in rows:
            if rs:
                c = lambda part, k, s=1: "%.2f±%.2f" % tuple(np.array(m_s(rs, part, k)) * s)
                L.append(f"| {nm} | {c('dev','F1_D')} | {c('dev','UAR')} | {c('test','F1_D')} | {c('test','F1_C')} | "
                         f"{c('test','Acc',100)}% | {c('test','UAR')} | {c('test','AUC')} |")
        L.append("")
    # D sweep
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    any_d = False
    for i, (f, nm) in enumerate(FEATS.items()):
        d = load("dsweep", f)
        if not d:
            continue
        any_d = True
        Ds = sorted({r["D"] for r in d})
        for ax, part in zip(axes, ["dev", "test"]):
            mu = [np.mean([r[part]["F1_D"] for r in d if r["D"] == D]) for D in Ds]
            sd = [np.std([r[part]["F1_D"] for r in d if r["D"] == D]) for D in Ds]
            ax.errorbar(Ds, mu, yerr=sd, color=PAL[i], marker="o", ms=4, capsize=2, lw=1.6, label=nm)
            ax.set_title(f"F1(D) vs number of delays D — {part} (6 runs)"); ax.set_xlabel("D (frames)"); ax.set_ylabel("F1 (depressed)")
    if any_d:
        axes[0].legend(fontsize=8); save(fig, OUT / "figures" / "dsweep")
        L += ["## Figure 3 analogue: effect of D (mean dev / test F1(D) over 6 runs)", "", "| Features | " +
              " | ".join(f"D={D}" for D in range(20, 101, 10)) + " |", "|---|" + "---|" * 9]
        for f, nm in FEATS.items():
            d = load("dsweep", f)
            if d:
                L.append(f"| {nm} | " + " | ".join(f"{np.mean([r['dev']['F1_D'] for r in d if r['D']==D]):.2f} / "
                                                   f"{np.mean([r['test']['F1_D'] for r in d if r['D']==D]):.2f}"
                                                   for D in range(20, 101, 10)) + " |")
        L.append("")
    else:
        plt.close(fig)
    # T sweep
    ts = {f: load("tsweep", f) for f in FEATS}
    if any(ts.values()):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        L += ["## Extension: file length T (evaluation files truncated to the first T s of participant speech)", "",
              "| Features | " + " | ".join(f"T={T}s" for T in [10, 20, 30, 60, 120, 240]) + " |", "|---|" + "---|" * 6]
        for i, (f, d) in enumerate(ts.items()):
            if not d:
                continue
            Ts = sorted({r["T"] for r in d})
            mu = [np.mean([r["test"]["F1_D"] for r in d if r["T"] == T]) for T in Ts]
            ax.plot(Ts, mu, marker="o", color=PAL[i], label=FEATS[f])
            L.append(f"| {FEATS[f]} | " + " | ".join(f"{np.mean([r['dev']['F1_D'] for r in d if r['T']==T]):.2f} / {m:.2f}" for T, m in zip(Ts, mu)) + " |")
        ax.set_xscale("log"); ax.set_xlabel("T (seconds of speech)"); ax.set_ylabel("TEST F1 (depressed)")
        ax.set_title("FVTC-CNN: effect of evaluation file length"); ax.legend(fontsize=8)
        save(fig, OUT / "figures" / "tsweep"); L.append("")
    (OUT / "metrics" / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
