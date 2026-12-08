"""Privacy analysis tables/figures: WER (Table 4 + Whisper), speaker EER of SSL embeddings, depression on sine-wave speech.

    python experiments/privacy/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.common.data import REP_LABEL, REPS, RESULTS
from experiments.common.viz import PAL, TEXT2, grouped_bars, plt, save

OUT = RESULTS / "privacy"
FIG = OUT / "figures"
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0, 92.47), "sine_F2": (99.63, 6.62, 0, 93.01),
      "sine_F3": (99.69, 6.63, 0, 93.06), "sine_F1F2": (98.44, 6.51, 0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0, 91.08)}
NAMES = {"ge2e": "GE2E d-vector", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLSR",
         "whisper": "Whisper", "parakeet": "Parakeet"}


def main():
    L = ["# Privacy analysis", ""]
    W = json.load(open(OUT / "metrics_wer.json"))
    L += ["## Table 4 — ASR word error rate (%) [Reproduced: Kaldi ASpIRE; New: Whisper-small]", "",
          "1500 complete training-participant turns (1.91 h, 21 553 reference words); see experiments/README.md for the deviation from the paper's 7255 segments.", "",
          "| Representation | paper WER / Sub / Ins / Del | Kaldi ASpIRE WER / Sub / Ins / Del | Δ WER | Whisper-small WER / Sub / Ins / Del |", "|---|---|---|---|---|"]
    for r in REPS:
        k = W["kaldi_aspire"][r]; w = W.get("whisper_small", {}).get(r)
        p = P4[r]
        L.append(f"| {REP_LABEL[r]} | {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f} / {p[3]:.2f} | {k['WER']:.2f} / {k['Sub']:.2f} / {k['Ins']:.2f} / {k['Del']:.2f} | "
                 f"{k['WER']-p[0]:+.2f} | " + (f"{w['WER']:.2f} / {w['Sub']:.2f} / {w['Ins']:.2f} / {w['Del']:.2f}" if w else "–") + " |")
    ser = {"paper (Kaldi ASpIRE)": [P4[r][0] for r in REPS], "this work, Kaldi ASpIRE": [W["kaldi_aspire"][r]["WER"] for r in REPS]}
    if "whisper_small" in W:
        ser["this work, Whisper-small (new)"] = [W["whisper_small"][r]["WER"] for r in REPS]
    grouped_bars([REP_LABEL[r] for r in REPS], ser, FIG / "wer", "Speech recognition on speech vs sine-wave speech (lower = more intelligible)",
                 "WER (%)", ref=100, ref_label="100 % (nothing recognised)", ylim=(0, 110))
    if "whisper_small" in W:
        L += ["", "Whisper-small examples on sine-F1F2F3 (reference → hypothesis):", ""]
        for e in W["whisper_small"]["sine_F1F2F3"]["examples"][:5]:
            L.append(f"* \"{e['ref']}\" → \"{e['hyp']}\"")
    # speaker EER of SSL embeddings
    S = json.load(open(OUT / "metrics_ssl_speaker_eer.json"))
    reps = [r for r in REPS if any(r in v for k, v in S.items() if k != "protocol")]
    L += ["", "## Speaker identification EER (%) of embeddings — matched / unmatched [New]", "",
          f"Protocol: identical split to Table 1 ({S['protocol']['speakers_used']} speakers, {S['protocol']['n_train']} train / {S['protocol']['n_test']} test segments), "
          "standardised logistic regression. Unmatched = trained on speech, tested on sine-wave speech. Top-1 = closed-set identification accuracy (chance 0.5 %).", "",
          "| Embedding | config | " + " | ".join(REP_LABEL[r] for r in reps) + " |", "|---|---|" + "---|" * len(reps)]
    for k, v in S.items():
        if k == "protocol":
            continue
        m, cfg = k.split("|")
        cells = []
        for r in reps:
            x = v.get(r)
            if not x:
                cells.append("–")
            else:
                cells.append(f"{x['matched_EER']:.1f}" + (f" / {x['unmatched_EER']:.1f}" if "unmatched_EER" in x else "") + f" (top-1 {100*x['matched_top1']:.0f} %)")
        L.append(f"| {NAMES[m]} | {cfg} ({v['layer']}) | " + " | ".join(cells) + " |")
    keys = [k for k in S if k != "protocol" and k.endswith("dep-layer")]
    for cond, lab in [("matched_EER", "matched (attacker trains on the same representation)"),
                      ("unmatched_EER", "unmatched (attacker trains on speech)")]:
        rr = [r for r in reps if not (cond == "unmatched_EER" and r == "speech")]
        ser = {REP_LABEL[r]: [S[k].get(r, {}).get(cond, np.nan) for k in keys] for r in rr}
        grouped_bars([NAMES[k.split('|')[0]] for k in keys], ser, FIG / f"speaker_{cond}", f"Speaker identification EER, {lab}",
                     "EER (%)  — higher = more private", ref=50, ref_label="chance (50 %)", ylim=(0, 55), figsize=(11, 4.2))
    # depression on sine vs speech (SSL)
    rows = []
    for m in NAMES:
        for r in ["speech", "sine_F1F2F3"]:
            p = RESULTS / "ssl" / "metrics" / f"clf_{m}_{r}.json"
            if p.exists():
                c = json.load(open(p))["classifiers"]
                best = max(c, key=lambda k: c[k]["summary"]["dev_segment"]["UAR"]["mean"])
                rows.append((m, r, best, c[best]["summary"]))
    if rows:
        L += ["", "## Depression detection: speech vs sine-F1F2F3 (classifier chosen on dev, LR/SVM/MLP) [New]", "",
              "| Embedding | representation | classifier | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) |", "|---|---|---|---|---|---|---|---|"]
        for m, r, b, s in rows:
            L.append(f"| {NAMES[m]} | {REP_LABEL[r]} | {b} | {s['test_segment']['UAR']['mean']:.3f} | {s['test_segment']['F1_D']['mean']:.3f} | "
                     f"{s['test_segment']['AUC']['mean']:.3f} | {s['test_participant']['UAR']['mean']:.3f} | {s['test_participant']['F1_D']['mean']:.3f} |")
        ms = [m for m in NAMES if any(x[0] == m and x[1] == "sine_F1F2F3" for x in rows)]
        get = lambda m, r: next((s["test_segment"]["UAR"]["mean"] for mm, rr, b, s in rows if mm == m and rr == r), np.nan)
        grouped_bars([NAMES[m] for m in ms], {"speech": [get(m, "speech") for m in ms], "sine-F1F2F3": [get(m, "sine_F1F2F3") for m in ms]},
                     FIG / "depression_speech_vs_sine", "Depression detection (TEST segment UAR): speech vs sine-F1F2F3", "UAR",
                     ref=0.5, ref_label="chance", ylim=(0.3, 0.7))
        # privacy-utility scatter
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for i, m in enumerate(ms):
            for r, mk in [("speech", "o"), ("sine_F1F2F3", "^")]:
                e = S.get(f"{m}|dep-layer", {}).get(r, {}).get("matched_EER")
                u = get(m, r)
                if e is not None and np.isfinite(u):
                    ax.scatter(e, u, color=PAL[i % 8], marker=mk, s=60, label=f"{NAMES[m]} ({REP_LABEL[r]})")
        ax.axhline(0.5, color=TEXT2, ls=":", lw=1)
        ax.set_xlabel("speaker-ID EER, matched (%) → more private"); ax.set_ylabel("depression TEST segment UAR → more useful")
        ax.set_title("Privacy–utility: ○ speech, △ sine-F1F2F3"); ax.legend(fontsize=6, ncol=2, loc="upper right")
        save(fig, FIG / "privacy_utility")
    (OUT / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
