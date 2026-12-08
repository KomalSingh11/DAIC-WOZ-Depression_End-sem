#!/usr/bin/env python3
"""Print the project's result tables in the terminal (read only).

    python final_deliverables/show_results.py            # everything
    python final_deliverables/show_results.py base       # base paper Tables 1-3 only: OURS, then PAPER below
    python final_deliverables/show_results.py paper      # base (Tables 1-4) + supporting paper: OURS, then PAPER below
    python final_deliverables/show_results.py ssl        # the six SSL models (+ GE2E reference)
    python final_deliverables/show_results.py paper ssl  # both

Our numbers are read from results/ (test partition unless marked dev; means over seeds). Paper numbers are typed from the papers.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT", Path(__file__).resolve().parents[1]))
R = ROOT / "results"
J = lambda p: json.load(open(p))
TTY = sys.stdout.isatty()
B = (lambda s: f"\033[1m{s}\033[0m") if TTY else (lambda s: s)
C = (lambda s: f"\033[36m{s}\033[0m") if TTY else (lambda s: s)
Y = (lambda s: f"\033[33m{s}\033[0m") if TTY else (lambda s: s)
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}


def table(title, header, rows, color=C):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = "+" + "+".join("-" * (n + 2) for n in w) + "+"
    fmt = lambda r: "| " + " | ".join(str(x).rjust(n) if i else str(x).ljust(n) for i, (x, n) in enumerate(zip(r, w))) + " |"
    print(color(title))
    print(line); print(B(fmt(header))); print(line)
    for r in rows:
        print(fmt(r))
    print(line)


def section(t):
    print("\n" + B("=" * 100)); print(B(t)); print(B("=" * 100))


def paper(base_only=False):
    mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
    wer = J(R / "privacy/metrics_wer.json")
    f2 = lambda x: f"{x:.2f}"

    section("BASE PAPER — Dumpala et al., SMM 2021   (OURS first, PAPER below)")
    # Table 1
    H = ["Input", "Matched LR", "Matched DNN", "Unmatched LR", "Unmatched DNN"]
    table("Table 1 — Speaker identification EER (%)  [OURS: Resemblyzer GE2E, pYIN, paper protocol]", H,
          [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "-" if r == "speech" else f2(t1[r]["u_lr"]), "-" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS])
    P1 = {"speech": (1.29, 0.97, "-", "-"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
          "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
    table("Table 1 — PAPER", H, [[RL[r], *P1[r]] for r in REPS], Y)
    S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
    g = lambda r, c, cl: f2(float(S1[(r, c, cl)]["ht"]))
    if not base_only:
        table("Table 1 — OURS, tuned + Harvest voicing (Stage 1)", H,
              [[RL[r], g(r, "matched", "LR"), g(r, "matched", "DNN"), "-" if r == "speech" else g(r, "unmatched", "LR"),
                "-" if r == "speech" else g(r, "unmatched", "DNN")] for r in REPS])

    # Table 2
    H2 = ["Input", "SpkEmb F1(D)", "F1(C)", "Acc", "UAR", "FVTC F1(D)", "F1(C)", "Acc", "UAR"]
    s = lambda r, m, k: f2(mp[r][m]["segment"][k]["mean"])
    table("Table 2 — Depression: Spk-Emb DNN | FVTC CNN  [OURS, test, segment level, 5 seeds; UAR added, chance 0.50]", H2,
          [[RL[r]] + [s(r, m, k) for m in ("dnn", "cnn") for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in REPS])
    P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
          "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
    table("Table 2 — PAPER (UAR not reported)", H2,
          [[RL[r], *[f2(v) for v in P2[r][:3]], "-", *[f2(v) for v in P2[r][3:]], "-"] for r in REPS], Y)

    # Table 3
    H3 = ["Input", "F1(D)", "F1(C)", "Acc", "UAR"]
    R3 = ["speech", "sine_F1F2", "sine_F1F2F3"]
    table("Table 3 — Combined network  [OURS, test, segment level, 5 seeds]", H3,
          [[RL[r]] + [s(r, "combined", k) for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in R3])
    P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
    table("Table 3 — PAPER", H3, [[RL[r], *[f2(v) for v in P3[r]], "-"] for r in R3], Y)

    if base_only:
        print("\nChance: UAR 0.50; 'everyone healthy' test accuracy 0.74 (segments); 'everyone depressed' test F1(D) 0.41 (segments).")
        return

    # Table 4
    H4 = ["Input", "WER %", "Sub %", "Ins %", "Del %"]
    table("Table 4 — ASR, Kaldi ASpIRE  [OURS, 1500 training turns]", H4,
          [[RL[r]] + [f2(wer["kaldi_aspire"][r][k]) for k in ("WER", "Sub", "Ins", "Del")] for r in REPS])
    P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
          "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
    table("Table 4 — PAPER", H4, [[RL[r], *[f2(v) for v in P4[r]]] for r in REPS], Y)
    table("Table 4 — OURS, Whisper-small (new, not in paper)", H4,
          [[RL[r]] + [f2(wer["whisper_small"][r][k]) for k in ("WER", "Sub", "Ins", "Del")] for r in REPS])

    section("SUPPORTING PAPER — Huang, Epps & Joachim, ICASSP 2020   (OURS first, PAPER below; DAIC-WOZ)")
    FE = [("fmt", "Formants"), ("scf", "SCF"), ("mfcc", "MFCCs"), ("dmfcc", "dMFCCs")]
    best = {f: max(J(R / f"fvtc_cnn/metrics/grid_{f}.json"), key=lambda x: (x["dev"]["F1_D"], x["dev"]["Acc"])) for f, _ in FE}
    HH = ["Features", "dev F1(D)", "dev Accuracy", "test F1(D) (same model)", "test Accuracy"]
    table("Huang Table 1 — best of lr x dropout grid  [OURS]", HH,
          [[n, f"{best[f]['dev']['F1_D']:.3f}", f"{100 * best[f]['dev']['Acc']:.1f}%", f"{best[f]['test']['F1_D']:.3f}",
            f"{100 * best[f]['test']['Acc']:.1f}%"] for f, n in FE])
    PH1 = {"fmt": (0.615, 85.7), "scf": (0.500, 82.9), "mfcc": (0.700, 82.9), "dmfcc": (0.588, 80.0)}
    table("Huang Table 1 — PAPER (dev only)", HH, [[n, f"{PH1[f][0]:.3f}", f"{PH1[f][1]:.1f}%", "-", "-"] for f, n in FE], Y)
    m = lambda f, part, k: float(np.mean([x[part][k] for x in J(R / f"fvtc_cnn/metrics/table2_{f}.json")]))
    HT = ["Model", "dev F1(D)/F1(H)", "dev Acc", "dev UAR", "test F1(D)/F1(H)", "test Acc", "test UAR"]
    table("Huang Table 2 — FVTC-CNN, mean of 30 runs  [OURS]", HT,
          [[f"FVTC-CNN ({n})", f"{m(f, 'dev', 'F1_D'):.2f}/{m(f, 'dev', 'F1_C'):.2f}", f"{100 * m(f, 'dev', 'Acc'):.1f}%", f"{m(f, 'dev', 'UAR'):.3f}",
            f"{m(f, 'test', 'F1_D'):.2f}/{m(f, 'test', 'F1_C'):.2f}", f"{100 * m(f, 'test', 'Acc'):.1f}%", f"{m(f, 'test', 'UAR'):.3f}"] for f, n in FE])
    PH2 = {"fmt": ("0.46/0.82", 73.5, 0.656), "scf": ("0.42/0.78", 69.6, 0.646), "mfcc": ("0.40/0.84", 74.8, 0.633), "dmfcc": ("0.37/0.77", 75.2, 0.595)}
    table("Huang Table 2 — PAPER (dev only)", HT, [[f"FVTC-CNN ({n})", PH2[f][0], f"{PH2[f][1]:.1f}%", f"{PH2[f][2]:.3f}", "-", "-", "-"] for f, n in FE], Y)
    print("\nChance: UAR 0.50; 'everyone healthy' test accuracy 0.74 (segments); 'everyone depressed' F1(D) 0.41 (test segments), 0.51 (dev, Huang).")


def ssl():
    section("ADDITIONAL WORK — six SSL / ASR models (+ GE2E d-vector reference), frozen embeddings, TEST set")
    models = [("wav2vec2", "wav2vec 2.0"), ("hubert", "HuBERT"), ("wavlm", "WavLM"), ("xlsr", "XLS-R"), ("whisper", "Whisper"),
              ("parakeet", "Parakeet"), ("ge2e", "GE2E (paper's)")]
    rows, mat, srows = [], [], []
    for k, n in models:
        c = J(R / f"ssl/metrics/clf_{k}_speech.json"); cl = c["classifiers"]
        b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); s = cl[b]["summary"]
        rows.append([n, "-" if k == "ge2e" else str(c.get("best_layer", "-")), b, f"{s['dev_segment']['UAR']['mean']:.3f}", f"{s['test_segment']['UAR']['mean']:.3f}",
                     f"{s['test_segment']['F1_D']['mean']:.2f}", f"{s['test_segment']['AUC']['mean']:.3f}", f"{s['test_participant']['UAR']['mean']:.3f}"])
        mat.append([n] + [f"{cl[x]['summary']['test_segment']['UAR']['mean']:.3f}" if x in cl else "-" for x in ("LR", "SVM", "RF", "MLP")])
        cs = J(R / f"ssl/metrics/clf_{k}_sine_F1F2F3.json")["classifiers"]
        bs = max(cs, key=lambda x: cs[x]["summary"]["dev_segment"]["UAR"]["mean"])
        srows.append([n, bs, f"{cs[bs]['summary']['test_segment']['UAR']['mean']:.3f}"])
    table("SSL-1 — Depression on natural speech, classifier chosen on dev (chance UAR 0.50)",
          ["Model", "Layer", "Classifier", "dev UAR", "test UAR (seg)", "test F1(D)", "test AUC", "test UAR (person)"], rows)
    table("SSL-2 — Test UAR (segment) for every classifier", ["Model", "LR", "SVM", "RF", "MLP"], mat)
    table("SSL-3 — Depression on sine-F1F2F3, classifier chosen on dev", ["Model", "Classifier", "test UAR (seg)"], srows)
    spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
    table("SSL-4 — Speaker identification EER (%) — higher = more private (matched = attacker trained on same input)",
          ["Model", "speech", "sine-F1F2F3 matched", "sine-F1F2F3 unmatched"],
          [[n, f"{spk[f'{k}|dep-layer']['speech']['matched_EER']:.1f}", f"{spk[f'{k}|dep-layer']['sine_F1F2F3']['matched_EER']:.1f}",
            f"{spk[f'{k}|dep-layer']['sine_F1F2F3']['unmatched_EER']:.1f}"] for k, n in models])
    fus = J(R / "fusion/metrics/fusion_results.json"); ft = J(R / "ssl/finetune/wavlm_s0.json")
    fr = [["all 6, feature-level " + k.replace("|", " "), f"{v['summary']['test_segment']['UAR']['mean']:.3f}"] for k, v in fus["all"].items()]
    fr += [["decision-level " + k, f"{v['test_segment']['UAR']:.3f}"] for k, v in fus["decision"].items() if k != "per_model_choice"]
    fr += [["WavLM fine-tuned end-to-end", f"{ft['test']['segment']['UAR']:.3f}"]]
    table("SSL-5 — Fusion and fine-tuning (test UAR, segment)", ["Configuration", "test UAR"], fr)
    w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
    print(f"\nBest single model: WavLM layer 10 + MLP — test UAR {w['test_segment']['UAR']['mean']:.3f} (segment), "
          f"{w['test_participant']['UAR']['mean']:.3f} (participant), AUC {w['test_segment']['AUC']['mean']:.3f}.")


if __name__ == "__main__":
    what = sys.argv[1:] or ["paper", "ssl"]
    if "base" in what:
        paper(base_only=True)
    if "paper" in what:
        paper()
    if "ssl" in what:
        ssl()
