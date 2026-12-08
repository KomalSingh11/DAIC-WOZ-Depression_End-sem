"""Tables-only PDF: published results vs our reproduction, and every model's result.

Published values are typed from the two papers ([Paper]); every other number is computed here from the result files (read only).

    python final_deliverables/build/build_tables.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/RESULTS_COMPARISON_TABLES.pdf
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_report import section  # noqa: E402
from md2pdf_final import convert  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
J = lambda p: json.load(open(p))
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
MODELS = ["dnn", "cnn", "combined"]
ML = {"dnn": "Spk-Emb DNN", "cnn": "FVTC CNN", "combined": "Combined"}
SSL = ["ge2e", "wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
NM = {"ge2e": "GE2E d-vector", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLS-R", "whisper": "Whisper", "parakeet": "Parakeet"}


def f2(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tab(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


L = []
A = L.append

# ------------------------------------------------------------------ front
A("<!-- title: Results Tables — Published vs Reproduced, and All Models -->")
A("DAIC-WOZ depression detection project · tables only · generated from the result files by "
  "`final_deliverables/build/build_tables.py` · November 2026\n")
A("> **Legend.** **[Paper]** = number published by Dumpala et al. (SMM 2021, base paper) or Huang et al. (ICASSP 2020, supporting "
  "paper). **Ours** = our re-implementation of the same experiment. **[New]** = experiments that are in neither paper. All our numbers "
  "are on the official AVEC 2017 **test** partition (47 speakers) unless marked *dev*; depression numbers are means over 5 seeds where "
  "models are trained with seeds. Chance: UAR = 0.50; \"all control\" test accuracy = 0.74 (segments) / 0.70 (participants); "
  "\"all depressed\" test F1(D) = 0.41 (segments) / 0.46 (participants). ✓ = reproduced, ≈ = close / partly, ✗ = not reproduced.\n")
A("<!-- toc -->\n\n<!-- pagebreak -->\n")

# ------------------------------------------------------------------ data
mp = J(R / "main_paper/metrics/summary.json")
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
wer = J(R / "privacy/metrics_wer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")

# ------------------------------------------------------------------ PART 1
A("## Part 1 — Base paper (Dumpala et al., SMM 2021): published vs reproduced\n")

A("### Table 0. Data and segmentation\n")
A(tab(["Item", "[Paper]", "Ours", "Verdict"], [
    ["Corpus / partitions", "DAIC-WOZ, AVEC 107 / 35 / 47", "DAIC-WOZ, AVEC 107 / 35 / 47", "✓"],
    ["Label", "PHQ-8 ≥ 10", "official PHQ8_Binary (train 30 / dev 12 / test 14 depressed)", "✓"],
    ["Segments total (train / dev / test)", "13 386 (7255 / 2548 / 3583)", f"{seg['n_segments']:,}".replace(",", " ") + " (6845 / 2780 / 3739)", "≈ (rule not fully specified)"],
]))

A("### Table 1. Speaker identification EER (%) — lower = more identifiable\n")
A("Ours (raw) = d-vectors as in the paper, untuned; Ours (tuned) = standardised inputs and hyper-parameters chosen on an inner "
  "validation split (Stage 1), with pYIN or Harvest voicing (the paper uses Harvest).\n")
rows = []
for cond in ("matched", "unmatched"):
    for r in REPS:
        if cond == "unmatched" and r == "speech":
            continue
        g = lambda c, k: float(S1[(r, cond, c)][k]) if S1.get((r, cond, c)) and S1[(r, cond, c)][k] not in ("", None) else None
        rows.append([cond, RL[r], f"{g('LR', 'paper'):.2f} / {g('DNN', 'paper'):.2f}", f"{g('LR', 'pb'):.2f} / {g('DNN', 'pb'):.2f}",
                     f"{g('LR', 'pt'):.2f} / {g('DNN', 'pt'):.2f}", f"{g('LR', 'ht'):.2f} / {g('DNN', 'ht'):.2f}"])
A(tab(["Condition", "Input", "[Paper] LR / DNN", "Ours raw, pYIN LR / DNN", "Ours tuned, pYIN LR / DNN", "Ours tuned, Harvest LR / DNN"], rows))
A("Verdict: ✓ qualitatively (speech ≪ sine-wave; more formants → more identifiable; unmatched ≈ chance). Tuned values are close "
  "to the paper for most cells; sine-F2 / sine-F3 ordering differs.\n")

A("### Figure 1. t-SNE of speaker embeddings\n")
A(tab(["[Paper]", "Ours", "Verdict"], [["speech: separated speaker clusters; sine-F1F2F3: overlapping", "same pattern (results/main_paper/figures/figure1_tsne.png)", "✓"]]))

P2 = {("speech", "dnn"): (.32, .74, .63), ("sine_F1", "dnn"): (0, .82, .58), ("sine_F2", "dnn"): (0, .82, .58), ("sine_F3", "dnn"): (0, .82, .58),
      ("sine_F1F2", "dnn"): (.12, .73, .57), ("sine_F1F2F3", "dnn"): (.26, .73, .60),
      ("speech", "cnn"): (.41, .78, .68), ("sine_F1", "cnn"): (0, .82, .58), ("sine_F2", "cnn"): (0, .82, .58), ("sine_F3", "cnn"): (0, .82, .58),
      ("sine_F1F2", "cnn"): (.32, .74, .62), ("sine_F1F2F3", "cnn"): (.38, .75, .65),
      ("speech", "combined"): (.42, .80, .70), ("sine_F1F2", "combined"): (.33, .75, .63), ("sine_F1F2F3", "combined"): (.39, .77, .67)}


def dep_rows(models):
    rows = []
    for m in models:
        for r in REPS:
            s = mp[r][m]["segment"]; p = mp[r][m]["participant_vote"]
            pp = P2.get((r, m))
            rows.append([ML[m], RL[r], " / ".join(f"{v:.2f}" for v in pp) if pp else "not reported",
                         f"{s['F1_D']['mean']:.2f} / {s['F1_C']['mean']:.2f} / {s['Acc']['mean']:.2f}", f"{s['UAR']['mean']:.2f}",
                         f"{p['F1_D']['mean']:.2f} / {p['F1_C']['mean']:.2f} / {p['Acc']['mean']:.2f}", f"{p['UAR']['mean']:.2f}"])
    return rows


H2 = ["Model", "Input", "[Paper] F1(D) / F1(C) / Acc", "Ours segment F1(D) / F1(C) / Acc", "Ours seg. UAR", "Ours participant F1(D) / F1(C) / Acc", "Ours part. UAR"]
A("### Table 2. Depression detection — speaker-embedding DNN and FVTC CNN\n")
A("Ours = 5 seeds (42–46), epoch chosen on dev, test once. The paper does not say whether its numbers are per segment or per participant, "
  "so both are shown.\n")
A(tab(H2, dep_rows(["dnn", "cnn"])))
A("### Table 3. Depression detection — combined network\n")
A(tab(H2, dep_rows(["combined"])))
A("Verdict: ✗ not reproduced — every configuration is at or below chance (UAR ≈ 0.42–0.58) and below the all-control accuracy; "
  "the paper's ordering speech > sine-F1F2F3 > single formants is not found.\n")

A("### Table 4. ASR word error rate (%) — Kaldi ASpIRE\n")
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0, 92.47), "sine_F2": (99.63, 6.62, 0, 93.01), "sine_F3": (99.69, 6.63, 0, 93.06),
      "sine_F1F2": (98.44, 6.51, 0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0, 91.08)}
rows = []
for r in REPS:
    k = wer["kaldi_aspire"][r]; w = wer["whisper_small"][r]
    rows.append([RL[r], " / ".join(f"{v:.2f}" for v in P4[r]), f"{k['WER']:.2f} / {k['Sub']:.2f} / {k['Ins']:.2f} / {k['Del']:.2f}",
                 f"{w['WER']:.2f}"])
A(tab(["Input", "[Paper] WER / Sub / Ins / Del", "Ours Kaldi ASpIRE WER / Sub / Ins / Del", "[New] Whisper-small WER"], rows))
A("Verdict: ✓ reproduced (ours on 1500 complete training turns instead of the 7255 training segments). Whisper partly transcribes "
  "sine-F1F2F3.\n")

A("<!-- pagebreak -->\n")
# ------------------------------------------------------------------ PART 2
A("## Part 2 — Supporting paper (Huang et al., ICASSP 2020): published vs reproduced\n")
A("Whole-interview FVTC matrices; trained on train, epoch chosen on dev F1(D) as in the paper. The paper reports dev only; we add test.\n")
A("### Huang Table 1. Best configuration of the lr × dropout grid\n")
A(section((R / "fvtc_cnn/metrics/tables.md").read_text(), "Table 1 analogue").split("\n", 2)[2] + "\n")
A("### Huang Table 2. Mean of 30 runs (lr 3e-5, dropout 0.4, D = 100)\n")
PH = {"fmt": (.46, .82, 73.5, .656), "scf": (.42, .78, 69.6, .646), "mfcc": (.40, .84, 74.8, .633), "dmfcc": (.37, .77, 75.2, .595)}
FL = {"fmt": "Formants", "scf": "SCF", "mfcc": "MFCC", "dmfcc": "ΔMFCC"}
rows = []
for f in FL:
    t = J(R / f"fvtc_cnn/metrics/table2_{f}.json"); u = J(R / f"fvtc_cnn/metrics/table2_selUAR_{f}.json")
    m = lambda d, part, k: float(np.mean([x[part][k] for x in d]))
    rows.append([FL[f], f"{PH[f][0]:.2f} / {PH[f][1]:.2f} / {PH[f][2]:.1f} / {PH[f][3]:.3f}",
                 f"{m(t, 'dev', 'F1_D'):.2f} / {m(t, 'dev', 'F1_C'):.2f} / {100 * m(t, 'dev', 'Acc'):.1f} / {m(t, 'dev', 'UAR'):.3f}",
                 f"{m(t, 'test', 'F1_D'):.2f} / {m(t, 'test', 'F1_C'):.2f} / {100 * m(t, 'test', 'Acc'):.1f} / {m(t, 'test', 'UAR'):.3f}",
                 f"{m(u, 'test', 'UAR'):.3f}"])
A(tab(["Features", "[Paper] dev F1(D) / F1(H) / Acc % / UAR", "Ours dev F1(D) / F1(C) / Acc % / UAR", "Ours test F1(D) / F1(C) / Acc % / UAR",
       "[New] test UAR, UAR early stopping"], rows))
A("Verdict: dev F1(D) ≈ reproduced as a number, but an \"all depressed\" model already scores 0.511 on dev; F1(H), accuracy and UAR are "
  "not reproduced (≈ chance on dev and test). ✗ for the method.\n")

# ------------------------------------------------------------------ PART 3 summary
A("## Part 3 — Reproduction summary\n")
best_seg = max(mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in MODELS)
A(tab(["Published result", "Status", "Main reason"], [
    ["Sine-wave synthesis (5 variants)", "✓ implemented", "pYIN baseline; Harvest added"],
    ["Table 1 speaker EER", "✓ qualitative, ≈ quantitative after tuning", "different GE2E model; input scaling; voicing"],
    ["Figure 1 t-SNE", "✓", "–"],
    ["Tables 2–3 depression", "✗", f"all models at chance (best segment UAR {best_seg:.2f}); speaker memorisation"],
    ["Table 4 Kaldi WER", "✓", "–"],
    ["Huang Table 1–2 (dev F1(D))", "≈ number only", "degenerate all-depressed checkpoints; UAR at chance"],
    ["Huang UAR / F1(H) / accuracy", "✗", "no transferable signal on DAIC-WOZ in our implementation"],
]))

A("<!-- pagebreak -->\n")
# ------------------------------------------------------------------ PART 4 all models
A("## Part 4 — All models: test results\n")
A("Every model trained in the project, test partition. Seg. = 5-s segment level, Part. = participant level (majority vote unless noted). "
  "Values are means over seeds where several seeds were run.\n")

A("### 4.1 Base-paper models, fixed protocol (5 seeds)\n")
rows = []
for m in MODELS:
    for r in REPS:
        s = mp[r][m]["segment"]; p = mp[r][m]["participant_vote"]
        rows.append([ML[m], RL[r], f2(s["UAR"]["mean"], 3), f2(s["F1_D"]["mean"]), f2(s["Acc"]["mean"]), f2(s["AUC"]["mean"]),
                     f2(p["UAR"]["mean"], 3), f2(p["F1_D"]["mean"])])
A(tab(["Model", "Input", "Seg. UAR", "Seg. F1(D)", "Seg. Acc", "Seg. AUC", "Part. UAR", "Part. F1(D)"], rows))


def finals(sub):
    out = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); out[(d["pipeline"], d["rep"], d["model"])] = d
    return out


S2, B2 = finals("stage2_depression"), finals("stage2_uar_selection")
mu = lambda d, lv, k: float(np.mean([x["test"][lv][k] for x in d["runs"]]))
A("### 4.2 Stages 2 / 2b — dev-tuned training (lr × class weights), pYIN and Harvest voicing (5 seeds)\n")
A("Stage 2 selects the configuration by dev F1(D) (the paper's metric); Stage 2b re-selects it by dev UAR. Segment UAR / F1(D).\n")
rows = []
for m in MODELS:
    for r in REPS:
        rows.append([ML[m], RL[r]] + [f"{mu(D[(p, r, m)], 'segment', 'UAR'):.3f} / {mu(D[(p, r, m)], 'segment', 'F1_D'):.2f}"
                                       for D in (S2, B2) for p in ("pyin", "harvest")])
A(tab(["Model", "Input", "Stage 2 pYIN", "Stage 2 Harvest", "Stage 2b pYIN", "Stage 2b Harvest"], rows))

S3 = {(r["rep"], r["model"], r["arm"], r["level"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))}
A("### 4.3 Stage 3 — speaker-invariant training (5 seeds)\n")
A("base = no invariance (control), psn = per-speaker normalisation, adv = adversarial speaker loss. Segment UAR / participant UAR; "
  "last column = dev speaker-probe accuracy of the learned representation (chance 0.029) for base / psn / adv.\n")
rows = []
for m in MODELS:
    for r in REPS:
        g = lambda a, lv: float(S3[(r, m, a, lv)]["UAR_mean"])
        rows.append([ML[m], RL[r]] + [f"{g(a, 'segment'):.3f} / {g(a, 'participant_vote'):.3f}" for a in ("base", "psn", "adv")]
                    + [" / ".join(f"{float(S3[(r, m, a, 'segment')]['dev_speaker_probe_acc_mean']):.2f}" for a in ("base", "psn", "adv"))])
A(tab(["Model", "Input", "base", "psn", "adv", "speaker probe"], rows))

A("### 4.4 FVTC-CNN on whole interviews (Huang setting, 30 runs)\n")
rows = []
for f in FL:
    for tag, fn in (("F1(D) early stopping (paper)", f"table2_{f}"), ("UAR early stopping [New]", f"table2_selUAR_{f}")):
        d = J(R / f"fvtc_cnn/metrics/{fn}.json")
        m = lambda part, k: float(np.mean([x[part][k] for x in d]))
        rows.append([FL[f], tag, f2(m("dev", "UAR"), 3), f2(m("test", "UAR"), 3), f2(m("test", "F1_D")), f2(m("test", "AUC"))])
A(tab(["Features", "Selection", "Dev UAR", "Test UAR", "Test F1(D)", "Test AUC"], rows))

A("<!-- pagebreak -->\n")
A("### 4.5 Frozen SSL / speaker embeddings + classifiers [New]\n")
A("Layer and aggregation chosen on dev; LR / SVM one run, RF / MLP 5 seeds. ★ = classifier chosen on dev for that embedding.\n")
for rep, title in (("speech", "natural speech"), ("sine_F1F2F3", "sine-F1F2F3")):
    A(f"**Input: {title}**\n")
    rows = []
    for e in SSL:
        p = R / f"ssl/metrics/clf_{e}_{rep}.json"
        if not p.exists():
            continue
        c = J(p); cl = c["classifiers"]
        best = max(cl, key=lambda k: cl[k]["summary"]["dev_segment"]["UAR"]["mean"])
        for k in cl:
            s = cl[k]["summary"]
            rows.append([NM[e], str(c.get("best_layer", "–")), k + (" ★" if k == best else ""), f2(s["dev_segment"]["UAR"]["mean"], 3),
                         f2(s["test_segment"]["UAR"]["mean"], 3), f2(s["test_segment"]["F1_D"]["mean"]), f2(s["test_segment"]["AUC"]["mean"]),
                         f2(s["test_participant"]["UAR"]["mean"], 3)])
    A(tab(["Embedding", "Layer", "Classifier", "Dev UAR", "Test seg. UAR", "Test seg. F1(D)", "Test seg. AUC", "Test part. UAR"], rows))

fus = J(R / "fusion/metrics/fusion_results.json")
A("### 4.6 Fusion and fine-tuning [New]\n")
rows = []
for k, v in fus["all"].items():
    s = v["summary"]
    rows.append(["all 6 SSL models, feature-level", k.replace("|", ", "), f2(s["dev_segment"]["UAR"]["mean"], 3), f2(s["test_segment"]["UAR"]["mean"], 3),
                 f2(s["test_segment"]["F1_D"]["mean"]), f2(s["test_participant"]["UAR"]["mean"], 3)])
pwu = {k: v for k, v in fus["pairwise"].items()}
pw_test = max(pwu.items(), key=lambda kv: kv[1]["test_segment"]["UAR"])
pw_dev = max(pwu.items(), key=lambda kv: kv[1]["dev_segment"]["UAR"])
for lab, (k, v) in (("pairwise (LR), best on dev", pw_dev), ("pairwise (LR), best on test (observation only)", pw_test)):
    rows.append([lab, k.replace("|", ", "), f2(v["dev_segment"]["UAR"], 3), f2(v["test_segment"]["UAR"], 3),
                 f2(v["test_segment"]["F1_D"]), f2(v["test_participant"]["UAR"], 3)])
rows.append([f"pairwise (LR), all {len(pwu)} pairs", "range", "–",
             f"{min(v['test_segment']['UAR'] for v in pwu.values()):.3f}–{max(v['test_segment']['UAR'] for v in pwu.values()):.3f}", "–", "–"])
for k, v in fus["decision"].items():
    if k == "per_model_choice":
        continue
    rows.append(["decision-level", k, f2(v["dev_segment"]["UAR"], 3), f2(v["test_segment"]["UAR"], 3), f2(v["test_segment"]["F1_D"]),
                 f2(v["test_participant"]["UAR"], 3)])
ft = J(R / "ssl/finetune/wavlm_s0.json")
rows.append(["WavLM fine-tuned end-to-end (1 seed)", "AdamW, ≤ 8 epochs", "–", f2(ft["test"]["segment"]["UAR"], 3), f2(ft["test"]["segment"]["F1_D"]),
             f2(ft["test"]["participant"]["UAR"], 3) if "participant" in ft["test"] else "–"])
A(tab(["Type", "Configuration", "Dev UAR", "Test seg. UAR", "Test seg. F1(D)", "Test part. UAR"], rows))

A("### 4.7 Privacy: speaker-identification EER (%) of every embedding [New]\n")
A("Matched = attacker trains on the same representation; unmatched = attacker trains on natural speech. Embedding layer = the layer "
  "selected for depression (dep-layer) or the average of all layers.\n")
rows = []
for k, v in spk.items():
    if k == "protocol":
        continue
    e, lay = k.split("|")
    rows.append([NM.get(e, e), lay] + [f2(v.get(r, {}).get("matched_EER"), 1) for r in REPS] + [f2(v.get("sine_F1F2F3", {}).get("unmatched_EER"), 1)])
A(tab(["Embedding", "Layer", "speech", "sine-F1", "sine-F2", "sine-F3", "sine-F1F2", "sine-F1F2F3", "sine-F1F2F3 unmatched"], rows))

A("### 4.8 Best result of each family (test, segment UAR)\n")
fam = []
fam.append(["Base-paper models (fixed protocol)", max(((mp[r][m]["segment"]["UAR"]["mean"], f"{ML[m]}, {RL[r]}") for r in REPS for m in MODELS))])
fam.append(["Stage 2 (F1(D) selection)", max(((mu(d, "segment", "UAR"), f"{ML[k[2]]}, {RL[k[1]]}, {k[0]}") for k, d in S2.items()))])
fam.append(["Stage 2b (UAR selection)", max(((mu(d, "segment", "UAR"), f"{ML[k[2]]}, {RL[k[1]]}, {k[0]}") for k, d in B2.items()))])
for a in ("base", "psn", "adv"):
    fam.append([f"Stage 3 {a}", max(((float(S3[(r, m, a, 'segment')]["UAR_mean"]), f"{ML[m]}, {RL[r]}") for r in REPS for m in MODELS))])
fam.append(["FVTC-CNN whole files", max(((float(np.mean([x["test"]["UAR"] for x in J(R / f"fvtc_cnn/metrics/{p}_{f}.json")])), f"{FL[f]}, {p}")
                                         for f in FL for p in ("table2", "table2_selUAR")))])
sslb = []
for e in SSL:
    c = J(R / f"ssl/metrics/clf_{e}_speech.json")["classifiers"]
    b = max(c, key=lambda k: c[k]["summary"]["dev_segment"]["UAR"]["mean"])
    sslb.append((c[b]["summary"]["test_segment"]["UAR"]["mean"], f"{NM[e]} + {b} (dev-chosen)"))
fam.append(["SSL embeddings, speech (dev-chosen classifier)", max(sslb)])
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]["test_segment"]["UAR"]["mean"]
fam.append(["Best single model of the project", (w, "WavLM layer 10 + MLP (speech)")])
A(tab(["Family", "Best configuration", "Test seg. UAR"], [[f, b[1], f"{b[0]:.3f}"] for f, b in fam]))
A("Note: \"best\" rows pick the maximum on test only for this summary; models were selected on dev in the experiments themselves. "
  "Every value is close to chance (0.50).\n")

out_md = HERE / "RESULTS_COMPARISON_TABLES.md"
out_md.write_text("\n".join(L))
convert(out_md, HERE.parent / "RESULTS_COMPARISON_TABLES.pdf", "Results tables — published vs reproduced, and all models")
