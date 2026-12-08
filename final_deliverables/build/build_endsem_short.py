"""End-semester BTP report for Study A — short (about 5 pages), simple language, same style as the mid-semester report.
Our numbers are computed from the result files (read only); paper numbers are typed from Dumpala et al. (SMM 2021).

    python final_deliverables/build/build_endsem_short.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/BTP_End_Sem_Report_StudyA.pdf
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
OUT = Path(__file__).resolve().parent.parent / "BTP_End_Sem_Report_StudyA.pdf"
J = lambda p: json.load(open(p))

FL = "/usr/share/fonts/truetype/liberation/"
for n, f in (("TR", "LiberationSerif-Regular.ttf"), ("TR-B", "LiberationSerif-Bold.ttf"), ("TR-I", "LiberationSerif-Italic.ttf"),
             ("TR-BI", "LiberationSerif-BoldItalic.ttf")):
    pdfmetrics.registerFont(TTFont(n, FL + f))
registerFontFamily("TR", normal="TR", bold="TR-B", italic="TR-I", boldItalic="TR-BI")

TITLE = ParagraphStyle("t", fontName="TR-B", fontSize=15.5, leading=19, alignment=TA_CENTER, spaceAfter=3)
SUBT = ParagraphStyle("st", fontName="TR-B", fontSize=11, leading=13.5, alignment=TA_CENTER, spaceAfter=2)
META = ParagraphStyle("m", fontName="TR", fontSize=9.6, leading=12, alignment=TA_CENTER)
METAI = ParagraphStyle("mi", parent=META, fontName="TR-I")
ABSH = ParagraphStyle("ah", fontName="TR-B", fontSize=10.5, leading=13, alignment=TA_CENTER, spaceBefore=6, spaceAfter=2)
H1 = ParagraphStyle("h1", fontName="TR-B", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3, keepWithNext=1)
BODY = ParagraphStyle("b", fontName="TR", fontSize=9.8, leading=12, alignment=TA_JUSTIFY, spaceAfter=3.5)
ITEM = ParagraphStyle("i", parent=BODY, leftIndent=15, bulletIndent=4, spaceAfter=1.2)
CAP = ParagraphStyle("c", fontName="TR", fontSize=8.8, leading=10.6, alignment=TA_JUSTIFY, spaceAfter=2)
CELL = ParagraphStyle("cell", fontName="TR", fontSize=8.4, leading=9.6, alignment=TA_CENTER)
CELLL = ParagraphStyle("celll", parent=CELL, alignment=0)
GRP = ParagraphStyle("grp", fontName="TR-BI", fontSize=8.4, leading=9.6)
REF = ParagraphStyle("ref", parent=BODY, fontSize=8.6, leading=10.4, leftIndent=18, bulletIndent=0, spaceAfter=1.2, alignment=0)

PW, PH = A4
MARG = 1.8 * cm
TW = PW - 2 * MARG
story = []
P = lambda t, st=BODY: story.append(Paragraph(t, st))
Bu = lambda t: story.append(Paragraph(t, ITEM, bulletText="•"))
N = lambda i, t: story.append(Paragraph(t, ITEM, bulletText=f"{i}."))
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"


def _take_heading():
    if story and isinstance(story[-1], Paragraph) and story[-1].style.name == "h1":
        return [story.pop()]
    return []


def gtable(caption, header, blocks, widths, span_header=None, width_frac=1.0):
    """Grid table like the mid-semester report; our block first, the paper's block second."""
    ncol = len(header[-1])
    data = [[Paragraph(f"<b>{c}</b>", CELL if j else CELLL) for j, c in enumerate(h)] for h in header]
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#555555")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("BACKGROUND", (0, 0), (-1, len(header) - 1), colors.HexColor("#d9e2f3")), ("TOPPADDING", (0, 0), (-1, -1), 1.2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for sp in (span_header or []):
        st.append(("SPAN", *sp))
    for bi, (label, rows) in enumerate(blocks):
        if label:
            st += [("SPAN", (0, len(data)), (-1, len(data))),
                   ("BACKGROUND", (0, len(data)), (-1, len(data)), colors.HexColor("#eef5ee") if bi == 0 else colors.HexColor("#f2f2f2"))]
            data.append([Paragraph(label, GRP)] + [""] * (ncol - 1))
        for r in rows:
            data.append([Paragraph(str(c), CELL if j else CELLL) for j, c in enumerate(r)])
    tot = sum(widths)
    t = Table(data, colWidths=[TW * width_frac * w / tot for w in widths], style=TableStyle(st), hAlign="CENTER")
    story.append(KeepTogether(_take_heading() + [Spacer(1, 2), Paragraph(caption, CAP), t, Spacer(1, 6)]))


# ------------------------------------------------------------------ data (from result files)
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
NSEG = f"{seg['n_segments']:,}".replace(",", " ")
s = lambda r, m, k: f2(mp[r][m]["segment"][k]["mean"])
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
ft = J(R / "ssl/finetune/wavlm_s0.json")
g = lambda r, c, cl: f2(float(S1[(r, c, cl)]["ht"]))


def stage_stats(sub):
    F = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); F[(d["pipeline"], d["rep"], d["model"])] = d
    u = [np.mean([x["test"]["segment"]["UAR"] for x in d["runs"]]) for d in F.values()]
    runs = [J(R / sub / "runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
            for (p, r, m), d in F.items() for x in d["runs"]]
    return min(u), max(u), sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in runs), len(runs)


s2, s2b = stage_stats("stage2_depression"), stage_stats("stage2_uar_selection")
K3 = J(R / "stage3_speaker_invariant/key_facts.json")["arms"]
S3 = {(r["rep"], r["model"], r["arm"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))
      if r["level"] == "segment"}
probe = lambda a: np.mean([float(S3[(r, m, a)]["dev_speaker_probe_acc_mean"]) for r in REPS for m in ("dnn", "cnn", "combined")])

# ------------------------------------------------------------------ title
story += [Paragraph("Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations", TITLE),
          Paragraph("Study A — Sine-Wave Speech, Formant Coordination, Speaker Embeddings and Self-Supervised Models", SUBT),
          Paragraph("B.Tech Project — End-Semester Report", METAI),
          Paragraph("Komal Singh (2023UMA0217) – Study A  ·  Supervisor: Dr. Mrinmoy Bhattacharjee", META),
          Paragraph("Mathematics and Computing, IIT Jammu  ·  November 2026", META),
          Paragraph("Abstract", ABSH)]
P("A speech recording can show signs of depression, but it also reveals who is speaking and what they said. Dumpala et al. [1] "
  "proposed <i>sine-wave speech</i>: the voice is replaced by one to three simple tones that follow the formants, to hide the speaker "
  "and the words while keeping signs of depression. In Study A we rebuilt their full system on the DAIC-WOZ dataset. Since the "
  f"mid-semester report we improved the segmentation (six rules compared, {NSEG} segments), repeated all runs with five seeds and "
  "checked every result. The paper's privacy results were reproduced: sine-wave speech makes speakers much harder to recognise and "
  "speech recognition fails on it. The depression results were not: on new speakers every model is close to guessing "
  f"(UAR {min(segU):.2f}–{max(segU):.2f}). The main reasons are that the models learn the speakers instead of depression, and that the "
  "authors' speaker model and training details are not available. We also tested six modern self-supervised speech models; WavLM "
  f"was the best (UAR {w['test_segment']['UAR']['mean']:.2f}), but the signal is still weak.")

# ------------------------------------------------------------------ 1
P("1. Introduction", H1)
P("Depression changes how people speak: speech becomes slower, flatter and less energetic. A computer could therefore help to detect "
  "depression from a recorded interview. The problem is privacy: the recording also contains the person's voice (who they are) and "
  "their words (what they said). This project studies how much speaker identity and depression information overlap in speech; this "
  "report covers <b>Study A</b>, while the companion Study B (Isha Singh) uses speaker embeddings on the E-DAIC dataset.")
P("Study A follows Dumpala et al. [1]. Their idea is <b>sine-wave speech</b>: keep only the <b>formants</b> F1, F2, F3 (the resonances of "
  "the mouth) as simple tones. Rhythm and mouth movements stay, while the voice and most words disappear. Their models use a "
  "<b>speaker embedding</b> (a 256-number \"voice fingerprint\" from a GE2E model [4]) and <b>FVTC-Formants</b> (a table showing how the "
  "formants move together over time, from Huang et al. [2]).")
P("<b>Goals.</b> (1) Rebuild the paper's system and compare every table; (2) find out why the depression results differ; (3) try six "
  "modern speech models and a stronger privacy test.")

# ------------------------------------------------------------------ 2
P("2. Progress Since the Mid-Semester Report", H1)
for t in [f"<b>Better segmentation:</b> six rules compared; the closest to the paper (rule E, {NSEG} segments) replaces the mid-semester rule (11 908).",
          "<b>More reliable results:</b> five seeds instead of three, full training logs, and an extra metric (UAR) that shows real detection.",
          "<b>Closer to the paper:</b> a second version of the pipeline with the paper's pitch tool (Harvest); the paper's speech-recognition test (Kaldi) added.",
          "<b>Extensions:</b> six self-supervised speech models, a stronger privacy attacker, and experiments that remove speaker information.",
          "<b>Checking:</b> separate scripts re-calculated every result from saved predictions."]:
    Bu(t)
P("All numbers in this report replace the mid-semester tables. The mid-semester conclusions are confirmed and now explained.")

# ------------------------------------------------------------------ 3
P("3. Data and Segmentation", H1)
P("We use <b>DAIC-WOZ</b> [3]: 189 interviews with a virtual interviewer (\"Ellie\"), split into 107 training, 35 validation and 47 test "
  "people. A person counts as depressed if their PHQ-8 score is 10 or more. The test people are used only once, at the very end.")
P("The paper cuts each interview into pieces (\"segments\") of at least 5 seconds and combines short answers, giving 13 386 segments. "
  "It does not say what happens to long answers or to leftover speech. So we tried <b>six rules</b> and counted the segments (Table 1).")
gtable("<b>Table 1.</b> Number of segments for each rule (ours, upper block) and in the paper (lower block).",
       [["Rule", "What happens to long / short answers", "Train", "Dev", "Test", "Total"]],
       [("Ours", [["A (mid-sem)", "answer ≥ 5 s = one segment; short answers joined", "5993", "2599", "3316", "11 908"],
                  ["B", "long answer kept whole", "5879", "2483", "3235", "11 597"],
                  ["C", "as B, only speaking time counted", "4993", "2020", "2743", "9 756"],
                  ["D", "long answers cut into 5-s pieces, rest dropped", "6265", "2576", "3399", "12 240"],
                  ["<b>E (used)</b>", "<b>long answers cut into 5-s pieces, rest carried over</b>", "<b>6845</b>", "<b>2780</b>", "<b>3739</b>",
                   f"<b>{NSEG}</b>"],
                  ["F", "total speaking time ÷ 5 s", "9222", "3498", "4790", "17 510"]]),
        ("Paper [1]", [["Paper", "not fully described", "7255", "2548", "3583", "13 386"]])],
       widths=[1.3, 4.6, 0.8, 0.8, 0.8, 0.9], width_frac=0.92)
P("<b>Rule E</b> was closest to the paper, so we used it:", BODY)
for i, t in enumerate(["Only the participant's speech is used (never Ellie's).",
                       "Answers with no Ellie speech in between form a group.",
                       "Every time 5 s of speech is collected, a 5-s segment is cut (a 12-s answer gives two; 3 s + 4 s give one).",
                       "The leftover part is carried to the next answer; leftovers under 5 s are dropped when Ellie speaks.",
                       "Each segment gets its speaker's label (depressed or not)."], 1):
    N(i, t)
P("No rule matched the paper exactly, so the paper's exact rule is still unknown. We did not tune the rule to copy the paper's numbers.")

# ------------------------------------------------------------------ 4
P("4. Method", H1)
P("<b>Sine-wave speech.</b> For each 5-s segment we find F1, F2, F3 with the program Praat, check which parts are voiced, and replace "
  "each formant by a smooth tone with the same frequency and loudness. Five versions are made: sine-F1, sine-F2, sine-F3, sine-F1F2 and "
  "sine-F1F2F3.")
P("<b>Models (as in the paper).</b> (a) A small neural network (DNN) on the speaker embedding; (b) a dilated CNN on the FVTC table; "
  "(c) a combined network using both. For privacy we test (i) <b>speaker identification</b>, measured by EER (higher = harder to "
  "recognise the speaker), and (ii) <b>speech recognition</b> with Kaldi, measured by WER (higher = fewer words understood).")
P("<b>Training and scoring.</b> Models learn on the training people, settings are chosen on the validation people, and results are "
  "measured once on the test people (mean of five runs). Besides the paper's F1(D), F1(C) and accuracy, we report <b>UAR</b> (the "
  "average of how well each class is found). UAR is 0.50 for guessing, while simply saying \"not depressed\" for everyone already gives "
  "74 % accuracy.")

# ------------------------------------------------------------------ 5
P("5. Results Compared with the Paper", H1)
P1 = {"speech": (1.29, 0.97, "–", "–"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
d = lambda v: v if isinstance(v, str) else f2(v)
gtable("<b>Table 2.</b> Speaker identification error, EER (%). Matched: the attacker trains on the same kind of audio; unmatched: the "
       "attacker trains on normal speech. Higher = more private.",
       [["Input", "Matched", "", "Unmatched", ""], ["", "Logistic Regressor", "DNN", "Logistic Regressor", "DNN"]],
       [("Ours", [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]),
                   "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]),
        ("Paper [1]", [[RL[r], *[d(v) for v in P1[r]]] for r in REPS])],
       widths=[2, 1.6, 1.1, 1.6, 1.1], span_header=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 1))], width_frac=0.75)
P("<b>Reproduced.</b> Like the paper: speech is easy to recognise, sine-wave speech is much harder, fewer formants means more privacy, "
  "and the unmatched attacker is close to guessing (50 %). Our errors are higher because we had to use a different speaker model. With "
  f"tuned classifiers and the paper's pitch tool, sine-F1F2F3 gives {g('sine_F1F2F3', 'matched', 'LR')} % (paper 8.05 %).")
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
gtable("<b>Table 3.</b> Depression detection with the speaker embedding (Spk-Emb) and with FVTC-Formants (5-s segments). UAR 0.50 = "
       "guessing; the paper does not report UAR.",
       [["Input", "Spk-Emb", "", "", "", "FVTC-Formants", "", "", ""], ["", "F1(D)", "F1(C)", "Acc.", "UAR", "F1(D)", "F1(C)", "Acc.", "UAR"]],
       [("Ours", [[RL[r]] + [s(r, m, k) for m in ("dnn", "cnn") for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in REPS]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P2[r][:3]], "–", *[f2(v) for v in P2[r][3:]], "–"] for r in REPS])],
       widths=[1.6] + [1] * 8, span_header=[((1, 0), (4, 0)), ((5, 0), (8, 0)), ((0, 0), (0, 1))], width_frac=0.85)
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
      "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
R3 = ["speech", "sine_F1F2", "sine_F1F2F3"]
gtable("<b>Table 4.</b> Depression detection with the combined network.",
       [["Input", "F1(D)", "F1(C)", "Acc.", "UAR"]],
       [("Ours", [[RL[r]] + [s(r, "combined", k) for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in R3]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P3[r]], "–"] for r in R3])], widths=[1.6, 1, 1, 1, 1], width_frac=0.5)
P(f"<b>Not reproduced.</b> All our depression models are close to guessing (UAR {min(segU):.2f}–{max(segU):.2f}) and below the 74 % "
  "accuracy of saying \"not depressed\" for everyone. On normal speech our F1(D) is much lower than the paper's (0.20 vs 0.42 for the "
  "combined network), and single formants do not give the paper's 0.00.")
gtable("<b>Table 5.</b> Speech recognition with Kaldi ASpIRE (%). Sub., Ins., Del. = substituted, inserted and deleted words.",
       [["Input", "WER", "Sub.", "Ins.", "Del."]],
       [("Ours", [[RL[r]] + [f2(wer["kaldi_aspire"][r][k]) for k in ("WER", "Sub", "Ins", "Del")] for r in REPS]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P4[r]]] for r in REPS])], widths=[1.6, 1, 1, 1, 1], width_frac=0.55)
P("<b>Reproduced.</b> Kaldi understands normal speech (21 % errors, same as the paper) but almost nothing of sine-wave speech (98–100 %).")

# ------------------------------------------------------------------ 6
P("6. Why the Depression Results Did Not Match", H1)
for i, t in enumerate([
        "<b>The models learn the speakers.</b> Each training person gives about 64 segments, all with the same label. The easiest way for "
        "a model to get the training data right is to recognise each person's voice. Training accuracy reached 100 % while results on new "
        "people stayed at guessing. This is also why normal speech (most voice information) gave the <i>worst</i> results.",
        "<b>The authors' speaker model is not public.</b> They trained their own GE2E model on LibriSpeech and VoxCeleb; we used "
        "<b>Resemblyzer</b>, a free GE2E model, which gives different embeddings.",
        "<b>Training details are missing</b> (learning rate, number of epochs, how the final model was chosen, segment or person level). "
        "Searching over these settings did not help (Section 8).",
        "<b>Different segmentation</b> (Section 3) and <b>pitch tool</b> (pYIN instead of Harvest; Harvest gave the same depression results).",
        "<b>F1(D) can look good without detecting anything:</b> calling everyone depressed already gives F1(D) 0.41 on our test segments.",
        "<b>The paper's own table does not add up:</b> F1(C) 0.82 with 58 % accuracy (single formants) is impossible for one test set.",
        "<b>Small test set:</b> 47 people, so one person changes accuracy by about 2 %."], 1):
    N(i, t)

# ------------------------------------------------------------------ 7
P("7. Extension: Self-Supervised Speech Models", H1)
P("Because the paper's features did not work, we tried six modern speech models: wav2vec 2.0, HuBERT, WavLM, XLS-R (they learn from "
  "large amounts of unlabelled audio by guessing hidden parts) and Whisper, Parakeet (speech-recognition models). We used them "
  "without retraining: each 5-s segment goes in, we average the output of the best layer, and train simple classifiers on it (logistic "
  "regression, SVM, random forest, small neural network). The classifier that was best on the validation people was tested once.")
MODELS = [("wav2vec2", "wav2vec 2.0"), ("hubert", "HuBERT"), ("wavlm", "WavLM"), ("xlsr", "XLS-R"), ("whisper", "Whisper"),
          ("parakeet", "Parakeet"), ("ge2e", "GE2E (paper's input)")]
rows = []
for k, n in MODELS:
    c = J(R / f"ssl/metrics/clf_{k}_speech.json"); cl = c["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); sm = cl[b]["summary"]
    cs = J(R / f"ssl/metrics/clf_{k}_sine_F1F2F3.json")["classifiers"]
    bs = max(cs, key=lambda x: cs[x]["summary"]["dev_segment"]["UAR"]["mean"])
    v = spk[f"{k}|dep-layer"]
    rows.append([n, b, f"{sm['test_segment']['UAR']['mean']:.3f}", f"{sm['test_participant']['UAR']['mean']:.3f}",
                 f"{cl['MLP']['summary']['test_segment']['UAR']['mean']:.3f}", f"{cs[bs]['summary']['test_segment']['UAR']['mean']:.3f}",
                 f"{v['sine_F1F2F3']['matched_EER']:.1f}"])
gtable("<b>Table 6.</b> Depression detection with self-supervised models (test set). UAR 0.50 = guessing. Last column: speaker "
       "identification EER (%) on sine-F1F2F3 for an attacker trained on sine-wave speech (lower = less private).",
       [["Model", "Best classifier", "UAR (segment)", "UAR (person)", "UAR with MLP", "UAR on sine-F1F2F3", "Speaker EER on sine-F1F2F3"]],
       [(None, rows)], widths=[2.1, 1.1, 1, 1, 1, 1.2, 1.4])
P(f"<b>WavLM was the best model</b> (with a small neural network: UAR {w['test_segment']['UAR']['mean']:.3f} per segment, "
  f"{w['test_participant']['UAR']['mean']:.3f} per person) — better than all of the paper's models, but only a little above guessing. "
  "The paper's GE2E embeddings stayed below 0.50. Combining models did not help, and retraining WavLM fully made it worse "
  f"({ft['test']['segment']['UAR']:.2f}) because it memorised the training speakers. On sine-wave speech every model fell to about 0.50.")
P("<b>Privacy is weaker than it looks.</b> An attacker who trains on sine-wave speech recognises speakers well again (4.5–11 % EER for most of "
  f"these models; Parakeet 21 %), and the modern recogniser Whisper understands part of sine-F1F2F3 (WER {wer['whisper_small']['sine_F1F2F3']['WER']:.0f} % "
  "instead of Kaldi's 98 %). Sine-wave speech only protects against attackers who do not adapt to it.")

# ------------------------------------------------------------------ 8
P("8. Follow-up Experiments", H1)
gtable("<b>Table 7.</b> Extra experiments to test possible explanations (test set; settings always chosen on the validation people).",
       [["Stage", "What we changed", "Result"]],
       [(None, [["1", "the paper's pitch tool (Harvest) and tuned speaker classifiers",
                 f"speaker results close to the paper ({g('sine_F1F2F3', 'matched', 'LR')} % vs 8.05 %); depression unchanged"],
                ["2", "searched learning rate and class weights (chosen by F1(D))",
                 f"UAR {s2[0]:.2f}–{s2[1]:.2f}; {s2[2]} of {s2[3]} runs called everyone depressed"],
                ["2b", "same, chosen by UAR", f"UAR {s2b[0]:.2f}–{s2b[1]:.2f}; fewer such runs ({s2b[2]})"],
                ["3", "removed speaker information: none / per-speaker normalisation / adversarial training",
                 f"UAR {K3['base']['segment_UAR']['mean']:.2f} / {K3['psn']['segment_UAR']['mean']:.2f} / {K3['adv']['segment_UAR']['mean']:.2f}"]])],
       widths=[0.5, 3.6, 4.2])
P(f"Stage 3 removed the speaker information almost completely (speaker recognition from the model fell from {probe('base'):.2f} to "
  f"{probe('psn'):.2f}, guessing = 0.03), but depression detection still stayed at guessing. So learning the speakers explains why some "
  "models were <i>worse</i> than guessing, but there is no hidden depression signal underneath.")

# ------------------------------------------------------------------ 9
P("9. Challenges We Solved", H1)
for t in ["<b>Unclear segmentation:</b> six rules written and compared (Section 3).",
          "<b>Different pitch tool:</b> built a second full pipeline with Harvest (10 GB of audio) and found a 25 ms timing offset in the first one.",
          "<b>FVTC formula:</b> used literally, no model could learn from it; we checked our CNN on a test pattern and used a \"centred\" version.",
          "<b>A bug</b> in our first speaker error calculation was found, fixed, and all affected results were re-run.",
          "<b>Limited hardware:</b> one 8 GB GPU — large models were run one at a time with memory-saving tricks.",
          "<b>Trust in results:</b> about 2 000 training runs were logged and every number was re-checked by separate scripts."]:
    Bu(t)

# ------------------------------------------------------------------ 10
P("10. Limitations and Future Work", H1)
P("<b>Limitations:</b> a small test set (47 people); the authors' speaker model and exact segmentation are not available; some training "
  "settings had to be guessed. <b>Future work:</b> use one combined sample per person instead of many segments; test on all 189 people "
  "with cross-validation and on the larger E-DAIC dataset (as in Study B); test attackers trained on sine-wave speech.")

P("11. Conclusion", H1)
P("We rebuilt the sine-wave speech system of Dumpala et al. on DAIC-WOZ. Its privacy results were reproduced for attackers trained on "
  "normal speech, but its depression results were not: on new people every model is close to guessing. The main reasons are that the "
  "models learn the speakers instead of depression, the authors' speaker model is not available, and training details are missing. "
  f"Modern self-supervised models helped a little (WavLM best, UAR {w['test_segment']['UAR']['mean']:.2f}). For the shared project "
  "question, Study A shows that speaker identity is much stronger than depression in these speech features, so speaker-independent "
  "testing is essential.")

P("References", H1)
for i, t in enumerate([
        "S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte and S. Oore, \"Sine-wave speech and privacy-preserving depression detection,\" in Proc. SMM, 2021.",
        "Z. Huang, J. Epps and D. Joachim, \"Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,\" in Proc. ICASSP, 2020.",
        "J. Gratch et al., \"The distress analysis interview corpus of human and computer interviews,\" in Proc. LREC, 2014.",
        "L. Wan, Q. Wang, A. Papir and I. L. Moreno, \"Generalized end-to-end loss for speaker verification,\" in Proc. ICASSP, 2018.",
        "A. Baevski et al., \"wav2vec 2.0,\" NeurIPS 2020; W.-N. Hsu et al., \"HuBERT,\" TASLP 2021; S. Chen et al., \"WavLM,\" JSTSP 2022; "
        "A. Radford et al., \"Whisper,\" ICML 2023.",
        "A. Ravi et al., \"A step towards preserving speakers' identity while detecting depression via speaker disentanglement,\" in Proc. INTERSPEECH, 2022."], 1):
    story.append(Paragraph(t, REF, bulletText=f"[{i}]"))


def deco(c, doc):
    c.saveState()
    c.setFont("TR-I", 8); c.setFillColor(colors.HexColor("#666666"))
    c.drawRightString(PW - MARG, PH - 1.1 * cm, "Speaker identity and depression-related information in speech — Study A")
    c.setFont("TR", 9); c.setFillColor(colors.black)
    c.drawCentredString(PW / 2, 1.05 * cm, str(doc.page))
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARG, rightMargin=MARG, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                  title="Speech, Identity, and Depression — Study A, End-Semester Report", author="Komal Singh").build(
    story, onFirstPage=deco, onLaterPages=deco)
print("wrote", OUT)
