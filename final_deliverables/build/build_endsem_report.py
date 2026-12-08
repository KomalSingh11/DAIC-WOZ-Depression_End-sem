"""End-semester BTP report for Study A, in the style of the mid-semester report (single column, Times-like font, running header,
numbered sections, grid tables). Our numbers are computed from the result files (read only); paper numbers are typed from
Dumpala et al. (SMM 2021).

    python final_deliverables/build/build_endsem_report.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/BTP_End_Sem_Report_StudyA_Detailed.pdf (10-page detailed version)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "BTP_End_Sem_Report_StudyA_Detailed.pdf"
J = lambda p: json.load(open(p))

FL = "/usr/share/fonts/truetype/liberation/"
for n, f in (("TR", "LiberationSerif-Regular.ttf"), ("TR-B", "LiberationSerif-Bold.ttf"), ("TR-I", "LiberationSerif-Italic.ttf"),
             ("TR-BI", "LiberationSerif-BoldItalic.ttf")):
    pdfmetrics.registerFont(TTFont(n, FL + f))
registerFontFamily("TR", normal="TR", bold="TR-B", italic="TR-I", boldItalic="TR-BI")

TITLE = ParagraphStyle("t", fontName="TR-B", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=4)
SUBT = ParagraphStyle("st", fontName="TR-B", fontSize=11.5, leading=14, alignment=TA_CENTER, spaceAfter=3)
META = ParagraphStyle("m", fontName="TR", fontSize=10, leading=12.5, alignment=TA_CENTER, spaceAfter=1)
METAI = ParagraphStyle("mi", parent=META, fontName="TR-I")
ABSH = ParagraphStyle("ah", fontName="TR-B", fontSize=11, leading=14, alignment=TA_CENTER, spaceBefore=8, spaceAfter=3)
H1 = ParagraphStyle("h1", fontName="TR-B", fontSize=12.5, leading=15, spaceBefore=9, spaceAfter=4, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="TR-B", fontSize=10.8, leading=13, spaceBefore=6, spaceAfter=2, keepWithNext=1)
BODY = ParagraphStyle("b", fontName="TR", fontSize=10, leading=12.4, alignment=TA_JUSTIFY, spaceAfter=4)
ITEM = ParagraphStyle("i", parent=BODY, leftIndent=16, bulletIndent=5, spaceAfter=1.5)
CAP = ParagraphStyle("c", fontName="TR", fontSize=9, leading=11, alignment=TA_JUSTIFY, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="TR", fontSize=8.6, leading=10, alignment=TA_CENTER)
CELLL = ParagraphStyle("celll", parent=CELL, alignment=0)
GRP = ParagraphStyle("grp", fontName="TR-BI", fontSize=8.6, leading=10)
REF = ParagraphStyle("ref", parent=BODY, fontSize=9, leading=11, leftIndent=20, bulletIndent=0, spaceAfter=2, alignment=0)

PW, PH = A4
MARG = 1.9 * cm
TW = PW - 2 * MARG
story = []
P = lambda t, st=BODY: story.append(Paragraph(t, st))
Bu = lambda t: story.append(Paragraph(t, ITEM, bulletText="•"))
N = lambda i, t: story.append(Paragraph(t, ITEM, bulletText=f"{i}."))
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"
HEAD_BG = colors.HexColor("#d9e2f3")


def _take_heading():
    """If the last flowable is a section heading, remove it so it can be kept on the same page as the next table/figure."""
    if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h1", "h2"):
        return [story.pop()]
    return []


def gtable(caption, header, blocks, widths, span_header=None, width_frac=1.0):
    """Grid table like the mid-sem report. blocks: [(group label or None, rows)]: our block first, paper block second."""
    ncol = len(header[-1])
    data = [[Paragraph(f"<b>{c}</b>", CELL if j else CELLL) for j, c in enumerate(h)] for h in header]
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#555555")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("BACKGROUND", (0, 0), (-1, len(header) - 1), HEAD_BG), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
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
    t = Table(data, colWidths=[TW * width_frac * w / tot for w in widths], style=TableStyle(st), hAlign="CENTER", repeatRows=len(header))
    story.append(KeepTogether(_take_heading() + [Spacer(1, 3), Paragraph(caption, CAP), t, Spacer(1, 7)]))


def figure(path, caption, width_frac=0.9, max_h=9 * cm):
    iw, ih = PILImage.open(path).size
    w = TW * width_frac; h = w * ih / iw
    if h > max_h:
        h = max_h; w = h * iw / ih
    story.append(KeepTogether(_take_heading() + [Spacer(1, 4), Image(str(path), width=w, height=h), Paragraph(caption, CAP), Spacer(1, 4)]))


# ------------------------------------------------------------------ data (from result files)
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
s = lambda r, m, k, lv="segment": f2(mp[r][m][lv][k]["mean"])
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
ft = J(R / "ssl/finetune/wavlm_s0.json")


def finals(sub):
    out = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); out[(d["pipeline"], d["rep"], d["model"])] = d
    return out


def stage_stats(sub):
    F = finals(sub)
    u = [np.mean([x["test"]["segment"]["UAR"] for x in d["runs"]]) for d in F.values()]
    runs = [J(R / sub / "runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
            for (p, r, m), d in F.items() for x in d["runs"]]
    return min(u), max(u), sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in runs), len(runs)


s2, s2b = stage_stats("stage2_depression"), stage_stats("stage2_uar_selection")
K3 = J(R / "stage3_speaker_invariant/key_facts.json")["arms"]
S3 = {(r["rep"], r["model"], r["arm"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))
      if r["level"] == "segment"}
probe = lambda a: np.mean([float(S3[(r, m, a)]["dev_speaker_probe_acc_mean"]) for r in REPS for m in ("dnn", "cnn", "combined")])
fv = {f: J(R / f"fvtc_cnn/metrics/table2_{f}.json") for f in ("fmt", "scf", "mfcc", "dmfcc")}
fvm = lambda f, part, k: float(np.mean([x[part][k] for x in fv[f]]))

# ------------------------------------------------------------------ title page block
story += [Paragraph("Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations", TITLE),
          Paragraph("Study A — Sine-Wave Speech, Formant Coordination, Speaker Embeddings and Self-Supervised Speech Models", SUBT),
          Paragraph("B.Tech Project — End-Semester Report", METAI),
          Paragraph("Komal Singh (2023UMA0217) – Study A  ·  Supervisor: Dr. Mrinmoy Bhattacharjee", META),
          Paragraph("Mathematics and Computing, IIT Jammu  ·  November 2026", META),
          Paragraph("Abstract", ABSH)]
P("Speech carries depression-related cues, but it also reveals who is speaking and what is said. Study A investigates the approach of "
  "Dumpala et al. [1], who replace speech by <i>sine-wave speech</i> — a sum of one to three formant-following sinusoids — to suppress "
  "speaker identity and words while keeping depression-related structure, using speaker embeddings, the FVTC-Formants features of "
  "Huang et al. [2] and a combined network on DAIC-WOZ. Since the mid-semester report, the full pipeline was rebuilt with a "
  f"segmentation closer to the paper (rule E, {seg['n_segments']:,} segments, chosen after comparing six rules), re-run with five seeds, "
  "and every result was independently verified. The speaker-identity results of the paper are reproduced: sine-wave speech is much "
  "harder to identify, and the Kaldi recogniser fails on it. The depression results are not reproduced: on unseen test speakers every "
  f"model is close to chance (unweighted average recall, UAR, {min(segU):.2f}–{max(segU):.2f}). We identify the main causes — chiefly "
  "speaker memorisation, an unavailable speaker encoder (Resemblyzer replaces the authors' GE2E model) and unreported training "
  "details — and extend the study with six self-supervised speech models, of which WavLM performs best "
  f"(UAR {w['test_segment']['UAR']['mean']:.2f}), with a stronger privacy evaluation and with speaker-invariant training.".replace(",", ",", 1))

# ------------------------------------------------------------------ 1
P("1. Introduction", H1)
P("A clinical interview recording carries three overlapping layers of information: the words, the speaker's identity, and the "
  "speaker's mental state [3]. Automatic depression screening tries to use the third layer, but the first two are hard to remove: "
  "anonymising the transcript does not hide the voice, and the acoustic cues that identify a speaker (pitch, formants, articulation) "
  "overlap with those that change with depression. This project, carried out as two complementary studies, examines this overlap. "
  "This report covers <b>Study A</b>; the companion Study B (Isha Singh) builds a depression detector directly on speaker-embedding "
  "representations of E-DAIC.")
P("Study A follows Dumpala et al. [1], who propose <b>sine-wave speech</b> as a privacy-preserving representation, and whose depression "
  "models use the FVTC-Formants features and dilated CNN of Huang et al. [2]. The mid-semester report presented a first implementation, "
  "in which speaker identification behaved as expected but depression detection did not exceed a majority-class baseline. This report "
  "presents the completed work: a more faithful and fully verified reimplementation, a table-by-table comparison with the paper, an "
  "explanation of why the depression results differ, and three extensions — self-supervised speech models, a stronger privacy test, "
  "and experiments that try to remove speaker information.")

# ------------------------------------------------------------------ 2
P("2. Progress Since the Mid-Semester Report", H1)
gtable("<b>Table 1.</b> Changes between the mid-semester and the end-semester state of Study A.",
       [["Item", "Mid-semester report", "End-semester report"]],
       [(None, [["Segmentation", "one rule (A): 11 908 segments", f"six rules compared; rule E used: {seg['n_segments']:,} segments (paper 13 386)".replace(",", " ")],
                ["Seeds per configuration", "3", "5 (and full per-epoch training logs)"],
                ["Metrics", "F1(D), F1(C), accuracy", "adds UAR (chance = 0.50), AUC, participant level"],
                ["Pitch / voicing tool", "pYIN", "pYIN, plus a complete second pipeline with Harvest (as in the paper)"],
                ["Speech recognition (paper Table 4)", "not run", "Kaldi ASpIRE reproduced; Whisper added"],
                ["Supporting paper (FVTC-CNN)", "segment level only", "also validated in its own whole-interview setting"],
                ["Extensions", "—", "six SSL models, fusion, fine-tuning, matched privacy attacker, follow-up stages 1–3"],
                ["Verification", "manual", "independent scripts recompute every result; all quoted numbers checked automatically"]])],
       widths=[2.3, 2.6, 4.6])
P("All tables in this report use rule E and the five-seed runs; they replace the mid-semester tables (which used rule A and three seeds). "
  "The conclusions of the mid-semester report are confirmed, and now explained.")

# ------------------------------------------------------------------ 3
P("3. Background", H1)
P("3.1 Formants and sine-wave speech", H2)
P("Formants F1, F2 and F3 are the resonances of the vocal tract: F1 relates to mouth opening, F2 to tongue position, and F3 to lip "
  "rounding and speaker-specific detail. Sine-wave speech replaces the speech signal by one sinusoid per formant that follows the "
  "formant's frequency and amplitude over time. Rhythm, timing and articulatory movement are kept; pitch harmonics, voice quality and "
  "most of the words are lost.")
P("3.2 Speaker embeddings and FVTC", H2)
P("A speaker embedding (d-vector) is a 256-dimensional vector from a GE2E speaker encoder [4], trained so that recordings of the same "
  "person lie close together. FVTC-Formants [2] describe articulatory coordination: for every pair of formants and every delay from 0 to "
  "100 frames, the normalised delayed correlation is computed, giving a 9 × 101 matrix per segment. Depression is thought to reduce "
  "this coordination (psychomotor slowing).")
P("3.3 Self-supervised speech models", H2)
P("Self-supervised (SSL) models such as wav2vec 2.0, HuBERT and WavLM [10] learn from large amounts of unlabelled audio by predicting "
  "masked parts of the input; Whisper and Parakeet are large speech-recognition models. Their layer outputs (embeddings) are strong "
  "general-purpose speech features, but they also encode the speaker strongly.")

# ------------------------------------------------------------------ 4
P("4. Problem Statement and Objectives", H1)
P("<b>Problem statement.</b> Given DAIC-WOZ interview speech with PHQ-8-derived labels, determine whether sine-wave speech supports "
  "depression detection on unseen speakers while suppressing speaker identity and words, as claimed in [1], and explain any difference "
  "from the published results.")
P("<b>Objectives.</b>", BODY)
for i, t in enumerate(["Reimplement the complete pipeline of [1] and compare every published table with our results.",
                       "Reconstruct the unreported segmentation as closely as possible and document every assumption.",
                       "Identify why depression results differ, testing the most plausible causes experimentally.",
                       "Extend the study with six SSL models and a stronger (adaptive) privacy attacker."], 1):
    N(i, t)
P("<b>Research questions.</b> (RQ1) Does speaker-identification error rise as fewer formants are kept, and approach chance for an "
  "attacker trained on natural speech? (RQ2) Do the depression models perform better than chance on unseen speakers? (RQ3) If not, why? "
  "(RQ4) Do SSL embeddings carry more transferable depression information, and how much identity do they leak?")

# ------------------------------------------------------------------ 5
P("5. Dataset and Segmentation", H1)
P("Study A uses DAIC-WOZ [3]: 189 interviews with a virtual interviewer (\"Ellie\"), each with a time-stamped transcript and a PHQ-8 "
  "score. A participant is labelled depressed if PHQ-8 ≥ 10. The official AVEC partitions are used: 107 training, 35 validation (dev) and "
  "47 test participants (30, 12 and 14 depressed). The test partition is used only once, for the final evaluation of each configuration.")
P("5.1 Comparing six segmentation rules", H2)
P("The paper states only that segments are non-overlapping, at least five seconds long, and that short responses are combined, and "
  "reports 13 386 segments. It does not say what happens to long answers or to leftover speech. The mid-semester rule (A) produced "
  "11 908 segments, so we implemented six readings of the description and counted the resulting segments (Table 2).")
gtable("<b>Table 2.</b> Number of segments for six segmentation rules (ours, upper block) and in the paper (lower block).",
       [["Rule", "How long / short answers are handled", "Train", "Dev", "Test", "Total"]],
       [("Ours", [["A (mid-sem)", "an answer ≥ 5 s is one segment; short answers joined and cut to 5 s", "5993", "2599", "3316", "11 908"],
                  ["B", "long answer kept whole; short answers joined (time span)", "5879", "2483", "3235", "11 597"],
                  ["C", "as B, joined length counted as speech time only", "4993", "2020", "2743", "9 756"],
                  ["D", "long answers cut into 5-s pieces, no carry-over", "6265", "2576", "3399", "12 240"],
                  ["<b>E (used)</b>", "<b>long answers cut into 5-s pieces, leftover carried to the next answer</b>", "<b>6845</b>", "<b>2780</b>",
                   "<b>3739</b>", f"<b>{seg['n_segments']:,}</b>".replace(",", " ")],
                  ["F", "total speech time ÷ 5 s", "9222", "3498", "4790", "17 510"]]),
        ("Paper [1]", [["Paper", "not fully described", "7255", "2548", "3583", "13 386"]])],
       widths=[1.3, 4.6, 0.8, 0.8, 0.8, 0.9])
P("<b>Rule E</b> gives the closest total and is used throughout:", BODY)
for i, t in enumerate(["Only the participant's speech is used; the interviewer is never included.",
                       "Answers that follow each other without the interviewer speaking in between form one group.",
                       "Inside a group, the speaking time of the answers is added up; silent gaps between answers are not counted.",
                       "Every time five seconds of speech is collected, a segment of exactly 5.0 s is cut.",
                       "A long answer gives several segments (12 s → 5 s + 5 s); short answers are joined (3 s + 4 s → one segment).",
                       "The remainder of an answer is carried over to the next answer of the same group.",
                       "When the interviewer speaks, any leftover shorter than 5 s is discarded.",
                       "Every segment inherits its participant's label."], 1):
    N(i, t)
P("No rule matches all three splits exactly (rule E is 0.94 / 1.09 / 1.04 × the paper's split sizes), so the authors' exact rule remains "
  "unknown; the rule was not tuned to force the paper's numbers. Participant 385 gave only very short answers and has no segment, so "
  "speaker experiments use 188 speakers.")

# ------------------------------------------------------------------ 6
P("6. Methodology", H1)
figure(HERE / "figures" / "pipeline_overall.png",
       "<b>Figure 1.</b> Implemented pipeline of Study A. Blue: components of the base and supporting papers; orange: our extensions; "
       "red: privacy evaluation.", width_frac=0.95)
P("6.1 Sine-wave synthesis", H2)
P("For each segment, the magnitude spectrogram is computed (16 kHz, 1024-point FFT, 50 ms window, 12.5 ms shift); F1–F3 are estimated "
  "with Praat (Burg LPC); each formant's amplitude is read from the spectrogram; formants are set to zero in unvoiced frames; one "
  "continuous-phase sinusoid is generated per formant; the sinusoids are summed and scaled by the loudness contour (Figure 2). Five "
  "representations are produced: sine-F1, sine-F2, sine-F3, sine-F1F2 and sine-F1F2F3. The voicing decision uses pYIN in the main runs "
  "and Harvest (the paper's tool) in a second pipeline.")
figure(HERE / "figures" / "sinewave_synthesis.png", "<b>Figure 2.</b> Sine-wave speech synthesis as implemented.", width_frac=0.95)
P("6.2 Models", H2)
P("As in [1] (Figure 3): a <b>speaker-embedding DNN</b> (256 → 3 × 128 ReLU → 2) on Resemblyzer d-vectors; an <b>FVTC dilated CNN</b> "
  "(four parallel 1-D convolutions with kernel 15 and dilations 1, 3, 7, 15, then two convolutions and two 32-unit layers) on the 9 × 101 "
  "FVTC matrix, with formants re-estimated on each representation; and a <b>combined network</b> that concatenates the 128- and "
  "32-dimensional branch outputs (160) before a two-class output. Speaker identification uses logistic regression and a DNN "
  "(128-64-128) on the embeddings, with 25 training and 15 test segments per speaker (matched and unmatched conditions).")
figure(HERE / "figures" / "base_paper_architecture.png", "<b>Figure 3.</b> Depression models and privacy tests of [1], as reimplemented.",
       width_frac=0.85)
P("6.3 Training and evaluation", H2)
P("Adam optimiser, learning rate 3 × 10<super>-5</super> (from [2]; [1] gives none), batch size 16, up to 200 epochs with early stopping "
  "(patience 50); the epoch is chosen on the dev set; five seeds (42–46). Besides F1(D), F1(C) and accuracy (as in [1]) we report the "
  "<b>unweighted average recall (UAR)</b> — the mean recall of the two classes — because it equals 0.50 for any trivial classifier: "
  "labelling every test segment non-depressed already gives 0.74 accuracy, and labelling every segment depressed gives F1(D) 0.41.")

# ------------------------------------------------------------------ 7
P("7. Results: Comparison with the Paper", H1)
P("All results are on the 47 test participants; depression results are means over five seeds at segment level. In every table our "
  "results form the upper block and the paper's the lower block.")
P("7.1 Speaker identification", H2)
P1 = {"speech": (1.29, 0.97, "–", "–"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
d = lambda v: v if isinstance(v, str) else f2(v)
g = lambda r, c, cl: f2(float(S1[(r, c, cl)]["ht"]))
gtable("<b>Table 3.</b> Speaker classification EER (%) under matched and unmatched train/test representations. Higher = more private.",
       [["Input Representation", "Matched", "", "Unmatched", ""], ["", "Logistic Regressor", "DNN", "Logistic Regressor", "DNN"]],
       [("Ours — paper protocol (Resemblyzer, pYIN)", [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]),
                                                         "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]),
        ("Ours — tuned classifiers, Harvest voicing", [[RL[r], g(r, "matched", "LR"), g(r, "matched", "DNN"), "–" if r == "speech" else g(r, "unmatched", "LR"),
                                                         "–" if r == "speech" else g(r, "unmatched", "DNN")] for r in REPS]),
        ("Paper [1]", [[RL[r], *[d(v) for v in P1[r]]] for r in REPS])],
       widths=[2.2, 1.6, 1.1, 1.6, 1.1], span_header=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 1))], width_frac=0.85)
P("<b>Reproduced.</b> Speech is identified easily, every sine-wave representation is much harder to identify, error grows as fewer "
  "formants are kept, and the unmatched attacker is close to chance (50 %). With standardised inputs, tuned classifiers and Harvest "
  f"voicing, sine-F1F2F3 reaches {g('sine_F1F2F3', 'matched', 'LR')} % against the paper's 8.05 %. The remaining differences (higher "
  "matched errors, F2 and F3 swapped) are explained by the different speaker encoder (Section 9).")
P("7.2 Depression detection", H2)
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
gtable("<b>Table 4.</b> Depression detection with speaker embeddings (Spk-Emb) and FVTC-Formants, segment level. UAR 0.50 = chance; "
       "the paper does not report UAR.",
       [["Input Represent", "Spk-Emb", "", "", "", "FVTC-Formants", "", "", ""], ["", "F1(D)", "F1(C)", "Acc.", "UAR", "F1(D)", "F1(C)", "Acc.", "UAR"]],
       [("Ours (test, 5 seeds)", [[RL[r]] + [s(r, m, k) for m in ("dnn", "cnn") for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in REPS]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P2[r][:3]], "–", *[f2(v) for v in P2[r][3:]], "–"] for r in REPS])],
       widths=[1.6] + [1] * 8, span_header=[((1, 0), (4, 0)), ((5, 0), (8, 0)), ((0, 0), (0, 1))])
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
R3 = ["speech", "sine_F1F2", "sine_F1F2F3"]
gtable("<b>Table 5.</b> Depression detection with speaker embeddings and FVTC-Formants combined, segment level.",
       [["Input Represent", "F1(D)", "F1(C)", "Acc.", "UAR"]],
       [("Ours (test, 5 seeds)", [[RL[r]] + [s(r, "combined", k) for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in R3]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P3[r]], "–"] for r in R3])], widths=[1.6, 1, 1, 1, 1], width_frac=0.6)
P(f"<b>Not reproduced.</b> Every configuration is close to chance (UAR {min(segU):.2f}–{max(segU):.2f}) and below the all-non-depressed "
  "accuracy of 0.74. On natural speech our results are far below the paper's (combined F1(D) 0.20 vs 0.42) and even below chance "
  "(UAR 0.42); single formants do not collapse to the paper's F1(D) = 0. The participant-level results (majority vote) lead to the same "
  "conclusion.")
P("7.3 Speech recognition", H2)
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
      "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
gtable("<b>Table 6.</b> ASR performance (Kaldi ASpIRE chain model). Sub., Ins., Del. refer to substitution, insertion and deletion errors.",
       [["Input Representation", "WER (%)", "Sub. (%)", "Ins. (%)", "Del. (%)"]],
       [("Ours (1500 complete training turns)", [[RL[r]] + [f2(wer["kaldi_aspire"][r][k]) for k in ("WER", "Sub", "Ins", "Del")] for r in REPS]),
        ("Paper [1] (7255 training segments)", [[RL[r], *[f2(v) for v in P4[r]]] for r in REPS])], widths=[2, 1, 1, 1, 1], width_frac=0.7)
P("<b>Reproduced.</b> Kaldi recognises natural speech with about 21 % error (paper 20.9 %) and almost nothing of any sine-wave "
  "representation (98–100 %). Turns were used instead of 5-s segments because DAIC-WOZ has no word timings, so the exact words of a "
  "segment are not known.")
P("7.4 The supporting paper's FVTC-CNN", H2)
P(f"In its own whole-interview setting (30 runs, dev set), the FVTC-CNN of [2] reproduces the published F1(D) as a number (formants "
  f"{fvm('fmt', 'dev', 'F1_D'):.2f} vs 0.46), but its UAR is at chance on dev ({fvm('fmt', 'dev', 'UAR'):.2f} vs 0.656) and test "
  f"({fvm('fmt', 'test', 'UAR'):.2f}): about half of the runs select a checkpoint that labels every speaker depressed, which already "
  "gives dev F1(D) 0.51.")

# ------------------------------------------------------------------ 8
P("8. Training Behaviour: Speaker Memorisation", H1)
figure(R / "main_paper/figures/curves/speech_dnn.png",
       "<b>Figure 4.</b> Training curves of the speaker-embedding DNN on natural speech (mean of five seeds; blue: training, orange: "
       "validation). Training loss falls to zero and training accuracy to 1.0, while validation loss rises from the first epoch.",
       width_frac=0.95, max_h=7.5 * cm)
P("Each training participant contributes about 64 segments that all carry the same label. The easiest way to fit the training data is "
  "therefore to recognise the 107 training voices and remember their labels — which does not transfer to new speakers. Figure 4 shows "
  "exactly this pattern. With sine-wave embeddings (less speaker information), training accuracy saturates at about 0.80 instead of 1.0, "
  "which also explains why natural speech is the <i>worst</i> input in Table 4, the reverse of the paper's ordering.")

# ------------------------------------------------------------------ 9
P("9. Why the Depression Results Differ from the Paper", H1)
for i, t in enumerate([
        "<b>Speaker memorisation</b> (Section 8): the models learn who is speaking rather than depression.",
        "<b>Speaker encoder not available.</b> The GE2E model of [1], trained on LibriSpeech and VoxCeleb, is not public; Resemblyzer, a "
        "public GE2E encoder, produces different embeddings.",
        "<b>Training details not reported.</b> [1] gives no optimiser, learning rate, number of epochs, model-selection rule, number of runs "
        "or evaluation level (segment or participant). A search over these settings on the dev set (Section 11) did not change the result.",
        "<b>Segmentation not fully specified</b> (Section 5): our test set has 3739 segments instead of 3583.",
        "<b>Voicing tool.</b> pYIN instead of Harvest; the Harvest pipeline gave the same depression results.",
        "<b>F1(D) can be inflated.</b> Labelling everyone depressed gives F1(D) 0.41 on our test segments; F1(D) alone does not show "
        "detection, which is why UAR is reported.",
        "<b>Inconsistency in [1].</b> For single formants the paper reports F1(C) = 0.82 together with accuracy 0.58, which is not "
        "possible for an all-non-depressed classifier on one test set (it would give accuracy of about 0.70).",
        "<b>Small evaluation sets.</b> 35 dev and 47 test speakers: one participant changes accuracy by about 2 %, and dev-selected "
        "settings often do not transfer to test."], 1):
    N(i, t)

# ------------------------------------------------------------------ 10
P("10. Extension: Self-Supervised Speech Models", H1)
P("Because the paper's features did not give a transferable depression signal, six pretrained models were evaluated as feature "
  "extractors: wav2vec 2.0, HuBERT, WavLM, XLS-R (self-supervised) and the encoders of Whisper and Parakeet (speech recognition). The "
  "models were kept frozen. For every 5-s segment, each layer's output was averaged over time; the best layer was chosen on the dev set "
  "with a logistic-regression probe; logistic regression (LR), a support vector machine (SVM), a random forest (RF) and a two-layer "
  "neural network (MLP) were trained; and the classifier best on dev was evaluated once on test (Figure 5).")
figure(HERE / "figures" / "ssl_pipeline.png", "<b>Figure 5.</b> Use of the self-supervised models.", width_frac=0.9)
MODELS = [("wav2vec2", "wav2vec 2.0"), ("hubert", "HuBERT"), ("wavlm", "WavLM"), ("xlsr", "XLS-R"), ("whisper", "Whisper"),
          ("parakeet", "Parakeet"), ("ge2e", "GE2E d-vector (paper's input)")]
rows, mat, prows, srows = [], [], [], []
for k, n in MODELS:
    c = J(R / f"ssl/metrics/clf_{k}_speech.json"); cl = c["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); sm = cl[b]["summary"]
    cs = J(R / f"ssl/metrics/clf_{k}_sine_F1F2F3.json")["classifiers"]
    bs = max(cs, key=lambda x: cs[x]["summary"]["dev_segment"]["UAR"]["mean"])
    rows.append([n, "–" if k == "ge2e" else str(c.get("best_layer")), b, f"{sm['test_segment']['UAR']['mean']:.3f}",
                 f"{sm['test_segment']['F1_D']['mean']:.2f}", f"{sm['test_segment']['AUC']['mean']:.3f}",
                 f"{sm['test_participant']['UAR']['mean']:.3f}", f"{cs[bs]['summary']['test_segment']['UAR']['mean']:.3f}"])
    mat.append([n] + [f"{cl[x]['summary']['test_segment']['UAR']['mean']:.3f}" if x in cl else "–" for x in ("LR", "SVM", "RF", "MLP")])
    v = spk[f"{k}|dep-layer"]
    prows.append([n, f"{v['speech']['matched_EER']:.1f}", f"{v['sine_F1F2F3']['matched_EER']:.1f}", f"{v['sine_F1F2F3']['unmatched_EER']:.1f}"])
gtable("<b>Table 7.</b> Depression detection with frozen SSL embeddings (test set; classifier chosen on dev). Last column: the same on "
       "sine-F1F2F3. UAR 0.50 = chance.",
       [["Model", "Layer", "Classifier", "UAR", "F1(D)", "AUC", "UAR (person)", "UAR on sine-F1F2F3"]], [(None, rows)],
       widths=[2.4, 0.8, 1, 0.9, 0.9, 0.9, 1.2, 1.4])
gtable("<b>Table 8.</b> Test UAR (segment level) of every model with every classifier.",
       [["Model", "LR", "SVM", "RF", "MLP"]], [(None, mat)], widths=[2.4, 1, 1, 1, 1], width_frac=0.65)
P(f"<b>WavLM is the best model</b>: with an MLP it reaches UAR {w['test_segment']['UAR']['mean']:.3f} per segment and "
  f"{w['test_participant']['UAR']['mean']:.3f} per participant (AUC {w['test_segment']['AUC']['mean']:.3f}), better than every model of "
  "[1] — but only about 0.05 above chance. The paper's GE2E embeddings are below chance with every classifier. Upper-middle layers work "
  "best (layer 10 of 12 for HuBERT, WavLM and Whisper). Combining models (feature- and decision-level fusion) did not help, and "
  f"fine-tuning WavLM end-to-end made it worse ({ft['test']['segment']['UAR']:.2f}) because it memorised the training speakers within "
  "one epoch. On sine-F1F2F3 every model falls back to about 0.50. A gender confound adds to the difficulty: in the training partition "
  "women are more often depressed than men, but not in the test partition, and every model is below chance on men.")

# ------------------------------------------------------------------ 11
P("11. Extension: Stronger Privacy Test and Follow-up Experiments", H1)
gtable("<b>Table 9.</b> Speaker identification EER (%) with each embedding. Matched: attacker trained on sine-wave speech; unmatched: "
       "attacker trained on natural speech.",
       [["Model", "Speech", "sine-F1F2F3 matched", "sine-F1F2F3 unmatched"]], [(None, prows)], widths=[2.4, 1, 1.5, 1.6], width_frac=0.7)
P("An attacker trained on natural speech is close to chance on sine-wave speech, as in [1]. An attacker who trains on sine-wave speech, "
  "however, identifies speakers well again (4.5–11 % EER with most SSL models; Parakeet 21 %), and Whisper still transcribes part of sine-F1F2F3 "
  f"(WER {wer['whisper_small']['sine_F1F2F3']['WER']:.1f} % against {wer['kaldi_aspire']['sine_F1F2F3']['WER']:.1f} % for Kaldi). "
  "Sine-wave speech therefore protects identity and content only against attackers who do not adapt to it.")
gtable("<b>Table 10.</b> Follow-up experiments on depression detection (test set; settings always chosen on dev).",
       [["Stage", "What was changed", "Result"]],
       [(None, [["1", "Harvest voicing (as in [1]) and tuned speaker classifiers",
                 f"speaker EER closer to [1] (sine-F1F2F3 {g('sine_F1F2F3', 'matched', 'LR')} % vs 8.05 %); depression unchanged"],
                ["2", "search of learning rate and class weights, selected by F1(D)",
                 f"UAR {s2[0]:.2f}–{s2[1]:.2f}; {s2[2]} of {s2[3]} runs label every segment depressed"],
                ["2b", "same search, selected by UAR", f"UAR {s2b[0]:.2f}–{s2b[1]:.2f}; all-depressed runs {s2[2]} → {s2b[2]}"],
                ["3", "speaker-invariant training: none / per-speaker normalisation / adversarial speaker loss",
                 f"mean UAR {K3['base']['segment_UAR']['mean']:.3f} / {K3['psn']['segment_UAR']['mean']:.3f} / "
                 f"{K3['adv']['segment_UAR']['mean']:.3f}; speaker-probe accuracy {probe('base'):.2f} / {probe('psn'):.2f} / {probe('adv'):.2f}"]])],
       widths=[0.6, 3.6, 4.6])
P("Stage 3 tested the memorisation explanation directly. Per-speaker normalisation removed speaker identity almost completely (a "
  "classifier trained to recognise the 35 dev speakers from the model's internal representation falls from 0.23 to 0.05 accuracy, "
  "chance 0.03), yet depression detection stayed at chance. Memorisation therefore explains why some models are <i>below</i> chance, but "
  "no speaker-independent depression signal appears once it is removed.")

# ------------------------------------------------------------------ 12
P("12. Engineering Work and Verification", H1)
gtable("<b>Table 11.</b> Main implementation challenges and how they were resolved.",
       [["Challenge", "Resolution"]],
       [(None, [["Segmentation rule not specified", "six rules implemented and counted; closest (E) adopted without tuning"],
                ["Voicing tool differs (pYIN vs Harvest)", "second complete Harvest pipeline (10 GB audio); found a 25 ms frame offset in the pYIN path"],
                ["Literal FVTC formula unlearnable (all correlations ≈ 1)", "CNN verified on a synthetic rule; centred correlation adopted and documented"],
                ["Bug in the first speaker EER (wrong normalisation)", "fixed; affected results discarded and re-run"],
                ["Sine-wave audio not stored by the first extraction (≈ 17 h)", "regenerated (≈ 12 GB) and shown identical (cosine similarity 1.000)"],
                ["8 GB GPU; Whisper and fine-tuning ran out of memory; Parakeet fp16 overflow", "per-layer pooling, gradient checkpointing, fp32 re-extraction"],
                ["No word timings for WER", "evaluation on 1500 complete answers"],
                ["Risk of errors over ≈ 2 000 training runs", "per-epoch logs; independent scripts recompute every metric; quoted numbers checked automatically"]])],
       widths=[3.3, 5.2])

# ------------------------------------------------------------------ 13
P("13. Discussion", H1)
P("Study A answers its research questions as follows. <b>RQ1</b>: yes — speaker identification error rises as fewer formants are kept "
  "and approaches chance for an attacker trained on natural speech. <b>RQ2</b>: no — on unseen speakers, depression detection from "
  "speech or sine-wave speech is at chance with the paper's features and models. <b>RQ3</b>: the dominant cause is that every "
  "representation encodes speaker identity much more strongly than depression, and segment-level training lets the models exploit "
  "it; unreported details and an unavailable encoder prevent an exact numerical reproduction. <b>RQ4</b>: SSL models, especially "
  "WavLM, carry a slightly stronger but still weak signal, and they leak identity even on sine-wave speech.")
P("These findings connect directly to the shared question of the project — the overlap between speaker-identity and "
  "depression-related information. Study A shows the overlap from the suppression side: removing speaker structure (by sine-wave "
  "synthesis or by normalisation) does not leave a usable depression signal in these features. This supports the methodological point "
  "shared with Study B: speaker-independent evaluation and careful control of speaker identity are essential to any claim of depression "
  "detection from speech.")

# ------------------------------------------------------------------ 14-16
P("14. Limitations", H1)
for t in ["A single official split with small dev and test sets (35 and 47 participants); no cross-validation over all 189 speakers.",
          "The authors' speaker encoder and exact segmentation are not available, and several training settings had to be assumed.",
          "One fine-tuning run and one checkpoint size per SSL model; no speech recogniser trained on sine-wave speech (adaptive ASR attacker).",
          "Per-speaker normalisation needs several segments of each test speaker and removes any speaker-level depression cue."]:
    Bu(t)
P("15. Future Work", H1)
for t in ["Participant-level modelling (one pooled sample per participant) to remove the incentive to memorise speakers.",
          "Speaker-independent cross-validation over all 189 participants, and evaluation on the larger E-DAIC corpus used in Study B.",
          "Adaptive attackers: speaker and speech recognisers trained on sine-wave speech.",
          "Applying Study A's speaker-identification analysis to Study B's ECAPA-TDNN embeddings, to compare identity leakage across both studies."]:
    Bu(t)
P("16. Conclusion", H1)
P("Study A reimplemented the sine-wave speech approach of Dumpala et al. on DAIC-WOZ in full, with a carefully reconstructed segmentation "
  "and independent verification of every result. The privacy results of the paper were reproduced for attackers trained on natural "
  "speech, but the depression results were not: under a speaker-independent evaluation, every model is close to chance. The main reasons "
  "are speaker memorisation, an unavailable speaker encoder and unreported training details. Self-supervised models, with WavLM best "
  f"(UAR {w['test_segment']['UAR']['mean']:.2f}), improve slightly but leave the depression signal weak, and sine-wave speech protects "
  "privacy only against non-adaptive attackers. The verified pipeline, the documented assumptions and the negative but explained results "
  "provide a reliable basis for the participant-level and cross-corpus work planned next.")

P("References", H1)
for i, t in enumerate([
        "S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte and S. Oore, \"Sine-wave speech and privacy-preserving depression detection,\" in Proc. Workshop on Speech, Music and Mind (SMM), 2021.",
        "Z. Huang, J. Epps and D. Joachim, \"Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,\" in Proc. ICASSP, 2020, pp. 6549–6553.",
        "J. Gratch et al., \"The distress analysis interview corpus of human and computer interviews,\" in Proc. LREC, 2014, pp. 3123–3128.",
        "L. Wan, Q. Wang, A. Papir and I. L. Moreno, \"Generalized end-to-end loss for speaker verification,\" in Proc. ICASSP, 2018, pp. 4879–4883.",
        "R. E. Remez, P. E. Rubin, D. B. Pisoni and T. D. Carrell, \"Speech perception without traditional speech cues,\" Science, vol. 212, 1981.",
        "J. R. Williamson et al., \"Vocal biomarkers of depression based on motor incoordination,\" in Proc. AVEC, 2013.",
        "N. Cummins et al., \"A review of depression and suicide risk assessment using speech analysis,\" Speech Communication, vol. 71, 2015.",
        "A. Ravi et al., \"A step towards preserving speakers' identity while detecting depression via speaker disentanglement,\" in Proc. INTERSPEECH, 2022.",
        "N. Tomashenko et al., \"Introducing the VoicePrivacy initiative,\" in Proc. INTERSPEECH, 2020.",
        "A. Baevski et al., \"wav2vec 2.0,\" NeurIPS 2020; W.-N. Hsu et al., \"HuBERT,\" IEEE/ACM TASLP 2021; S. Chen et al., \"WavLM,\" IEEE JSTSP 2022; "
        "A. Babu et al., \"XLS-R,\" INTERSPEECH 2022; A. Radford et al., \"Whisper,\" ICML 2023; D. Rekesh et al., \"Fast Conformer\" (Parakeet), ASRU 2023.",
        "Y. Ganin and V. Lempitsky, \"Unsupervised domain adaptation by backpropagation,\" in Proc. ICML, 2015.",
        "D. Povey et al., \"The Kaldi speech recognition toolkit,\" in Proc. IEEE ASRU, 2011; M. Morise, \"Harvest,\" in Proc. INTERSPEECH, 2017."], 1):
    story.append(Paragraph(t, REF, bulletText=f"[{i}]"))


def deco(c, doc):
    c.saveState()
    c.setFont("TR-I", 8); c.setFillColor(colors.HexColor("#666666"))
    c.drawRightString(PW - MARG, PH - 1.15 * cm, "Speaker identity and depression-related information in speech — Study A")
    c.setFont("TR", 9); c.setFillColor(colors.black)
    c.drawCentredString(PW / 2, 1.1 * cm, str(doc.page))
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARG, rightMargin=MARG, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                  title="Speech, Identity, and Depression — Study A, End-Semester Report", author="Komal Singh").build(
    story, onFirstPage=deco, onLaterPages=deco)
print("wrote", OUT)
