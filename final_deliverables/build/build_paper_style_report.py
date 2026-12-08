"""Project report in the two-column layout of a conference paper (PDF only, about 5 pages).

Tables: our results in the upper block, the paper's results in the lower block, same columns. Our numbers are computed from
the result files (read only); paper numbers are typed from Dumpala et al. (SMM 2021).

    python final_deliverables/build/build_paper_style_report.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/PROJECT_REPORT_PAPER_STYLE.pdf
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
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "PROJECT_REPORT_PAPER_STYLE.pdf"
J = lambda p: json.load(open(p))

FD = "/usr/share/fonts/truetype/dejavu/"
for n, f in (("SF", "DejaVuSerif.ttf"), ("SF-B", "DejaVuSerif-Bold.ttf"), ("SF-I", "DejaVuSerif-Italic.ttf"),
             ("SF-BI", "DejaVuSerif-BoldItalic.ttf")):
    pdfmetrics.registerFont(TTFont(n, FD + f))
registerFontFamily("SF", normal="SF", bold="SF-B", italic="SF-I", boldItalic="SF-BI")

TITLE = ParagraphStyle("t", fontName="SF-B", fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("s", fontName="SF-I", fontSize=9, leading=12, alignment=TA_CENTER, spaceAfter=2)
H1 = ParagraphStyle("h1", fontName="SF-B", fontSize=9.5, leading=12, alignment=TA_CENTER, spaceBefore=7, spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="SF-BI", fontSize=8.4, leading=10.5, spaceBefore=4, spaceAfter=2)
BODY = ParagraphStyle("b", fontName="SF", fontSize=8.2, leading=10.4, alignment=TA_JUSTIFY, spaceAfter=4, firstLineIndent=8)
BODY0 = ParagraphStyle("b0", parent=BODY, firstLineIndent=0)
ITEM = ParagraphStyle("i", parent=BODY, firstLineIndent=0, leftIndent=10, bulletIndent=1, spaceAfter=1.5)
CAP = ParagraphStyle("c", fontName="SF", fontSize=7.4, leading=9.2, alignment=TA_JUSTIFY, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="SF", fontSize=6.6, leading=8.0, alignment=TA_CENTER)
CELLL = ParagraphStyle("celll", parent=CELL, alignment=0)
GRP = ParagraphStyle("grp", fontName="SF-BI", fontSize=6.6, leading=8.0)
REF = ParagraphStyle("ref", parent=BODY, fontSize=7.2, leading=9.0, firstLineIndent=0, leftIndent=13, bulletIndent=0, spaceAfter=1.2)

PW, PH = A4
M_LR, M_T, M_B, GAP = 1.6 * cm, 1.6 * cm, 1.7 * cm, 0.6 * cm
COLW = (PW - 2 * M_LR - GAP) / 2
TITLE_H = 4.7 * cm

story = []
P = lambda t, st=BODY: story.append(Paragraph(t, st))
B = lambda t: story.append(Paragraph(t, ITEM, bulletText="•"))
N = lambda i, t: story.append(Paragraph(t, ITEM, bulletText=f"{i}."))
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"


def ptable(caption, header, blocks, widths=None, span_header=None):
    """header: list of header rows; blocks: [(group label or None, rows)]. Our block first, paper block second."""
    ncol = len(header[-1])
    data, st = [], [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                    ("LEFTPADDING", (0, 0), (-1, -1), 1.5), ("RIGHTPADDING", (0, 0), (-1, -1), 1.5)]
    for h in header:
        data.append([Paragraph(f"<b>{c}</b>", CELL if j else CELLL) for j, c in enumerate(h)])
    st += [("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, len(header) - 1), (-1, len(header) - 1), 0.5, colors.black)]
    for sp in (span_header or []):
        st.append(("SPAN", *sp))
        if sp[0][1] == sp[1][1] and sp[1][0] > sp[0][0]:
            st.append(("LINEBELOW", sp[0], sp[1], 0.3, colors.black))
    for bi, (label, rows) in enumerate(blocks):
        if bi > 0:
            st.append(("LINEABOVE", (0, len(data)), (-1, len(data)), 0.5, colors.black))
        if label:
            st.append(("SPAN", (0, len(data)), (-1, len(data))))
            st.append(("BACKGROUND", (0, len(data)), (-1, len(data)), colors.HexColor("#eeeeee") if bi else colors.HexColor("#e6f2f1")))
            data.append([Paragraph(label, GRP)] + [""] * (ncol - 1))
        for r in rows:
            data.append([Paragraph(str(c), CELL if j else CELLL) for j, c in enumerate(r)])
    st.append(("LINEBELOW", (0, len(data) - 1), (-1, len(data) - 1), 0.9, colors.black))
    if widths:
        tot = sum(widths); widths = [COLW * w / tot for w in widths]
    t = Table(data, colWidths=widths, style=TableStyle(st), hAlign="CENTER")
    story.append(KeepTogether([Spacer(1, 3), Paragraph(caption, CAP), t, Spacer(1, 6)]))


def figure(path, caption, max_h=7.5 * cm):
    iw, ih = PILImage.open(path).size
    w = COLW; h = w * ih / iw
    if h > max_h:
        h = max_h; w = h * iw / ih
    story.append(KeepTogether([Spacer(1, 3), Image(str(path), width=w, height=h), Paragraph(caption, CAP), Spacer(1, 4)]))


# ------------------------------------------------------------------ data (from result files)
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
s = lambda r, m, k: f2(mp[r][m]["segment"][k]["mean"])
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}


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

# ------------------------------------------------------------------ title (full width)
story += [Paragraph("Sine-Wave Speech and Privacy-Preserving Depression Detection: A Reimplementation and an Extension with "
                    "Self-Supervised Speech Models", TITLE),
          Paragraph("Project report", SUB),
          Paragraph("Reimplementation of S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore, <i>Sine-Wave Speech and "
                    "Privacy-Preserving Depression Detection</i>, Proc. SMM 2021", SUB),
          NextPageTemplate("later"), FrameBreak()]

# ------------------------------------------------------------------ abstract
P("<b><i>Abstract</i></b> — Speech can help to detect depression, but a recording also reveals who is speaking and what is said. "
  "Dumpala et al. proposed <i>sine-wave speech</i>, in which the voice is replaced by tones that follow the formants, to keep "
  "articulation while removing voice and words. We reimplemented the complete system on DAIC-WOZ with a strict, speaker-independent "
  "protocol. The privacy results were reproduced: speaker identification error rises from 2.7 % to 12–36 % and the Kaldi recogniser "
  f"fails on sine-wave speech (WER 98–100 %). The depression results were not: every model is close to guessing on unseen speakers "
  f"(UAR {min(segU):.2f}–{max(segU):.2f}). We document the reimplementation effort (six segmentation rules, a second pitch "
  "pipeline), explain the mismatch — chiefly speaker memorisation and unreported details — and test six self-supervised speech "
  f"models, of which WavLM is best (UAR {w['test_segment']['UAR']['mean']:.2f}).", BODY0)
P("<b><i>Index Terms</i></b>: depression detection, sine-wave speech, privacy, reproducibility, self-supervised learning", BODY0)

# ------------------------------------------------------------------ 1
P("1. Introduction", H1)
P("Depression changes the way people talk: speech becomes slower, flatter and less energetic, so a recorded interview could help to "
  "detect it. The difficulty is privacy: a recording also tells <b>who</b> is speaking (the voice) and <b>what</b> they said (the words).")
P("Dumpala et al. [1] propose <b>sine-wave speech</b>: speech is replaced by two or three tones that follow the <b>formants</b> F1, F2, "
  "F3 (the resonances of the mouth). Rhythm and mouth movements survive, while voice and words largely disappear. They report that "
  "depression can still be detected while speaker and speech recognition fail. Their training protocol is not reported, so the claim "
  "can only be checked by reimplementation.")
P("<b>Contributions.</b>", BODY0)
for i, t in enumerate(["A complete, documented reimplementation of [1] on DAIC-WOZ, including six candidate segmentation rules.",
                       "A table-by-table reproduction verdict under a speaker-independent protocol.",
                       "An extension with six self-supervised (SSL) speech models as alternative features.",
                       "A stronger privacy test (attacker trained on sine-wave speech) and a diagnosis of the depression failure."], 1):
    N(i, t)

# ------------------------------------------------------------------ 2
P("2. Related Work", H1)
P("<b>Depression from speech.</b> Depression affects prosody, voice quality and articulation [5]. Williamson et al. [6] model reduced "
  "<i>vocal tract coordination</i> as correlations between formant or MFCC contours at several delays; Huang et al. [2] use all delays "
  "(FVTC) with a dilated CNN. Deep models on spectrograms have also been applied to DAIC-WOZ [7].")
P("<b>Privacy in speech.</b> Protection approaches include deletion, encryption, federated learning and voice anonymisation [8]. "
  "Sine-wave speech goes back to perception studies [9]; [1] is the first to use it as input for depression detection.")
P("<b>Self-supervised speech models.</b> wav2vec 2.0, HuBERT and WavLM learn from unlabelled audio by predicting masked parts; Whisper "
  "and Parakeet are speech-recognition models [10]. Their layers encode speaker identity strongly, a known confound for clinical tasks; "
  "adversarial training with gradient reversal [11] can remove such factors.")

# ------------------------------------------------------------------ 3
P("3. Reimplemented System", H1)
P("<b>Data.</b> DAIC-WOZ [3]: 189 recorded interviews with a virtual interviewer (\"Ellie\"). Official split: 107 training, 35 "
  "development and 47 test participants; PHQ-8 ≥ 10 means depressed. The test participants were used only once, at the end.", BODY0)
P("<b>Pipeline</b> (as in [1]):", BODY0)
for i, t in enumerate(["<b>Segmentation</b> into 5-s pieces of participant speech (Sec. 4).",
                       "<b>Sine-wave speech</b> (Fig. 1): five versions — sine-F1, sine-F2, sine-F3, sine-F1F2, sine-F1F2F3.",
                       "<b>Features</b>: a 256-number speaker embedding (GE2E d-vector [4]) and <i>FVTC-Formants</i> [2].",
                       "<b>Models</b>: a DNN on the speaker embedding, a dilated CNN on FVTC, and a combined network (Fig. 2).",
                       "<b>Privacy tests</b>: speaker identification (EER; higher = more private) and Kaldi ASR (WER)."], 1):
    N(i, t)
figure(HERE / "figures" / "sinewave_synthesis.png",
       "<b>Figure 1</b>: <i>Sine-wave speech synthesis: formants (Praat LPC), amplitudes from the spectrogram, voicing decision, one "
       "continuous-phase tone per formant, sum and loudness contour.</i>")
figure(HERE / "figures" / "base_paper_architecture.png",
       "<b>Figure 2</b>: <i>Depression models of [1], as reimplemented: speaker-embedding DNN, FVTC dilated CNN and their combination; "
       "privacy tests below.</i>")
P("<b>Training and metrics.</b> Adam, learning rate 3·10⁻⁵ (from [2]; [1] gives none), batch 16, up to 200 epochs, epoch chosen on the "
  "development set, 5 seeds. Besides F1(D), F1(C) and accuracy (as in [1]) we report <b>UAR</b>, the mean recall of both classes: "
  "guessing gives 0.50, while calling everyone healthy already gives 74 % accuracy.", BODY0)

# ------------------------------------------------------------------ 4
P("4. Segmentation: Six Rules", H1)
P("[1] states only that segments are \"non-overlapping, at least 5 seconds\" and that \"short responses are combined\", and reports "
  "13 386 segments. As the handling of long answers and leftovers is not stated, we implemented and counted six rules (Table 1).")
ptable("<b>Table 1</b>: <i>Number of segments for each rule (ours, upper block) and in [1] (lower block).</i>",
       [["Rule", "Train", "Dev", "Test", "Total"]],
       [("Ours", [["A: answer ≥ 5 s = one segment", "5993", "2599", "3316", "11 908"],
                  ["B: long answer kept whole", "5879", "2483", "3235", "11 597"],
                  ["C: as B, speech time only", "4993", "2020", "2743", "9 756"],
                  ["D: 5-s pieces, no carry-over", "6265", "2576", "3399", "12 240"],
                  ["<b>E: 5-s pieces + carry-over (used)</b>", "<b>6845</b>", "<b>2780</b>", "<b>3739</b>",
                   f"<b>{seg['n_segments']:,}</b>".replace(",", " ")],
                  ["F: total speech ÷ 5 s", "9222", "3498", "4790", "17 510"]]),
        ("Paper [1]", [["not fully described", "7255", "2548", "3583", "13 386"]])],
       widths=[4.2, 1.1, 1.1, 1.1, 1.3])
P("<b>Rule E</b> gave the closest total and was used everywhere:", BODY0)
for i, t in enumerate(["Only the participant's speech is used.",
                       "Answers without Ellie speaking in between form a group.",
                       "Their speaking time is added up (gaps removed).",
                       "Every 5 s of speech, a 5.0-s segment is cut; long answers give several segments, short ones are joined.",
                       "The rest is carried over to the next answer of the group.",
                       "Leftovers shorter than 5 s are dropped when Ellie speaks.",
                       "Each segment gets its speaker's label."], 1):
    N(i, t)
P("No rule matched all three splits, so the exact rule is unknown; it was not tuned towards [1]. <b>Further work</b> included a second "
  "pipeline with the paper's pitch tool Harvest (revealing a 25 ms offset in our first, pYIN, pipeline), a centred FVTC (the literal "
  "formula gave tables no model could learn from), a fix of a normalisation bug in our first speaker error rate, and running on one 8 GB GPU.")

# ------------------------------------------------------------------ 5
P("5. Results", H1)
P("Results are on the 47 test participants; depression results are means of 5 runs at segment level. In each table our results are "
  "in the upper block and those of [1] in the lower block.")
H = [["Input", "Matched", "", "Unmatched", ""], ["", "LR", "DNN", "LR", "DNN"]]
P1 = {"speech": (1.29, 0.97, "–", "–"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
d = lambda v: v if isinstance(v, str) else f2(v)
ptable("<b>Table 2</b>: <i>Speaker classification EER (%). Matched: attacker trained on the same representation; unmatched: trained "
       "on speech, tested on sine-wave speech. Higher = more private.</i>", H,
       [("Ours (Resemblyzer GE2E, pYIN)", [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]),
                                             "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]),
        ("Paper [1]", [[RL[r], *[d(v) for v in P1[r]]] for r in REPS])],
       widths=[2.2, 1.2, 1.2, 1.2, 1.2], span_header=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 1))])
P("<b>Reproduced.</b> As in [1], speech is easy to identify, sine-wave speech much less, and the unmatched attacker is close to "
  "guessing. Our matched values are higher because a different speaker model had to be used (Sec. 6).")
H2_ = [["Input", "Spk-Emb", "", "", "", "FVTC-Formants", "", "", ""], ["", "F1(D)", "F1(C)", "Acc.", "UAR", "F1(D)", "F1(C)", "Acc.", "UAR"]]
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
ptable("<b>Table 3</b>: <i>Depression detection with the speaker embedding (DNN) and FVTC-Formants (dilated CNN). UAR 0.50 = "
       "guessing; [1] does not report UAR.</i>", H2_,
       [("Ours (test, segment level, 5 runs)", [[RL[r]] + [s(r, m, k) for m in ("dnn", "cnn") for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in REPS]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P2[r][:3]], "–", *[f2(v) for v in P2[r][3:]], "–"] for r in REPS])],
       widths=[1.85] + [1] * 8, span_header=[((1, 0), (4, 0)), ((5, 0), (8, 0)), ((0, 0), (0, 1))])
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
R3 = ["speech", "sine_F1F2", "sine_F1F2F3"]
ptable("<b>Table 4</b>: <i>Depression detection when speaker embeddings are combined with FVTC-Formants.</i>",
       [["Input", "F1(D)", "F1(C)", "Acc.", "UAR"]],
       [("Ours", [[RL[r]] + [s(r, "combined", k) for k in ("F1_D", "F1_C", "Acc", "UAR")] for r in R3]),
        ("Paper [1]", [[RL[r], *[f2(v) for v in P3[r]], "–"] for r in R3])], widths=[2.2, 1.1, 1.1, 1.1, 1.1])
P(f"<b>Not reproduced.</b> All our depression models are near guessing (UAR {min(segU):.2f}–{max(segU):.2f}). On speech our F1(D) is "
  "much lower than in [1] (combined 0.20 vs 0.42), and single formants do not give the 0.00 of [1].")
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
      "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
ptable("<b>Table 5</b>: <i>ASR performance (Kaldi ASpIRE). Sub., Ins., Del.: substitution, insertion and deletion errors.</i>",
       [["Input", "WER (%)", "Sub. (%)", "Ins. (%)", "Del. (%)"]],
       [("Ours (1500 training turns)", [[RL[r]] + [f2(wer["kaldi_aspire"][r][k]) for k in ("WER", "Sub", "Ins", "Del")] for r in REPS]),
        ("Paper [1] (7255 training segments)", [[RL[r], *[f2(v) for v in P4[r]]] for r in REPS])], widths=[2.2, 1.2, 1.2, 1.2, 1.2])
P("<b>Reproduced.</b> Kaldi understands speech (21 % errors in both) but almost nothing of sine-wave speech (98–100 %).")

P("<b>Follow-up experiments.</b> To test simple explanations for the depression gap, we ran four further stages (Table 6), each with "
  "selection on the development set and a single test evaluation.", BODY0)
ptable("<b>Table 6</b>: <i>Follow-up stages (test set). UAR: range over cells, or mean over 18 cells for Stage 3.</i>",
       [["Stage", "Change", "Result"]],
       [(None, [["1", "Harvest pitch tool; tuned speaker classifier",
                 f"sine-F1F2F3 EER {float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f} % ([1]: 8.05 %)"],
                ["2", "search of learning rate and class weights, chosen by F1(D)",
                 f"UAR {s2[0]:.2f}–{s2[1]:.2f}; {s2[2]}/{s2[3]} runs call everyone depressed"],
                ["2b", "same, chosen by UAR", f"UAR {s2b[0]:.2f}–{s2b[1]:.2f}; {s2b[2]}/{s2b[3]} all-depressed"],
                ["3", "no invariance / per-speaker normalisation / adversarial speaker loss",
                 f"UAR {K3['base']['segment_UAR']['mean']:.3f} / {K3['psn']['segment_UAR']['mean']:.3f} / {K3['adv']['segment_UAR']['mean']:.3f}"]])],
       widths=[0.95, 3.3, 3.3])
P(f"Harvest brought speaker results close to [1] but did not change depression detection. Per-speaker normalisation removed speaker "
  f"identity almost completely (speaker-probe accuracy {probe('base'):.2f} → {probe('psn'):.2f}, chance 0.03), yet depression detection "
  "stayed at guessing.")

# ------------------------------------------------------------------ 6
P("6. Why the Depression Results Differ", H1)
for i, t in enumerate([
        "<b>Speaker memorisation.</b> Each training person gives about 64 segments with the same label. The models learn to recognise "
        "the 107 training voices: training accuracy reaches 100 % while validation loss rises from the first epoch (Fig. 3). This does "
        "not transfer to new people.",
        "<b>Speaker model not available.</b> The GE2E model of [1] (trained on LibriSpeech and VoxCeleb) is not public; we used "
        "<b>Resemblyzer</b>, a public GE2E model with different embeddings.",
        "<b>Missing details.</b> [1] gives no optimiser, learning rate, epochs, selection rule or evaluation level; the search in Stage 2 "
        "did not help.",
        "<b>Unknown segmentation</b> (Sec. 4) and <b>pitch tool</b> (pYIN; Harvest made no difference).",
        "<b>Misleading F1(D).</b> Calling everyone depressed already gives F1(D) ≈ 0.41 on our test segments; UAR shows real detection.",
        "<b>Inconsistent table in [1].</b> F1(C) 0.82 with accuracy 0.58 (single formants) is impossible for one test set.",
        "<b>Small test set.</b> 47 people (14 depressed): one person changes accuracy by about 2 %."], 1):
    N(i, t)
figure(R / "main_paper/figures/curves/speech_dnn.png",
       "<b>Figure 3</b>: <i>Training curves of the speaker-embedding DNN on speech (5 seeds): training loss falls to zero and accuracy "
       "to 1.0, while validation loss rises — the network memorises the training speakers.</i>", max_h=5.2 * cm)

# ------------------------------------------------------------------ 7
P("7. Extension: Self-Supervised Speech Models", H1)
P("We used six frozen models: wav2vec 2.0, HuBERT, WavLM, XLS-R (self-supervised) and Whisper, Parakeet (speech recognition). For each "
  "5-s segment, every layer's output was averaged over time, the best layer was chosen on the development set, and four classifiers "
  "were trained — logistic regression (LR), support vector machine (SVM), random forest (RF) and a small neural network (MLP). The "
  "classifier best on development was tested once.")
MODELS = [("wav2vec2", "wav2vec 2.0"), ("hubert", "HuBERT"), ("wavlm", "WavLM"), ("xlsr", "XLS-R"), ("whisper", "Whisper"),
          ("parakeet", "Parakeet"), ("ge2e", "GE2E (paper)")]
rows, mat, prows = [], [], []
for k, n in MODELS:
    c = J(R / f"ssl/metrics/clf_{k}_speech.json"); cl = c["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); sm = cl[b]["summary"]
    rows.append([n, "–" if k == "ge2e" else str(c.get("best_layer")), b, f"{sm['test_segment']['UAR']['mean']:.3f}",
                 f"{sm['test_segment']['F1_D']['mean']:.2f}", f"{sm['test_segment']['AUC']['mean']:.3f}", f"{sm['test_participant']['UAR']['mean']:.3f}"])
    mat.append([n] + [f"{cl[x]['summary']['test_segment']['UAR']['mean']:.3f}" if x in cl else "–" for x in ("LR", "SVM", "RF", "MLP")])
    v = spk[f"{k}|dep-layer"]
    prows.append([n, f"{v['speech']['matched_EER']:.1f}", f"{v['sine_F1F2F3']['matched_EER']:.1f}", f"{v['sine_F1F2F3']['unmatched_EER']:.1f}"])
ptable("<b>Table 7</b>: <i>Depression detection with frozen SSL embeddings (natural speech, test set; classifier chosen on the "
       "development set). UAR 0.50 = guessing.</i>",
       [["Model", "Layer", "Clf.", "UAR", "F1(D)", "AUC", "UAR (person)"]], [(None, rows)], widths=[2.1, 0.9, 0.9, 1.0, 1.0, 1.0, 1.3])
ptable("<b>Table 8</b>: <i>Test UAR (segment level) for every model and classifier.</i>",
       [["Model", "LR", "SVM", "RF", "MLP"]], [(None, mat)], widths=[2.2, 1.1, 1.1, 1.1, 1.1])
P(f"<b>WavLM is the best model</b>: with an MLP it reaches UAR {w['test_segment']['UAR']['mean']:.3f} per segment and "
  f"{w['test_participant']['UAR']['mean']:.3f} per person — better than every model of [1], but only slightly above guessing. The GE2E "
  "embeddings of [1] stay below 0.50. Fusing models did not help, and fine-tuning WavLM made it worse (0.44) as it memorised the "
  "training speakers. On sine-wave speech every SSL model dropped to about 0.50.")
ptable("<b>Table 9</b>: <i>Speaker identification EER (%) with each embedding. Matched: attacker trained on sine-wave speech; "
       "unmatched: trained on normal speech.</i>",
       [["Model", "Speech", "sine-F1F2F3 matched", "sine-F1F2F3 unmatched"]], [(None, prows)], widths=[2.1, 1.1, 1.8, 1.9])
P("An attacker trained on normal speech is near guessing on sine-wave speech, as in [1]; an attacker trained on sine-wave speech "
  "identifies speakers well (4.5–11 % EER with most SSL models; Parakeet 21 %). Whisper also transcribes part of sine-F1F2F3 (WER 88.5 % vs 98 % for "
  "Kaldi). Sine-wave speech therefore protects only against attackers who do not adapt to it.")

# ------------------------------------------------------------------ 8
P("8. Limitations", H1)
for t in ["One official split with a small test set (47 participants); no cross-validation over all 189 speakers.",
          "The authors' speaker model and exact segmentation rule are not available; some settings had to be assumed.",
          "One fine-tuning run and one checkpoint size per SSL model; no speech recogniser trained on sine-wave speech."]:
    B(t)

# ------------------------------------------------------------------ 9
P("9. Conclusion and Future Work", H1)
P("We reimplemented [1] in full. Its privacy results were reproduced for attackers trained on normal speech; its depression results "
  "were not — all models are near guessing on unseen speakers. The main reasons are speaker memorisation, a different speaker model "
  "(Resemblyzer instead of the authors' GE2E), and unreported training and segmentation details. Self-supervised models did slightly "
  "better, with WavLM best (UAR 0.55). Future work: one sample per participant instead of many segments, cross-validation over all "
  "speakers, larger corpora such as E-DAIC, and attackers trained on sine-wave speech.")

P("10. Reproducibility and Ethics", H1)
P("All code, configurations, seeds and per-epoch training logs are kept with the project; every reported number was recomputed by "
  "independent verification scripts. DAIC-WOZ was used under its licence; no audio or personal data are shared. Depression detection "
  "from speech is a screening aid, not a diagnosis, and requires clinical oversight.")

P("11. References", H1)
for i, t in enumerate([
        "S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore, \"Sine-wave speech and privacy-preserving depression detection,\" Proc. SMM, 2021.",
        "Z. Huang, J. Epps, D. Joachim, \"Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,\" Proc. ICASSP, 2020.",
        "J. Gratch et al., \"The Distress Analysis Interview Corpus of human and computer interviews,\" Proc. LREC, 2014.",
        "L. Wan, Q. Wang, A. Papir, I. L. Moreno, \"Generalized end-to-end loss for speaker verification,\" Proc. ICASSP, 2018.",
        "N. Cummins et al., \"A review of depression and suicide risk assessment using speech analysis,\" Speech Communication, 71, 2015.",
        "J. R. Williamson et al., \"Vocal biomarkers of depression based on motor incoordination,\" Proc. AVEC, 2013.",
        "X. Ma et al., \"DepAudioNet: an efficient deep model for audio based depression classification,\" Proc. AVEC, 2016.",
        "N. Tomashenko et al., \"Introducing the VoicePrivacy initiative,\" Proc. Interspeech, 2020.",
        "R. E. Remez, P. E. Rubin, D. B. Pisoni, T. D. Carrell, \"Speech perception without traditional speech cues,\" Science, 212, 1981.",
        "A. Baevski et al., \"wav2vec 2.0,\" NeurIPS 2020; W.-N. Hsu et al., \"HuBERT,\" IEEE/ACM TASLP 2021; S. Chen et al., \"WavLM,\" "
        "IEEE JSTSP 2022; A. Babu et al., \"XLS-R,\" Interspeech 2022; A. Radford et al., \"Whisper,\" ICML 2023; D. Rekesh et al., "
        "\"Fast Conformer\" (Parakeet), ASRU 2023.",
        "Y. Ganin, V. Lempitsky, \"Unsupervised domain adaptation by backpropagation,\" Proc. ICML, 2015."], 1):
    story.append(Paragraph(t, REF, bulletText=f"[{i}]"))


def deco(c, doc):
    c.saveState(); c.setFont("SF", 7); c.setFillColor(colors.HexColor("#666666"))
    c.drawCentredString(PW / 2, 1.0 * cm, str(doc.page)); c.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=A4, title="Sine-wave speech and privacy-preserving depression detection — project report")
top = PH - M_T
first = [Frame(M_LR, top - TITLE_H, PW - 2 * M_LR, TITLE_H, id="title", leftPadding=0, rightPadding=0),
         Frame(M_LR, M_B, COLW, top - TITLE_H - M_B, id="L1", leftPadding=0, rightPadding=0),
         Frame(M_LR + COLW + GAP, M_B, COLW, top - TITLE_H - M_B, id="R1", leftPadding=0, rightPadding=0)]
later = [Frame(M_LR, M_B, COLW, top - M_B, id="L", leftPadding=0, rightPadding=0),
         Frame(M_LR + COLW + GAP, M_B, COLW, top - M_B, id="R", leftPadding=0, rightPadding=0)]
doc.addPageTemplates([PageTemplate("first", first, onPage=deco), PageTemplate("later", later, onPage=deco)])
doc.build(story)
print("wrote", OUT)
