"""Combined end-semester BTP report (Study A + Study B), structured like the combined mid-semester report.

* Study A text and numbers: as in build_endsem_short.py (our numbers computed from the result files, read only).
* Study B text, tables and Figure 1: taken from Isha Singh's Study B end-semester report (Google Doc, November 2026),
  only renumbered (sections, tables, references) and with missing citation markers filled in.
* Shared sections (abstract, introduction, background, research questions, integrated discussion, limitations,
  future work, conclusion) are written for the combined report and use only numbers stated in the two study reports.

    python final_deliverables/build/build_endsem_combined.py
    -> final_deliverables/BTP_End_Sem_Report_Combined.pdf  and  .docx (editable, via LibreOffice)
"""
from __future__ import annotations

import csv
import glob
import html as H
import json
import re
import shutil
import subprocess
import tempfile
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
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path("/home/lokesh/DAIC-WOZ-Depression")
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "BTP_End_Sem_Report_Combined.pdf"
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
PART = ParagraphStyle("part", fontName="TR-B", fontSize=12.5, leading=15, alignment=TA_CENTER, spaceBefore=10, spaceAfter=4,
                      keepWithNext=1, textColor=colors.HexColor("#1f3864"))
H1 = ParagraphStyle("h1", fontName="TR-B", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="TR-B", fontSize=10.3, leading=12.5, spaceBefore=4, spaceAfter=2, keepWithNext=1)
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
story: list = []   # reportlab flowables (PDF)
HT: list = []      # the same content as HTML (-> DOCX)


def _html_text(t: str) -> str:  # reportlab mini-markup is already HTML-like
    return t


def P(t, st=BODY):
    story.append(Paragraph(t, st))
    tag = {"h1": "h1", "h2": "h2", "part": "h1", "t": "h1", "st": "h2"}.get(st.name, "p")
    style = ' style="text-align:center"' if st.alignment == TA_CENTER else ""
    HT.append(f"<{tag}{style}>{_html_text(t)}</{tag}>")


def Bu(t):
    story.append(Paragraph(t, ITEM, bulletText="•")); HT.append(f"<ul><li>{t}</li></ul>")


def N(i, t):
    story.append(Paragraph(t, ITEM, bulletText=f"{i}.")); HT.append(f'<p style="margin-left:18pt">{i}. {t}</p>')


def _take_heading():
    if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h1", "h2"):
        return [story.pop()]
    return []


def gtable(caption, header, blocks, widths, span_header=None, width_frac=1.0):
    """Grid table like the mid-semester report (span_header: list of ((c0, r0), (c1, r1)) cell spans in the header)."""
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
    # ---- HTML version (header spans -> colspan/rowspan)
    hidden, attrs = set(), {}
    for (c0, r0), (c1, r1) in (span_header or []):
        attrs[(r0, c0)] = (c1 - c0 + 1, r1 - r0 + 1)
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                if (rr, cc) != (r0, c0):
                    hidden.add((rr, cc))
    rows_html = []
    for ri, h in enumerate(header):
        cells = []
        for ci, c in enumerate(h):
            if (ri, ci) in hidden:
                continue
            cs, rs = attrs.get((ri, ci), (1, 1))
            cells.append(f'<th colspan="{cs}" rowspan="{rs}" style="background:#d9e2f3;border:1px solid #555"><p style="margin:0;font-size:8.5pt">{c}</p></th>')
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    for bi, (label, rows) in enumerate(blocks):
        if label:
            rows_html.append(f'<tr><td colspan="{ncol}" style="border:1px solid #555;background:#eef5ee"><p style="margin:0;font-size:8.5pt"><b><i>{label}</i></b></p></td></tr>')
        for r in rows:
            rows_html.append("<tr>" + "".join(f'<td style="border:1px solid #555;text-align:{"left" if j == 0 else "center"}"><p style="margin:0;font-size:8.5pt">{c}</p></td>'
                                              for j, c in enumerate(r)) + "</tr>")
    HT.append(f'<p style="font-size:9pt">{caption}</p><table width="{int(100 * width_frac)}%" align="center" '
              'style="border-collapse:collapse;font-size:8.5pt" cellpadding="1" cellspacing="0">'
              + "".join(rows_html) + "</table><p></p>")


def figure(path, caption, width_frac=1.0):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    w = TW * width_frac; h = ih * w / iw
    story.append(KeepTogether(_take_heading() + [Spacer(1, 3), Image(str(path), width=w, height=h), Paragraph(caption, CAP), Spacer(1, 5)]))
    import base64
    b64 = base64.b64encode(Path(path).read_bytes()).decode()  # embed (not link) so the .docx is self-contained
    HT.append(f'<p style="text-align:center"><img src="data:image/png;base64,{b64}" width="600"/></p><p style="font-size:9pt">{caption}</p>')


# ------------------------------------------------------------------ Study A data (from result files, read only)
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"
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
WAVLM_SEG, WAVLM_PART = w["test_segment"]["UAR"]["mean"], w["test_participant"]["UAR"]["mean"]

# References (combined numbering). Study A used [1]-[6]; Study B's [1]-[5] become [8]-[11] and [7].
REFS = [
    "S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte and S. Oore, \"Sine-wave speech and privacy-preserving depression detection,\" in Proc. SMM, 2021.",
    "Z. Huang, J. Epps and D. Joachim, \"Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,\" in Proc. ICASSP, 2020.",
    "J. Gratch et al., \"The distress analysis interview corpus of human and computer interviews,\" in Proc. LREC, 2014.",
    "L. Wan, Q. Wang, A. Papir and I. L. Moreno, \"Generalized end-to-end loss for speaker verification,\" in Proc. ICASSP, 2018.",
    "A. Baevski et al., \"wav2vec 2.0,\" NeurIPS 2020; W.-N. Hsu et al., \"HuBERT,\" TASLP 2021; S. Chen et al., \"WavLM,\" JSTSP 2022; "
    "A. Radford et al., \"Whisper,\" ICML 2023.",
    "V. Ravi, J. Wang, J. Flint and A. Alwan, \"A step towards preserving speakers' identity while detecting depression via speaker disentanglement,\" in Proc. INTERSPEECH, 2022.",
    "S. H. Dumpala, K. Dikaios, S. Rodriguez et al., \"Manifestation of depression in speech overlaps with characteristics used to represent and recognize speaker identity,\" Scientific Reports, 13:11155, 2023.",
    "World Health Organization, \"Depressive disorder (depression),\" fact sheet, WHO, 2023.",
    "K. Kroenke, T. W. Strine, R. L. Spitzer et al., \"The PHQ-8 as a measure of current depression in the general population,\" Journal of Affective Disorders, 114(1–3):163–173, 2009.",
    "N. Cummins, S. Scherer, J. Krajewski et al., \"A review of depression and suicide risk assessment using speech analysis,\" Speech Communication, 71:10–49, 2015.",
    "B. Schuller, S. Steidl and A. Batliner, \"The INTERSPEECH 2009 Emotion Challenge,\" in Proc. INTERSPEECH, 2009.",
    "F. Ringeval et al., \"AVEC 2019 workshop and challenge: state-of-mind, detecting depression with AI, and cross-cultural affect recognition,\" in Proc. AVEC, 2019.",
    "B. Desplanques, J. Thienpondt and K. Demuynck, \"ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification,\" in Proc. INTERSPEECH, 2020.",
    "F. Eyben, M. Wöllmer and B. Schuller, \"openSMILE: the Munich versatile and fast open-source audio feature extractor,\" in Proc. ACM Multimedia, 2010.",
    "A. Babu et al., \"XLS-R: Self-supervised cross-lingual speech representation learning at scale,\" in Proc. INTERSPEECH, 2022.",
    "M. Bain, J. Huh, T. Han and A. Zisserman, \"WhisperX: Time-accurate speech transcription of long-form audio,\" in Proc. INTERSPEECH, 2023.",
    "H. Bredin et al., \"pyannote.audio: neural building blocks for speaker diarization,\" in Proc. ICASSP, 2020.",
    "A. Pasad, J.-C. Chou and K. Livescu, \"Layer-wise analysis of a self-supervised speech representation model,\" in Proc. IEEE ASRU, 2021.",
]

# ------------------------------------------------------------------ title
story += [Paragraph("Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations", TITLE),
          Paragraph("A Study Using Sine-Wave Speech, Speaker Embeddings and Self-Supervised Speech Models", SUBT),
          Paragraph("B.Tech Project — End-Semester Report", METAI),
          Paragraph("Komal Singh (2023UMA0217) – Study A,  Isha Singh (2023UMA0214) – Study B  ·  Dr. Mrinmoy Bhattacharjee", META),
          Paragraph("Mathematics and Computing, IIT Jammu  ·  November 2026", META),
          Paragraph("Abstract", ABSH)]
HT += ['<h1 style="text-align:center">Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations</h1>',
       '<h2 style="text-align:center">A Study Using Sine-Wave Speech, Speaker Embeddings and Self-Supervised Speech Models</h2>',
       '<p style="text-align:center"><i>B.Tech Project — End-Semester Report</i></p>',
       '<p style="text-align:center">Komal Singh (2023UMA0217) – Study A, Isha Singh (2023UMA0214) – Study B · Dr. Mrinmoy Bhattacharjee</p>',
       '<p style="text-align:center">Mathematics and Computing, IIT Jammu · November 2026</p>', '<h2 style="text-align:center">Abstract</h2>']
P("Speech can show signs of depression, but the same recording also reveals who is speaking. This report presents two complementary "
  "studies of how much speaker identity and depression information overlap in speech. <b>Study A</b> rebuilds the sine-wave speech "
  "system of Dumpala et al. [1] on DAIC-WOZ, which tries to <i>hide</i> the speaker by replacing the voice with formant-following tones. "
  "Its privacy results were reproduced, but its depression results were not: on new speakers every model is close to guessing "
  f"(UAR {min(segU):.2f}–{max(segU):.2f}), mainly because the models learn the speakers instead of depression. A modern self-supervised "
  f"model (WavLM) did best, UAR {WAVLM_SEG:.2f}. <b>Study B</b> reproduces the speaker-embedding study of Dumpala et al. [7] on E-DAIC, "
  "which <i>uses</i> speaker embeddings for detection. With participant-disjoint 5-fold cross-validation on 219 participants, the OpenSMILE "
  "baseline reproduces the paper (balanced accuracy, BA, 0.547 vs 0.55), but ECAPA-TDNN speaker embeddings do not transfer to unseen "
  "speakers (BA 0.45–0.48). Self-supervised XLS-R features give the best detector (BA 0.611) and XLS-R + Whisper the best PHQ-8 "
  "regressor (RMSE 5.98). Together, both studies show that speaker-identity features dominate these representations and do not "
  "generalise to new speakers, while middle layers of large self-supervised speech models carry the most transferable, though still "
  "modest, depression information.")

# ------------------------------------------------------------------ 1-3 shared
P("1. Introduction", H1)
P("Depression is one of the leading causes of disability worldwide [8]. Diagnosis still relies on clinical interviews and self-report "
  "questionnaires such as the PHQ-8 [9], which need a clinician's time, and patients may under-report symptoms. Speech is a promising "
  "objective signal: it is cheap, non-invasive and can be recorded remotely. Depressed speech becomes slower, flatter and less "
  "energetic, with measurable changes in prosody, speaking rate, energy and voice quality [10].")
P("The difficulty is that a recording also contains <b>who</b> is speaking and <b>what</b> is said. These are private, and a model trained "
  "to detect depression may simply learn to recognise the speaker. This project studies this overlap from two opposite directions:")
Bu("<b>Study A (Komal Singh)</b> tries to <i>suppress</i> speaker identity with sine-wave speech [1] on the DAIC-WOZ corpus [3].")
Bu("<b>Study B (Isha Singh)</b> <i>uses</i> speaker-identity embeddings as features for depression detection [7] on the extended "
   "corpus E-DAIC [12], and extends the pipeline with self-supervised speech models.")
P("Both studies use the PHQ-8 label (score ≥ 10 = depressed), both work with segments of about 5 s, and both evaluate on speakers "
  "that the model has never heard. Part A (Sections 4–11) presents Study A, Part B (Sections 12–14) presents Study B, and "
  "Sections 15–18 discuss both studies together.")

P("2. Background and Related Work", H1)
P("<b>Depression in speech.</b> Depression is linked to psychomotor slowing: slower articulation, reduced pitch variability and "
  "flattened prosody [10]. Williamson-style vocal-tract-coordination features capture how the formants move together, and Huang et al. "
  "[2] learn these patterns with a dilated CNN (FVTC).")
P("<b>Speaker identity.</b> Speaker-verification models turn speech into a fixed-length \"voice fingerprint\": GE2E d-vectors [4] and "
  "ECAPA-TDNN embeddings [13] are trained explicitly to separate speakers. Hand-crafted acoustic descriptors such as openSMILE IS09 "
  "[11], [14] summarise prosody and spectrum without being trained on identity.")
P("<b>The overlap.</b> Both kinds of information live in the same low-level properties (pitch, formants, spectral shape, timing). "
  "Dumpala et al. used this in two opposite ways: in 2021 they tried to <i>remove</i> identity with sine-wave speech [1] (Study A); in "
  "2023 they argued that speaker embeddings <i>detect</i> depression better than acoustic features [7] (Study B). Ravi et al. [6] tried "
  "to remove identity while keeping depression information.")
P("<b>Self-supervised speech models.</b> Large models such as wav2vec 2.0, HuBERT, WavLM, XLS-R and Whisper [5], [15] learn general "
  "speech features from very large amounts of audio and can be reused, frozen, for new tasks such as depression detection.")

P("3. Research Gap, Objectives and Research Questions", H1)
P("Both base papers report their results without testing whether the models simply learn the speakers, and neither compares its "
  "features with modern self-supervised models. Our shared objective is to reproduce both papers carefully, with speaker-disjoint "
  "evaluation, and to find out how much of the reported depression signal is really speaker identity. Research questions:")
N(1, "Does sine-wave speech hide the speaker and the words while keeping depression information (Study A)?")
N(2, "Do speaker embeddings detect depression on <i>unseen</i> speakers, and does combining them with acoustic features help (Study B)?")
N(3, "Do self-supervised speech models give better and more transferable depression features than the papers' features (both studies)?")
N(4, "Taken together, where in these representations do speaker identity and depression information overlap?")

# ------------------------------------------------------------------ Part A
P("Part A — Study A: Sine-Wave Speech and Privacy-Preserving Depression Detection (Komal Singh)", PART)
P("Study A follows Dumpala et al. [1]. Their idea is <b>sine-wave speech</b>: keep only the <b>formants</b> F1, F2, F3 (the resonances of "
  "the mouth) as simple tones. Rhythm and mouth movements stay, while the voice and most words disappear. Their models use a "
  "<b>speaker embedding</b> (a 256-number \"voice fingerprint\" from a GE2E model [4]) and <b>FVTC-Formants</b> (a table showing how the "
  "formants move together over time, from Huang et al. [2]). <b>Goals:</b> (1) rebuild the paper's system and compare every table; "
  "(2) find out why the depression results differ; (3) try six modern speech models and a stronger privacy test.")

P("4. Progress Since the Mid-Semester Report", H1)
for t in [f"<b>Better segmentation:</b> six rules compared; the closest to the paper (rule E, {NSEG} segments) replaces the mid-semester rule (11 908).",
          "<b>More reliable results:</b> five seeds instead of three, full training logs, and an extra metric (UAR) that shows real detection.",
          "<b>Closer to the paper:</b> a second version of the pipeline with the paper's pitch tool (Harvest); the paper's speech-recognition test (Kaldi) added.",
          "<b>Extensions:</b> six self-supervised speech models, a stronger privacy attacker, and experiments that remove speaker information.",
          "<b>Checking:</b> separate scripts re-calculated every result from saved predictions."]:
    Bu(t)
P("All numbers in Part A replace the mid-semester tables. The mid-semester conclusions are confirmed and now explained.")

P("5. Data and Segmentation", H1)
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

P("6. Method", H1)
P("<b>Sine-wave speech.</b> For each 5-s segment we find F1, F2, F3 with the program Praat, check which parts are voiced, and replace "
  "each formant by a smooth tone with the same frequency and loudness. Five versions are made: sine-F1, sine-F2, sine-F3, sine-F1F2 and "
  "sine-F1F2F3.")
P("<b>Models (as in the paper).</b> (a) A small neural network (DNN) on the speaker embedding; (b) a dilated CNN on the FVTC table; "
  "(c) a combined network using both. For privacy we test (i) <b>speaker identification</b>, measured by EER (higher = harder to "
  "recognise the speaker), and (ii) <b>speech recognition</b> with Kaldi, measured by WER (higher = fewer words understood).")
P("<b>Training and scoring.</b> Models learn on the training people, settings are chosen on the validation people, and results are "
  "measured once on the test people (mean of five runs). Besides the paper's F1(D), F1(C) and accuracy, we report <b>UAR</b> (the "
  "average of how well each class is found; it is the same as balanced accuracy, BA, in Study B). UAR is 0.50 for guessing, while simply "
  "saying \"not depressed\" for everyone already gives 74 % accuracy.")

P("7. Results Compared with the Paper", H1)
P1 = {"speech": (1.29, 0.97, "–", "–"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
dd = lambda v: v if isinstance(v, str) else f2(v)
gtable("<b>Table 2.</b> Speaker identification error, EER (%). Matched: the attacker trains on the same kind of audio; unmatched: the "
       "attacker trains on normal speech. Higher = more private.",
       [["Input", "Matched", "", "Unmatched", ""], ["", "Logistic Regressor", "DNN", "Logistic Regressor", "DNN"]],
       [("Ours", [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]),
                   "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]),
        ("Paper [1]", [[RL[r], *[dd(v) for v in P1[r]]] for r in REPS])],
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

P("8. Why the Depression Results Did Not Match", H1)
for i, t in enumerate([
        "<b>The models learn the speakers.</b> Each training person gives about 64 segments, all with the same label. The easiest way for "
        "a model to get the training data right is to recognise each person's voice. Training accuracy reached 100 % while results on new "
        "people stayed at guessing. This is also why normal speech (most voice information) gave the <i>worst</i> results.",
        "<b>The authors' speaker model is not public.</b> They trained their own GE2E model on LibriSpeech and VoxCeleb; we used "
        "<b>Resemblyzer</b>, a free GE2E model, which gives different embeddings.",
        "<b>Training details are missing</b> (learning rate, number of epochs, how the final model was chosen, segment or person level). "
        "Searching over these settings did not help (Section 10).",
        "<b>Different segmentation</b> (Section 5) and <b>pitch tool</b> (pYIN instead of Harvest; Harvest gave the same depression results).",
        "<b>F1(D) can look good without detecting anything:</b> calling everyone depressed already gives F1(D) 0.41 on our test segments.",
        "<b>The paper's own table does not add up:</b> F1(C) 0.82 with 58 % accuracy (single formants) is impossible for one test set.",
        "<b>Small test set:</b> 47 people, so one person changes accuracy by about 2 %."], 1):
    N(i, t)

P("9. Extension: Self-Supervised Speech Models", H1)
P("Because the paper's features did not work, we tried six modern speech models: wav2vec 2.0, HuBERT, WavLM, XLS-R (they learn from "
  "large amounts of unlabelled audio by guessing hidden parts) and Whisper, Parakeet (speech-recognition models) [5]. We used them "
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
P(f"<b>WavLM was the best model</b> (with a small neural network: UAR {WAVLM_SEG:.3f} per segment, {WAVLM_PART:.3f} per person) — "
  "better than all of the paper's models, but only a little above guessing. The paper's GE2E embeddings stayed below 0.50. Combining "
  f"models did not help, and retraining WavLM fully made it worse ({ft['test']['segment']['UAR']:.2f}) because it memorised the training "
  "speakers. On sine-wave speech every model fell to about 0.50.")
P("<b>Privacy is weaker than it looks.</b> An attacker who trains on sine-wave speech recognises speakers well again (4.5–11 % EER for most of "
  f"these models; Parakeet 21 %), and the modern recogniser Whisper understands part of sine-F1F2F3 (WER {wer['whisper_small']['sine_F1F2F3']['WER']:.0f} % "
  "instead of Kaldi's 98 %). Sine-wave speech only protects against attackers who do not adapt to it.")

P("10. Follow-up Experiments", H1)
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

P("11. Challenges We Solved", H1)
for t in ["<b>Unclear segmentation:</b> six rules written and compared (Section 5).",
          "<b>Different pitch tool:</b> built a second full pipeline with Harvest (10 GB of audio) and found a 25 ms timing offset in the first one.",
          "<b>FVTC formula:</b> used literally, no model could learn from it; we checked our CNN on a test pattern and used a \"centred\" version.",
          "<b>A bug</b> in our first speaker error calculation was found, fixed, and all affected results were re-run.",
          "<b>Limited hardware:</b> one 8 GB GPU — large models were run one at a time with memory-saving tricks.",
          "<b>Trust in results:</b> about 2 000 training runs were logged and every number was re-checked by separate scripts."]:
    Bu(t)

# ------------------------------------------------------------------ Part B (Isha Singh's report, renumbered)
P("Part B — Study B: Speaker-Identity and Self-Supervised Speech Features for Depression Detection on E-DAIC (Isha Singh)", PART)
P("Dumpala et al. [7] argued that depression manifests in the same voice characteristics that speaker-recognition systems use to "
  "represent who is speaking. They showed that speaker embeddings outperform a standard acoustic feature set, and that the combination "
  "of both performs best. Study B had three aims:")
Bu("reproduce the DAIC part of their Table 2 on the E-DAIC corpus with the paper's models and settings;")
Bu("diagnose why our combined features did not outperform the single features;")
Bu("extend the pipeline with stronger features and cleaner preprocessing, without tuning on test data.")

P("12. The Reference Paper", H1)
P("Dumpala et al. [7] split each interview into segments of about 5 s. They describe every segment by OpenSMILE IS09 functionals [11], "
  "[14] or by a speaker embedding from a pretrained ECAPA-TDNN [13], and feed a context of 16 consecutive segments to an LSTM or a "
  "multi-kernel CNN (MK-CNN). Combined features use one branch per feature family, fused before the output layer. Participant "
  "decisions are made by majority vote (classification, PHQ-8 ≥ 10) or by the mean predicted score (regression). On DAIC-WOZ they report "
  "BA 0.55/0.56 for OpenSMILE, 0.61/0.63 for ECAPA and 0.65/0.66 for the combination (MK-CNN/LSTM), with RMSE improving from "
  "6.82–6.87 to 6.01–6.08. We use their architecture, optimiser and dropout settings unchanged.")

P("13. Data and Pipeline", H1)
figure(HERE / "figures/studyB_pipeline.png",
       "<b>Figure 1.</b> Study B processing pipeline. Blue: as in the reference paper; orange: added or changed in this work.")
P("13.1 Dataset and preprocessing", H2)
P("We use the train and development splits of E-DAIC [12], an extended version of DAIC-WOZ: semi-structured interviews between a "
  "participant and the virtual interviewer \"Ellie\". This gives 219 participants, 65 of them depressed (PHQ-8 ≥ 10), the same counts as "
  "the paper. The E-DAIC transcripts are not participant-only. For example, participant 302's transcript starts with the research "
  "assistant's \"just move around a little bit\" and Ellie's \"how are you doing today\". We therefore (i) force-aligned every transcript "
  "row to word level with WhisperX [16], (ii) diarized each full interview with pyannote [17], (iii) identified the participant as the "
  "speaker covering most transcript words (\"most talk time\" picked Ellie for two quiet participants), and (iv) kept a word only if at "
  "least half of it lies in the participant's turns. 94.4% of words were kept. The kept speech was cut into segments of about 5 s, never "
  "inside a word and at most 6 s where possible: 18,238 segments, 26.4 h, mean 5.2 s.")
P("13.2 Features", H2)
P("<b>Paper features:</b> OpenSMILE IS09 functionals (384-d) and ECAPA-TDNN embeddings (192-d, VoxCeleb checkpoint). <b>Extension:</b> "
  "two large pretrained speech models, the self-supervised XLS-R 300M [15] and the encoder of Whisper-medium [5]. Each segment's hidden "
  "states are mean-pooled for every layer. Middle layers of such models carry more paralinguistic information than the last ones [18], "
  "so the layer was chosen by a logistic-regression probe scored on the inner-validation participants only. This selected XLS-R layer 8 "
  "(validation AUC 0.676) and Whisper layer 22 (0.648).")
P("13.3 Models, training and evaluation", H2)
P("As in [7]: LSTM (2 × 128, FC100) and MK-CNN (kernels 3/4/5 × D, then 4 × 1, 50 channels, stride 3, FC100); Adam (lr 5·10⁻⁴, betas "
  "0.9/0.99), batch 128, 50 epochs; dropout 0.3/0.4/0.3; class-weighted cross-entropy or MSE; windows of 16 segments; majority vote or "
  "mean score per participant. Our additions:")
Bu("<b>Evaluation:</b> 5-fold stratified, participant-disjoint cross-validation with identical folds for every run. 20% of each training "
   "fold is used to pick the epoch by validation loss. Every run is repeated with 3 seeds, and we report the mean of the pooled 5-fold results.")
Bu("<b>Late fusion:</b> for two features, each branch gets its own output head, the outputs are averaged and each head is also trained on "
   "its own loss. This replaces concatenation, so one feature cannot dominate or let the joint model overfit faster.")
P("No setting was tuned on the test folds.")

P("14. Results", H1)
B1 = [("OpenSMILE (IS09)", "0.588", "0.547", "0.391", "0.600", "0.517", "0.317", "0.55 / 0.56"),
      ("ECAPA-TDNN", "0.556", "0.477", "0.273", "0.531", "0.450", "0.241", "0.61 / 0.63"),
      ("ECAPA + OpenSMILE", "0.578", "0.487", "0.269", "0.551", "0.454", "0.220", "0.65 / 0.66")]
B2 = [("XLS-R (layer 8)", "0.664", "<b>0.611</b>", "0.460", "0.645", "<b>0.580</b>", "0.413", "–"),
      ("Whisper (layer 22)", "0.583", "0.514", "0.328", "0.623", "0.533", "0.329", "–"),
      ("XLS-R + OpenSMILE", "0.662", "0.607", "0.453", "0.650", "0.566", "0.377", "–"),
      ("Whisper + OpenSMILE", "0.616", "0.546", "0.367", "0.635", "0.543", "0.340", "–"),
      ("XLS-R + Whisper", "0.641", "0.583", "0.422", "0.651", "0.577", "0.401", "–")]
gtable("<b>Table 8.</b> Depression detection (PHQ-8 ≥ 10), 219 participants, mean of 3 seeds. BA = balanced accuracy, F1-D = F1 of the "
       "depressed class. Paper values are DAIC-WOZ (Table 2 of [7]). Best BA per model in bold.",
       [["Features", "MK-CNN", "", "", "LSTM", "", "", "Paper BA [7]"], ["", "Acc", "BA", "F1-D", "Acc", "BA", "F1-D", "(M / L)"]],
       [("Paper's features", [list(r) for r in B1]), ("Extension", [list(r) for r in B2])],
       widths=[2.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 1.3], span_header=[((1, 0), (3, 0)), ((4, 0), (6, 0)), ((0, 0), (0, 1))], width_frac=0.9)
C1 = [("OpenSMILE (IS09)", "6.573", "5.317", "6.457", "5.336", "6.87 / 6.82"),
      ("ECAPA-TDNN", "6.595", "5.317", "6.825", "5.576", "6.35 / 6.31"),
      ("ECAPA + OpenSMILE", "6.428", "5.218", "6.587", "5.427", "6.08 / 6.01")]
C2 = [("XLS-R (layer 8)", "6.135", "4.821", "6.179", "4.900", "–"),
      ("Whisper (layer 22)", "6.192", "4.969", "6.244", "4.982", "–"),
      ("XLS-R + OpenSMILE", "6.139", "4.922", "6.221", "4.972", "–"),
      ("Whisper + OpenSMILE", "6.163", "5.048", "6.281", "5.099", "–"),
      ("XLS-R + Whisper", "<b>5.981</b>", "4.832", "<b>6.007</b>", "4.736", "–")]
gtable("<b>Table 9.</b> PHQ-8 regression (score 0–24), mean of 3 seeds; lower is better. The baseline always predicts the mean PHQ-8 of "
       "the training participants. Best RMSE per model in bold.",
       [["Features", "MK-CNN", "", "LSTM", "", "Paper RMSE [7]"], ["", "RMSE", "MAE", "RMSE", "MAE", "(M / L)"]],
       [("Paper's features", [list(r) for r in C1]), ("Extension", [list(r) for r in C2]),
        ("Reference", [["Training-mean baseline", "5.997", "5.000", "5.997", "5.000", "–"]])],
       widths=[2.3, 1, 1, 1, 1, 1.4], span_header=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 1))], width_frac=0.8)
gtable("<b>Table 10.</b> Design checks (MK-CNN BA): each alternative setup applied to every run. \"Original segments\" include "
       "interviewer speech (20,887 segments, layers 9/21 chosen by the same probe). Speaker normalisation subtracts each participant's mean "
       "feature vector. Single features do not use fusion, so their concat and late-fusion values are identical.",
       [["MK-CNN BA", "Original segments, concat", "Participant-only, concat", "Participant-only, speaker-norm.",
         "Final: participant-only, late fusion"]],
       [(None, [["OpenSMILE", "0.558", "0.547", "0.511", "0.547"], ["ECAPA", "0.492", "0.477", "0.495", "0.477"],
                ["ECAPA + OpenSMILE", "0.502", "0.475", "0.539", "0.487"], ["XLS-R", "0.571", "0.611", "0.532", "0.611"],
                ["XLS-R + OpenSMILE", "0.587", "0.592", "0.511", "0.607"], ["XLS-R + Whisper", "0.587", "0.577", "0.522", "0.583"],
                ["<b>Mean BA, all 16 runs</b>", "<b>0.538</b>", "<b>0.533</b>", "<b>0.515</b>", "<b>0.537</b>"]])],
       widths=[2.2, 1.4, 1.4, 1.4, 1.6], width_frac=0.88)
P("14.1 Explanation of the results", H2)
P("<b>Reproduction.</b> OpenSMILE reproduces the paper for detection (BA 0.547/0.517 vs 0.55/0.56) and does better for regression "
  "(RMSE 6.46–6.57 vs 6.82–6.87). ECAPA does not reproduce: its BA of 0.45–0.48 is below chance, so the ECAPA + OpenSMILE combination is "
  "also worse than OpenSMILE alone. An ECAPA embedding mostly encodes who is speaking. With only 219 speakers and participant-disjoint "
  "folds, the networks learn the training speakers, and this does not transfer to new ones: 58% of all fold trainings reached their best "
  "validation loss after the first epoch. The gap to the paper may also come from the different corpus version (E-DAIC instead of "
  "DAIC-WOZ), our 192-d instead of 256-d embeddings, and unknown details of the authors' folds.")
P("<b>Extension.</b> XLS-R is clearly the strongest single feature. With MK-CNN it reaches BA 0.611, accuracy 0.664 and F1-D 0.460, "
  "+0.06 BA over OpenSMILE. For regression, XLS-R + Whisper is best for both models (RMSE 5.981 and 6.007; MAE 4.83 and 4.74). Here the "
  "combined feature beats both of its single features, as in the paper. However, the RMSE is only at the level of the training-mean "
  "baseline (5.997); the MAE gain (4.74 vs 5.00) shows the models do order participants somewhat by severity.")
P("<b>Why the combined features are not always best.</b> Late fusion improved 6 of 8 combined detection runs over concatenation. "
  "Whisper + OpenSMILE (LSTM) beats both of its singles, and XLS-R + OpenSMILE (MK-CNN, 0.607) ties XLS-R (0.611). Three effects limit "
  "the gain:")
Bu("the combination includes ECAPA, which fails on unseen speakers;")
Bu("XLS-R already captures much of what OpenSMILE and Whisper measure, so the second feature adds little;")
Bu("the differences are smaller than the noise: the fold-to-fold standard deviation of BA is 0.046 and the seed-to-seed one 0.014 on "
   "average (up to 0.031).")
P("<b>Design checks (Table 10).</b> Removing the interviewer's speech did not change the average BA (0.538 vs 0.537), because it was only "
  "about 6% of the words; the cleaner data is nevertheless the more valid input. Speaker normalisation helps ECAPA and makes ECAPA + "
  "OpenSMILE beat both of its singles (0.539), but it lowers the average to 0.515. Part of the depression information sits in each "
  "person's average voice, and normalisation removes it.")

# ------------------------------------------------------------------ joint sections
P("15. Integrated Discussion", H1)
P("The two studies approach the shared question from opposite directions — Study A removes speaker information, Study B relies on it — "
  "yet they point to the same answer. UAR (Study A) and balanced accuracy (Study B) are the same measure, with 0.50 for guessing.")
gtable("<b>Table 11.</b> The two studies side by side (numbers from Tables 3, 6, 7, 8 and 10).",
       [["Question", "Study A (DAIC-WOZ, 47 unseen test speakers)", "Study B (E-DAIC, 219 speakers, 5-fold CV)"]],
       [(None, [["Speaker-identity features on unseen speakers", "GE2E d-vectors: UAR 0.43–0.47 (below chance)",
                 "ECAPA-TDNN: BA 0.45–0.48 (below chance)"],
                ["Sign of speaker learning", "training accuracy 100 %; speech (most identity) is the worst input",
                 "58 % of fold trainings best after the first epoch"],
                ["Best features", f"WavLM (self-supervised): UAR {WAVLM_SEG:.2f} per segment",
                 "XLS-R layer 8 (self-supervised): BA 0.611"],
                ["Removing speaker information", "per-speaker normalisation: UAR ≈ 0.50 (no gain)",
                 "speaker normalisation: mean BA 0.537 → 0.515"],
                ["Paper's headline result", "depression results not reproduced", "ECAPA and \"combined is best\" not reproduced; OpenSMILE reproduced"]])],
       widths=[2.2, 3.2, 3.2])
P("<b>Speaker identity dominates.</b> In both corpora, features designed to recognise speakers (GE2E, ECAPA) are below chance on new "
  "speakers: the networks learn the training voices, and this knowledge does not transfer. Study A shows the same effect for the paper's "
  "own pipeline, and Study B shows it for the newer speaker-embedding claim.")
P("<b>Self-supervised middle layers help.</b> In both studies, frozen self-supervised models with a layer chosen on validation data gave "
  "the best results (WavLM in A, XLS-R in B). The value is higher in Study B (BA 0.61 vs UAR 0.55), but the two setups differ (corpus, "
  "16-segment context windows, cross-validation), so the numbers are not directly comparable; in both cases the signal is moderate.")
P("<b>Depression and identity are entangled.</b> Removing speaker information did not reveal a hidden depression signal in Study A, and "
  "lowered the average result in Study B. Part of the depression information seems to sit in each person's overall voice level, so it "
  "cannot simply be separated from identity by normalisation.")
P("<b>Privacy.</b> Study A shows that sine-wave speech hides the speaker only from attackers who do not adapt to it; together with Study B, "
  "this suggests that hiding identity and keeping depression information are hard to achieve at the same time with these representations.")

P("16. Limitations", H1)
Bu("<b>Small evaluation sets:</b> Study A has 47 test speakers (one person changes accuracy by about 2 %); Study B reports fold-to-fold "
   "BA noise of 0.046.")
Bu("<b>Missing details from the papers:</b> the authors' speaker models, segmentation rules and folds are not available; some training "
   "settings had to be chosen by us.")
Bu("<b>Different corpora and protocols:</b> DAIC-WOZ with a fixed test split (A) and E-DAIC train + development with cross-validation (B), "
   "so the numbers of the two studies are not directly comparable.")
Bu("<b>No held-out E-DAIC test split</b> was used in Study B yet.")

P("17. Future Work", H1)
P("<b>Study A:</b> use one combined sample per person instead of many segments; test on all 189 people with cross-validation and on the "
  "larger E-DAIC dataset (as in Study B); test attackers trained on sine-wave speech.")
P("<b>Study B:</b> speaker-adversarial training (gradient reversal) to remove identity from ECAPA/XLS-R while keeping per-speaker voice "
  "level, instead of subtracting the speaker mean; fine-tuning XLS-R/Whisper (e.g. low-rank adapters) or learning a weighted sum of all "
  "layers instead of one fixed layer; more data and a held-out test (the E-DAIC test split and other corpora, bootstrap confidence "
  "intervals and nested cross-validation) to separate real gains from noise.")
P("<b>Joint:</b> run both pipelines on the same corpus and the same speaker-disjoint folds, so the two directions (removing vs using "
  "speaker information) can be compared directly.")

P("18. Conclusion", H1)
P("We carefully rebuilt two published approaches to speech-based depression detection. <b>Study A</b> reproduced the privacy results of "
  "sine-wave speech for attackers trained on normal speech, but not its depression results: on new people every model is close to "
  "guessing, because the models learn the speakers. <b>Study B</b> reproduced the OpenSMILE baseline, but ECAPA speaker embeddings did not "
  "generalise to unseen speakers, so the paper's \"combined is best\" result does not hold for ECAPA; a validation-chosen XLS-R layer "
  "raised BA from 0.48 to 0.61, and XLS-R + Whisper gave the best PHQ-8 regression. For the shared project question, both studies show "
  "that speaker identity is much stronger than depression in these speech features, so speaker-independent evaluation is essential, and "
  "self-supervised speech representations are the most promising direction.")

P("References", H1)
HT.append("<ol>")
for i, t in enumerate(REFS, 1):
    story.append(Paragraph(t, REF, bulletText=f"[{i}]")); HT.append(f'<p style="font-size:9pt">[{i}] {t}</p>')
HT.append("</ol>")


def deco(c, doc):
    c.saveState()
    c.setFont("TR-I", 8); c.setFillColor(colors.HexColor("#666666"))
    c.drawRightString(PW - MARG, PH - 1.1 * cm, "Speaker identity and depression-related information in speech")
    c.setFont("TR", 9); c.setFillColor(colors.black)
    c.drawCentredString(PW / 2, 1.05 * cm, str(doc.page))
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARG, rightMargin=MARG, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                  title="Speech, Identity, and Depression — End-Semester Report (Study A + Study B)",
                  author="Komal Singh, Isha Singh").build(story, onFirstPage=deco, onLaterPages=deco)
print("wrote", OUT)

# ---- editable Word version (LibreOffice converts the HTML rendering of the same content)
doc_html = ("<html><head><meta charset='utf-8'><style>body{font-family:'Times New Roman';font-size:10pt;text-align:justify}"
            "h1{font-size:12pt} h2{font-size:10.5pt} td,th{padding:1px 3px;font-size:8.5pt;line-height:110%;margin:0}"
            "</style></head><body>" + "\n".join(HT) + "</body></html>")
with tempfile.TemporaryDirectory(dir=HERE) as td:
    h = Path(td) / "BTP_End_Sem_Report_Combined.html"
    h.write_text(doc_html)
    subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)],
                   check=True, capture_output=True, timeout=600)
    shutil.copy(Path(td) / "BTP_End_Sem_Report_Combined.docx", OUT.with_suffix(".docx"))
print("wrote", OUT.with_suffix(".docx"))
