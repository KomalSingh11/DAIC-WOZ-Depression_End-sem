"""Combined end-semester BTP report (Study A + Study B), SHORT version (6-7 pages), written directly as a Word document.

* Study A numbers: computed from the result files (read only), as in build_endsem_short.py.
* Study B numbers and text: condensed from Isha Singh's Study B end-semester report (November 2026); no number changed.
* Future work: one simple, feasible plan that combines the two studies.

    python final_deliverables/build/build_endsem_combined_docx.py
    -> final_deliverables/BTP_End_Sem_Report_Combined.docx  (+ .pdf made from it with LibreOffice)
"""
from __future__ import annotations

import csv
import glob
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path("/home/lokesh/DAIC-WOZ-Depression")
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "BTP_End_Sem_Report_Combined.docx"
J = lambda p: json.load(open(p))
FONT = "Times New Roman"

# ------------------------------------------------------------------ Study A data (read only)
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
NSEG = f"{seg['n_segments']:,}".replace(",", " ")
sv = lambda r, m, k: f2(mp[r][m]["segment"][k]["mean"])
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
ft = J(R / "ssl/finetune/wavlm_s0.json")
g = lambda r, c, cl: f2(float(S1[(r, c, cl)]["ht"]))
K3 = J(R / "stage3_speaker_invariant/key_facts.json")["arms"]
S3 = {(r["rep"], r["model"], r["arm"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))
      if r["level"] == "segment"}
probe = lambda a: np.mean([float(S3[(r, m, a)]["dev_speaker_probe_acc_mean"]) for r in REPS for m in ("dnn", "cnn", "combined")])


def stage_stats(sub):
    F = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); F[(d["pipeline"], d["rep"], d["model"])] = d
    u = [np.mean([x["test"]["segment"]["UAR"] for x in d["runs"]]) for d in F.values()]
    runs = [J(R / sub / "runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
            for (p, r, m), d in F.items() for x in d["runs"]]
    return min(u), max(u), sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in runs), len(runs)


s2, s2b = stage_stats("stage2_depression"), stage_stats("stage2_uar_selection")
WSEG, WPART = w["test_segment"]["UAR"]["mean"], w["test_participant"]["UAR"]["mean"]
K = lambda r, k: wer["kaldi_aspire"][r][k]
kaldi_sine = [K(r, "WER") for r in REPS[1:]]

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.8)
sec.top_margin, sec.bottom_margin = Cm(1.6), Cm(1.5)
sec.header_distance, sec.footer_distance = Cm(0.8), Cm(0.7)
TWcm = 21.0 - 3.6

st = doc.styles["Normal"]
st.font.name = FONT; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(4); st.paragraph_format.space_before = Pt(0); st.paragraph_format.line_spacing = 1.15


def _runs(p, text, size=None, color=None):
    """Very small markup: <b>, <i>, <sub>, <sup>."""
    bold = ital = sub = sup = False
    for tok in re.split(r"(</?b>|</?i>|</?sub>|</?sup>)", text):
        if tok in ("<b>", "</b>"): bold = tok == "<b>"; continue
        if tok in ("<i>", "</i>"): ital = tok == "<i>"; continue
        if tok in ("<sub>", "</sub>"): sub = tok == "<sub>"; continue
        if tok in ("<sup>", "</sup>"): sup = tok == "<sup>"; continue
        if not tok:
            continue
        r = p.add_run(tok); r.bold = bold; r.italic = ital
        r.font.subscript = sub; r.font.superscript = sup
        r.font.name = FONT
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = RGBColor.from_string(color)
    return p


def para(text, size=11, align="justify", after=4, before=0, keep=False, indent=None):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    pf = p.paragraph_format; pf.space_after = Pt(after); pf.space_before = Pt(before); pf.keep_with_next = keep
    if indent is not None:
        pf.left_indent = Cm(indent)
    return _runs(p, text, size)


def head(text, level=1):
    size = {0: 12, 1: 11.5, 2: 10.5}[level]
    p = para(f"<b>{text}</b>", size=size, align="center" if level == 0 else "left", after=2, before=6 if level else 8, keep=True)
    if level == 0:
        for r in p.runs: r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    return p


def bullet(text, sym="•"):
    p = para(f"{sym}\t{text}", after=1.5, indent=0.6)
    p.paragraph_format.first_line_indent = Cm(-0.45)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.6))
    return p


def _shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def _cell_text(cell, text, bold=False, align="center", size=8):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if align == "center" else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0); p.paragraph_format.line_spacing = 1.0
    _runs(p, f"<b>{text}</b>" if bold and "<b>" not in text else text, size=size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(caption, header, blocks, widths, merges=(), frac=1.0, size=8.5, new_page=False):
    """header: list of rows; blocks: [(label or None, rows)]; merges: ((r0, c0), (r1, c1)) inside the header."""
    cap = para(caption, size=9, after=2, before=3, keep=True)
    cap.paragraph_format.page_break_before = new_page  # start the table on a new page so it is not split
    ncol = len(header[-1])
    nrows = len(header) + sum(len(rows) + (1 if label else 0) for label, rows in blocks)
    t = doc.add_table(rows=nrows, cols=ncol)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    tot = sum(widths); cw = [Cm(TWcm * frac * x / tot) for x in widths]
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)   # respect the column widths
    for j, col in enumerate(t.columns):
        col.width = cw[j]
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = cw[j]
    ri = 0
    for h in header:
        for j, txt in enumerate(h):
            _cell_text(t.cell(ri, j), txt, bold=True, align="left" if j == 0 else "center", size=size)
            _shade(t.cell(ri, j), "D9E2F3")
        ri += 1
    for (r0, c0), (r1, c1) in merges:
        keep = t.cell(r0, c0).text
        m = t.cell(r0, c0).merge(t.cell(r1, c1)); _cell_text(m, keep, bold=True, align="left" if c0 == 0 else "center", size=size)
    for bi, (label, rows) in enumerate(blocks):
        if label:
            m = t.cell(ri, 0).merge(t.cell(ri, ncol - 1))
            _cell_text(m, f"<b><i>{label}</i></b>", align="left", size=size); _shade(m, "EEF5EE" if bi == 0 else "F2F2F2")
            ri += 1
        for r in rows:
            for j, txt in enumerate(r):
                _cell_text(t.cell(ri, j), str(txt), align="left" if j == 0 else "center", size=size)
            ri += 1
    for row in t.rows:  # keep each table on one page where possible
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def page_number_footer():
    f = sec.footer.paragraphs[0]; f.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = f.add_run(); run.font.name = FONT; run.font.size = Pt(9)
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind); run._r.append(el)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt; run._r.append(el)


page_number_footer()

# ------------------------------------------------------------------ title + abstract
para("<b>Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations</b>", 15, "center", 2)
para("<b>A Study Using Sine-Wave Speech, Speaker Embeddings and Self-Supervised Speech Models</b>", 11, "center", 2)
para("<i>B.Tech Project — End-Semester Report</i>", 9.5, "center", 1)
para("Komal Singh (2023UMA0217) – Study A,  Isha Singh (2023UMA0214) – Study B  ·  Supervisor: Dr. Mrinmoy Bhattacharjee", 9.5, "center", 1)
para("Mathematics and Computing, IIT Jammu  ·  November 2026", 9.5, "center", 4)
doc.add_paragraph()  # one empty line above the Abstract
para("<b>Abstract</b>", 10.5, "center", 1)
para('A recording of someone\'s voice can show signs of depression, but it also tells who the person is. In this project we studied how much these two kinds of information mix, from two opposite sides. <b>Study A</b> rebuilt the system of Dumpala et al. [1] on the DAIC-WOZ dataset. It turns speech into "sine-wave speech" to <i>hide</i> the speaker. The privacy part worked as in the paper, but the depression part did not: on new people every model was close to guessing (UAR 0.42–0.56), because the models learned to recognise the speakers. The best modern speech model (WavLM) reached UAR 0.55. <b>Study B</b> repeated the study of Dumpala et al. [7] on the E-DAIC dataset, which <i>uses</i> speaker information to detect depression. Simple voice features (OpenSMILE) gave the same result as the paper (BA 0.547 vs 0.55), but the speaker features (ECAPA-TDNN) did not work on new people (BA 0.45–0.48). The modern model XLS-R gave the best result (BA 0.611). Both studies show that a person\'s identity is much stronger than depression in these features, and that modern self-supervised speech models are the most useful, although the results are still modest.', 9.5)

# ------------------------------------------------------------------ shared
head("1. Introduction")
para('Depression is one of the main causes of disability in the world [8]. Doctors find it through interviews and questionnaires such as the PHQ-8 [9]. Speech could help, because it is cheap, can be recorded at home, and changes with depression: depressed people often speak more slowly, with a flatter and weaker voice [10]. The problem is that a recording also tells <b>who</b> is speaking, so a computer model may learn the person instead of the depression. We looked at this problem from two sides:')
bullet("<b>Study A (Komal Singh)</b> tries to <i>suppress</i> speaker identity with sine-wave speech [1] on DAIC-WOZ [3].")
bullet("<b>Study B (Isha Singh)</b> <i>uses</i> speaker embeddings for detection [7] on the extended corpus E-DAIC [12].")
para('Both studies call a person depressed if their PHQ-8 score is 10 or more, cut speech into pieces of about 5 seconds, and test only on people the model has never heard before. Study A reports UAR and Study B reports balanced accuracy (BA). Both mean the same thing: the average of how well depressed and non-depressed people are found. A score of 0.50 means guessing.')

head("2. Background and Research Questions")
para('Some models turn a voice into a short list of numbers, like a "voice fingerprint": GE2E [4] and ECAPA-TDNN [13] are built for recognising speakers. Other features describe how the voice sounds, such as OpenSMILE IS09 [11], [14], or how the mouth moves over time, such as FVTC with a dilated CNN [2]. Large modern speech models (wav2vec 2.0, WavLM, XLS-R, Whisper) [5], [15] learn from huge amounts of audio and can be reused for new tasks. Dumpala et al. used the link between speaker and depression in two opposite ways: first to <i>remove</i> the speaker [1], later to <i>use</i> the speaker [7]. Neither paper checked whether its models were simply learning the speakers. Our questions: <b>(1)</b> Does sine-wave speech hide the speaker while keeping depression information? <b>(2)</b> Do speaker embeddings detect depression on unseen speakers? <b>(3)</b> Do self-supervised models give better, more transferable features?')

# ------------------------------------------------------------------ Part A
head("Part A — Study A: Sine-Wave Speech (Komal Singh)", 0)
head("3. Pipeline")
para("Figure 1 shows everything we did in Study A, from the interview to the results. The blue steps follow the paper. The orange steps were added or changed by us, because the paper does not describe its cutting rule or training settings, its speaker model is not public, and we wanted a fairer and stricter test: UAR, only new speakers in the test, smarter attackers and three modern speech models.")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(HERE / "figures/studyA_pipeline.png"), width=Cm(13.5))
para("<b>Figure 1.</b> Study A pipeline. Blue: as in the reference paper; orange: added or changed in this work.", 9, after=4)
head("4. Data and Method")
para("We used the <b>DAIC-WOZ</b> dataset [3]: 189 recorded interviews, split into 107 people for training, 35 for checking (validation) and 47 for the final test, which was used only once. The paper cuts each interview into pieces of at least 5 seconds (13 386 pieces) but does not explain exactly how. So we tried six cutting rules (Table 1) and used <b>rule E</b>: use only the participant's speech, cut a piece every 5 seconds, and carry any leftover to the next answer until the interviewer speaks.")
table("<b>Table 1.</b> Segments per rule (ours) and in the paper.",
      [["Rule", "What happens to long / short answers", "Train", "Dev", "Test", "Total"]],
      [("Ours", [["A", "answer ≥ 5 s = one segment; short answers joined", "5993", "2599", "3316", "11 908"],
                 ["B / C", "long answer kept whole (C: only speaking time)", "5879 / 4993", "2483 / 2020", "3235 / 2743", "11 597 / 9 756"],
                 ["D", "cut into 5-s pieces, rest dropped", "6265", "2576", "3399", "12 240"],
                 ["<b>E (used)</b>", "<b>cut into 5-s pieces, rest carried over</b>", "<b>6845</b>", "<b>2780</b>", "<b>3739</b>", f"<b>{NSEG}</b>"],
                 ["F", "total speaking time ÷ 5 s", "9222", "3498", "4790", "17 510"]]),
       ("Paper [1]", [["Paper", "not fully described", "7255", "2548", "3583", "13 386"]])],
      widths=[1.3, 4.3, 1.3, 1.3, 1.3, 1.6], frac=0.95)
para('<b>Method.</b> Each piece of speech is turned into <b>sine-wave speech</b>: the program Praat finds the three main resonances of the mouth (formants F1, F2, F3), and each one is replaced by a smooth tone. This gives five versions: sine-F1, -F2, -F3, -F1F2 and -F1F2F3. As in the paper, we trained three depression models: a small neural network (DNN) on a "voice fingerprint" (GE2E [4]; we used the free Resemblyzer model because the authors\' model is not public), a dilated CNN on features that describe how the formants move (FVTC [2]), and a network that combines both. To test privacy we checked (i) how often the speaker can be identified (EER; higher means more private) and (ii) how many words a speech recogniser (Kaldi) gets wrong (WER). Every result is the average of five runs. Besides the paper\'s scores F1(D), F1(C) and accuracy, we report UAR.')

head("5. Results Compared with the Paper")
P1 = {"speech": (1.29, 0.97, "–", "–"), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
dd = lambda v: v if isinstance(v, str) else f2(v)
table("<b>Table 2.</b> Speaker identification error, EER (%). Matched: attacker trains on the same kind of audio; unmatched: on normal speech.",
      [["Input", "Matched", "", "Unmatched", ""], ["", "LR", "DNN", "LR", "DNN"]],
      [("Ours", [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]),
                  "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]),
       ("Paper [1]", [[RL[r], *[dd(v) for v in P1[r]]] for r in REPS])],
      widths=[2, 1.3, 1.3, 1.3, 1.3], merges=[((0, 1), (0, 2)), ((0, 3), (0, 4)), ((0, 0), (1, 0))], frac=0.6)
para("<b>Reproduced.</b> As in the paper, normal speech is easy to recognise, sine-wave speech is much harder, and fewer tones give more privacy. An attacker trained only on normal speech is close to guessing. After tuning the classifiers and using the paper's pitch tool (Harvest), sine-F1F2F3 gives 7.65 % (paper 8.05 %). The speech recogniser also behaves as in the paper: it gets 21.1 % of words wrong on normal speech (paper 20.9 %) and 98.3–100.0 % on sine-wave speech (paper 97.7–99.7 %).")
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
table("<b>Table 3.</b> Depression detection on 5-s segments: speaker embedding (Spk-Emb), FVTC-Formants and the combined network "
      "(combined: speech, sine-F1F2, sine-F1F2F3 only). UAR 0.50 = guessing; the paper does not report UAR.",
      [["Input", "Spk-Emb", "", "", "FVTC-Formants", "", "", "Combined", "", ""],
       ["", "F1(D)", "Acc.", "UAR", "F1(D)", "Acc.", "UAR", "F1(D)", "Acc.", "UAR"]],
      [("Ours", [[RL[r], sv(r, "dnn", "F1_D"), sv(r, "dnn", "Acc"), sv(r, "dnn", "UAR"), sv(r, "cnn", "F1_D"), sv(r, "cnn", "Acc"),
                  sv(r, "cnn", "UAR")] + ([sv(r, "combined", "F1_D"), sv(r, "combined", "Acc"), sv(r, "combined", "UAR")]
                                         if r in P3 else ["", "", ""]) for r in REPS]),
       ("Paper [1]", [[RL[r], f2(P2[r][0]), f2(P2[r][2]), "–", f2(P2[r][3]), f2(P2[r][5]), "–"]
                      + ([f2(P3[r][0]), f2(P3[r][2]), "–"] if r in P3 else ["", "", ""]) for r in REPS])],
      widths=[1.7] + [1] * 9, merges=[((0, 1), (0, 3)), ((0, 4), (0, 6)), ((0, 7), (0, 9)), ((0, 0), (1, 0))], frac=0.9)
para("<b>Not reproduced.</b> All 18 depression models are close to guessing (UAR 0.42–0.56). The main reasons are: (i) <b>the models learn the speakers, not depression</b> — each training person gives about 64 pieces with the same label, so the easiest thing is to recognise their voice; training accuracy reaches 100 %, and normal speech, which has the most voice information, gives the worst result; (ii) the authors' speaker model and training details are not available; (iii) the paper's score F1(D) can look good even for a useless model — calling everyone depressed already gives 0.41; (iv) the paper's own Table 2 does not add up (F1(C) 0.82 with 58 % accuracy).")

head("6. Extension: Self-Supervised Models and Follow-up Experiments")
MODELS = [("wav2vec2", "wav2vec 2.0"), ("whisper", "Whisper"), ("wavlm", "WavLM")]  # the three models we report
rows = []
for k, n in MODELS:
    cl = J(R / f"ssl/metrics/clf_{k}_speech.json")["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); sm = cl[b]["summary"]
    v = spk[f"{k}|dep-layer"]
    ts = sm["test_segment"]
    rows.append([n, b, f"{ts['Acc']['mean']:.3f}", f"{ts['UAR']['mean']:.3f}", f"{ts['F1_D']['mean']:.3f}",
                 f"{sm['test_participant']['UAR']['mean']:.3f}", f"{v['sine_F1F2F3']['matched_EER']:.1f}"])
wm = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]   # WavLM's best setting
rows.append(["WavLM", "MLP", f"{wm['test_segment']['Acc']['mean']:.3f}", f"<b>{wm['test_segment']['UAR']['mean']:.3f}</b>",
             f"<b>{wm['test_segment']['F1_D']['mean']:.3f}</b>", f"<b>{wm['test_participant']['UAR']['mean']:.3f}</b>", "–"])
para("<b>Features.</b> The paper's features are the GE2E speaker embedding (256 numbers) and FVTC-Formants (a 9 × 101 table). For the extension we used three modern speech models [5], without retraining them: wav2vec 2.0 (wav2vec2-base, 95 M parameters), Whisper (the encoder of whisper-small, 88 M) and WavLM (wavlm-base-plus, 95 M). Each model gives 13 layers of 768 numbers for every 20 ms of audio, and we averaged one layer over the 5-second piece. The layer was chosen with a simple test on validation people only: wav2vec 2.0 layer 12, Whisper layer 10 and WavLM layer 10. This gives 768 numbers per piece (1536 for Whisper, which also keeps the spread over time).")
para("<b>Models.</b> On these features we trained simple classifiers: logistic regression, SVM, random forest and a small neural network (MLP). The classifier that did best on validation was tested once (Table 4).")
table("<b>Table 4.</b> Depression detection with the three frozen speech models (test set, 5-s pieces, mean of 5 runs for RF and MLP). "
      "The classifier is the one chosen on validation; the last row is WavLM's best setting. Acc = accuracy, UAR = balanced accuracy "
      "(0.50 = guessing), F1(D) = F1 of the depressed class. Last column: speaker identification EER (%) on sine-F1F2F3 for an attacker "
      "trained on sine-wave speech.",
      [["Model", "Classifier", "Acc", "UAR (= BA)", "F1(D)", "UAR (person)", "Speaker EER, sine-F1F2F3"]],
      [(None, rows)], widths=[1.6, 1.2, 1, 1.1, 1, 1.2, 1.7], frac=0.85)
para("<b>WavLM was the best model</b> (with the small neural network: UAR 0.550 per piece and 0.569 per person). This is better than the paper's models, but only a little better than guessing. Retraining WavLM fully made it worse (0.44). <b>Privacy is weaker than it looks:</b> an attacker who trains on sine-wave speech can recognise speakers again (EER 8.4–8.9 %, Table 4), and the modern recogniser Whisper understands part of sine-F1F2F3 (88 % of words wrong instead of about 98 %). <b>Extra experiments</b> changed the pitch tool, tried other learning rates and class weights (UAR 0.45–0.51; in 50 of 180 runs the model called everyone depressed), and removed speaker information (UAR 0.49 / 0.50 / 0.50). Removing the speaker information worked — recognising the speaker from the model dropped from 0.23 to 0.05 — but depression detection stayed at guessing. So there is no hidden depression signal behind the speaker information.")

# ------------------------------------------------------------------ Part B
head("Part B — Study B: Speaker and Self-Supervised Features on E-DAIC (Isha Singh)", 0)
head("7. Reference Paper and Pipeline")
para('Dumpala et al. [7] said that depression shows up in the same voice features that speaker-recognition systems use. They describe each 5-second piece either with OpenSMILE IS09 features [11], [14] (general voice measurements) or with an ECAPA-TDNN "voice fingerprint" [13]. A model (LSTM or a multi-kernel CNN, MK-CNN) looks at 16 pieces in a row, and the final decision for each person is a majority vote (depressed or not) or the average predicted PHQ-8 score. On DAIC-WOZ they report BA 0.55/0.56 for OpenSMILE, 0.61/0.63 for ECAPA and 0.65/0.66 for both together. Study B repeats this on E-DAIC and adds new steps (Figure 2).')
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(HERE / "figures/studyB_pipeline.png"), width=Cm(13.5))
para("<b>Figure 2.</b> Study B pipeline. Blue: as in the reference paper; orange: added or changed in this work.", 9, after=4)
para("<b>Data.</b> We used the training and development parts of E-DAIC [12]: 219 people, 65 of them depressed, the same as in the paper. The E-DAIC transcripts also contain other speakers, so we lined up every word with the audio (WhisperX [16]), found out who speaks when (pyannote [17]), and kept only the participant's words (94.4 % of all words). The speech was cut into pieces of about 5 seconds, never in the middle of a word: 18,238 pieces, 26.4 hours.")
para("<b>Features and models.</b> The paper's features are OpenSMILE IS09 (384 numbers) and ECAPA-TDNN (192 numbers). We added two large modern speech models, XLS-R 300M [15] and Whisper-medium, and averaged the output of each layer over time. Their middle layers carry more paralinguistic information [18] (how something is said, not what is said), so we chose the layer with a simple test on validation people only (XLS-R layer 8, Whisper layer 22). The models and training settings are the same as in [7] (LSTM 2 × 128; MK-CNN; Adam, learning rate 5·10⁻⁴, batch 128, 50 epochs). We added <b>5-fold participant-disjoint cross-validation</b> (each person is in only one fold; 3 runs each; the best epoch is picked on 20 % of the training data) and <b>late fusion</b> (each feature gets its own output, and the outputs are averaged). No setting was tuned on the test data.")

head("8. Results")
B1 = [("OpenSMILE (IS09)", "0.588", "0.547", "0.391", "0.600", "0.517", "0.317", "0.55 / 0.56"),
      ("ECAPA-TDNN", "0.556", "0.477", "0.273", "0.531", "0.450", "0.241", "0.61 / 0.63"),
      ("ECAPA + OpenSMILE", "0.578", "0.487", "0.269", "0.551", "0.454", "0.220", "0.65 / 0.66")]
B2 = [("XLS-R (layer 8)", "0.664", "<b>0.611</b>", "0.460", "0.645", "<b>0.580</b>", "0.413", "–"),
      ("Whisper (layer 22)", "0.583", "0.514", "0.328", "0.623", "0.533", "0.329", "–"),
      ("XLS-R + OpenSMILE", "0.662", "0.607", "0.453", "0.650", "0.566", "0.377", "–"),
      ("Whisper + OpenSMILE", "0.616", "0.546", "0.367", "0.635", "0.543", "0.340", "–"),
      ("XLS-R + Whisper", "0.641", "0.583", "0.422", "0.651", "0.577", "0.401", "–")]
table("<b>Table 5.</b> Depression detection (PHQ-8 ≥ 10), 219 participants, 5-fold CV, mean of 3 seeds. BA = balanced accuracy, "
      "F1-D = F1 of the depressed class. Paper values are DAIC-WOZ [7]. Best BA per model in bold.",
      [["Features", "MK-CNN", "", "", "LSTM", "", "", "Paper BA [7]"], ["", "Acc", "BA", "F1-D", "Acc", "BA", "F1-D", "(M / L)"]],
      [("Paper's features", [list(r) for r in B1]), ("Extension", [list(r) for r in B2])],
      widths=[2.3, 1, 1, 1, 1, 1, 1, 1.4], merges=[((0, 1), (0, 3)), ((0, 4), (0, 6)), ((0, 0), (1, 0))], frac=0.88)
C1 = [("OpenSMILE (IS09)", "6.573", "5.317", "6.457", "5.336", "6.87 / 6.82"), ("ECAPA-TDNN", "6.595", "5.317", "6.825", "5.576", "6.35 / 6.31"),
      ("ECAPA + OpenSMILE", "6.428", "5.218", "6.587", "5.427", "6.08 / 6.01")]
C2 = [("XLS-R (layer 8)", "6.135", "4.821", "6.179", "4.900", "–"), ("Whisper (layer 22)", "6.192", "4.969", "6.244", "4.982", "–"),
      ("XLS-R + OpenSMILE", "6.139", "4.922", "6.221", "4.972", "–"), ("Whisper + OpenSMILE", "6.163", "5.048", "6.281", "5.099", "–"),
      ("XLS-R + Whisper", "<b>5.981</b>", "4.832", "<b>6.007</b>", "4.736", "–")]
table("<b>Table 6.</b> PHQ-8 regression (score 0–24), mean of 3 seeds; lower is better. The baseline always predicts the training mean. "
      "Best RMSE per model in bold.",
      [["Features", "MK-CNN", "", "LSTM", "", "Paper RMSE [7]"], ["", "RMSE", "MAE", "RMSE", "MAE", "(M / L)"]],
      [("Paper's features", [list(r) for r in C1]), ("Extension", [list(r) for r in C2]),
       ("Reference", [["Training-mean baseline", "5.997", "5.000", "5.997", "5.000", "–"]])],
      widths=[2.4, 1, 1, 1, 1, 1.5], merges=[((0, 1), (0, 2)), ((0, 3), (0, 4)), ((0, 0), (1, 0))], frac=0.75)
para("<b>Reproduction.</b> OpenSMILE gives the same result as the paper (BA 0.547/0.517 vs 0.55/0.56) and is even better at predicting the PHQ-8 score (RMSE 6.46–6.57 vs 6.82–6.87). ECAPA does not: its BA of 0.45–0.48 is below guessing, so ECAPA + OpenSMILE is also worse than OpenSMILE alone. An ECAPA fingerprint mostly says who is speaking. Because each person is in only one fold, the networks learn the training speakers, which does not help for new people: in 58 % of trainings the best validation result came after the very first epoch. A different dataset version, smaller fingerprints (192 instead of 256 numbers) and unknown details of the authors' folds may also play a part.")
para("<b>Extension.</b> XLS-R is the strongest feature (MK-CNN: BA 0.611, accuracy 0.664, F1-D 0.460), 0.06 BA better than OpenSMILE. XLS-R + Whisper predicts the PHQ-8 score best (RMSE 5.981 / 6.007) and beats both features alone, but it is only as good as always guessing the training average (5.997). Its smaller average error (MAE 4.74 vs 5.00) shows that it can partly rank people by how severe their depression is. Combining features does not always help: XLS-R already contains most of what the others measure, and the differences are smaller than the random variation (BA changes by 0.046 between folds and 0.014 between runs). <b>Design checks:</b> removing the interviewer's speech did not change the average BA (0.538 vs 0.537). Removing each person's average voice helped ECAPA (ECAPA + OpenSMILE 0.539) but lowered the overall average to 0.515, because part of the depression information is in a person's normal voice.")

# ------------------------------------------------------------------ joint
head("9. Integrated Discussion")
para("Both studies agree: speaker features do not work on new people, and modern self-supervised models work best.")
table("<b>Table 7.</b> The two studies side by side (UAR and BA are the same measure; 0.50 = guessing).",
      [["Question", "Study A (DAIC-WOZ, 47 unseen test speakers)", "Study B (E-DAIC, 219 speakers, 5-fold CV)"]],
      [(None, [["Speaker-identity features on new speakers", "GE2E: UAR 0.43–0.47 (below chance)", "ECAPA-TDNN: BA 0.45–0.48 (below chance)"],
               ["Best features", f"WavLM (self-supervised): UAR {WSEG:.2f}", "XLS-R layer 8 (self-supervised): BA 0.611"],
               ["Removing speaker information", "UAR stays ≈ 0.50", "mean BA 0.537 → 0.515"],
               ["Paper's headline claim", "depression results not reproduced", "\"ECAPA / combined is best\" not reproduced"]])],
      widths=[2.4, 3.3, 3.3], frac=1.0)
para('The two studies go in opposite directions — one hides the speaker, the other uses it — but they reach the same answer. Features made to recognise speakers (GE2E, ECAPA) are below guessing on new people, because the models learn the training voices. Modern speech models, using a middle layer chosen on validation data, give the best results in both studies (the numbers cannot be compared directly, because the datasets and test methods differ). Removing speaker information did not uncover a hidden depression signal, so depression and identity are mixed together in these features. Sine-wave speech hides the speaker only from attackers who do not adapt to it.')

head("10. Limitations and Future Work")
para("<b>Limitations.</b> The test groups are small (47 test people in Study A; in Study B, BA changes by 0.046 between folds). The authors' speaker models, cutting rules and folds are not available. The two studies use different datasets and test methods.")
para("<b>Future work — combining the two studies.</b> A simple next step is to run both ideas in <b>one shared setup</b>: the E-DAIC dataset, with Study B's speech pieces and the same 5 folds.")
bullet("Turn these segments into sine-wave speech with Study A's synthesis code.", "1.")
bullet("Train Study B's best detector (XLS-R layer 8 + MK-CNN) on normal speech and on sine-wave speech.", "2.")
bullet("Run Study A's speaker-identification test (an attacker trained on sine-wave speech) on the same features.", "3.")
para('This answers our shared question on one dataset: how much depression accuracy we lose when the speaker is hidden, and how well the speaker is really hidden. All the code for this already exists in the two studies.')

head("11. Conclusion")
para("We carefully rebuilt two published methods. <b>Study A</b> got the same privacy results as the paper, but not its depression results: on new people every model is close to guessing, because the models learn the speakers. <b>Study B</b> got the same result as the paper for OpenSMILE, but the ECAPA speaker features did not work on new people; a modern XLS-R layer raised BA from 0.48 to 0.61. Both studies show that a person's identity is much stronger than depression in these speech features. So models must always be tested on new speakers, and modern self-supervised speech models are the most promising way forward.")

REFS = [
    "S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte and S. Oore, \"Sine-wave speech and privacy-preserving depression detection,\" in Proc. SMM, 2021.",
    "Z. Huang, J. Epps and D. Joachim, \"Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,\" in Proc. ICASSP, 2020.",
    "J. Gratch et al., \"The distress analysis interview corpus of human and computer interviews,\" in Proc. LREC, 2014.",
    "L. Wan, Q. Wang, A. Papir and I. L. Moreno, \"Generalized end-to-end loss for speaker verification,\" in Proc. ICASSP, 2018.",
    "A. Baevski et al., \"wav2vec 2.0,\" NeurIPS 2020; S. Chen et al., \"WavLM,\" JSTSP 2022; A. Radford et al., \"Whisper,\" ICML 2023.",
    "V. Ravi, J. Wang, J. Flint and A. Alwan, \"A step towards preserving speakers' identity while detecting depression via speaker disentanglement,\" in Proc. INTERSPEECH, 2022.",
    "S. H. Dumpala, K. Dikaios, S. Rodriguez et al., \"Manifestation of depression in speech overlaps with characteristics used to represent and recognize speaker identity,\" Scientific Reports, 13:11155, 2023.",
    "World Health Organization, \"Depressive disorder (depression),\" fact sheet, 2023.",
    "K. Kroenke, T. W. Strine, R. L. Spitzer et al., \"The PHQ-8 as a measure of current depression in the general population,\" J. Affective Disorders, 114(1–3):163–173, 2009.",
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
head("References")
for i, t in enumerate(REFS, 1):
    p = para(f"[{i}]\t{t}", 8.5, "left", 1, indent=0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8); p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8)); p.paragraph_format.line_spacing = 1.0

doc.core_properties.title = "Speech, Identity, and Depression — End-Semester Report (Study A + Study B)"
doc.core_properties.author = "Komal Singh, Isha Singh"
doc.save(OUT)
print("wrote", OUT)

with tempfile.TemporaryDirectory(dir=HERE) as td:
    shutil.copy(OUT, Path(td) / OUT.name)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", td, str(Path(td) / OUT.name)],
                   check=True, capture_output=True, timeout=600)
    shutil.copy(Path(td) / OUT.with_suffix(".pdf").name, OUT.with_suffix(".pdf"))
print("wrote", OUT.with_suffix(".pdf"))
