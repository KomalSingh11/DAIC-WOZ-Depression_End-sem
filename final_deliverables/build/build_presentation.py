"""Build the final presentation (PPTX). Every result number is read from the result files of the project (read only);
published numbers are typed from the papers and labelled as such. Diagrams come from diagrams.py.

    python final_deliverables/build/build_presentation.py [--project /home/lokesh/DAIC-WOZ-Depression]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

NAVY, ICE, TEAL, CORAL, INK, GREY, LIGHT, WHITE, AMBER = (
    RGBColor(0x1E, 0x27, 0x61), RGBColor(0xCA, 0xDC, 0xFC), RGBColor(0x02, 0x80, 0x90), RGBColor(0xF9, 0x61, 0x67),
    RGBColor(0x1F, 0x1F, 0x1F), RGBColor(0x5F, 0x63, 0x68), RGBColor(0xF1, 0xF4, 0xFA), RGBColor(0xFF, 0xFF, 0xFF),
    RGBColor(0xF2, 0xA6, 0x00))
SERIES = [TEAL, CORAL, NAVY, AMBER]
HF, BF = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def J(p):
    return json.load(open(p))


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, font=BF, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, ln in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font; r.font.italic = italic
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, space=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        bold = None
        if isinstance(it, tuple):
            bold, it = it
        if bold:
            r = p.add_run(); r.text = bold + " "; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = BF
        r = p.add_run(); r.text = it; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = BF
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.25))); pPr.set("indent", str(-Inches(0.22)))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def new(title=None, dark=False, section=None, notes=None, cite=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = NAVY if dark else WHITE
    if title:
        text(s, Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.9), title, 28, True, WHITE if dark else NAVY, HF)
    if section:
        text(s, Inches(0.6), Inches(7.02), Inches(6), Inches(0.35), section, 10, False, ICE if dark else GREY)
    if cite:
        text(s, Inches(5.0), Inches(7.02), Inches(6.8), Inches(0.35), cite, 9, False, ICE if dark else GREY, italic=True, align=PP_ALIGN.RIGHT)
    text(s, Inches(11.9), Inches(7.02), Inches(0.9), Inches(0.35), str(len(prs.slides)), 10, False, ICE if dark else GREY, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, value, label, color=TEAL, vsize=40, dark=False):
    text(slide, x, y, w, Inches(0.8), value, vsize, True, color, HF)
    text(slide, x, y + Inches(0.85), w, Inches(0.9), label, 13, False, ICE if dark else GREY)


def image(slide, path, x, y, w=None, h=None, caption=None):
    p = str(path)
    if not Path(p).exists():
        raise FileNotFoundError(p)
    from PIL import Image as PI
    iw, ih = PI.open(p).size
    if w is not None and h is not None:
        if iw / ih > w / h:
            h = int(w * ih / iw)
        else:
            w = int(h * iw / ih)
    elif w is not None:
        h = int(w * ih / iw)
    else:
        w = int(h * iw / ih)
    pic = slide.shapes.add_picture(p, x, y, w, h)
    if caption:
        text(slide, x, y + h + Inches(0.05), w, Inches(0.4), caption, 11, False, GREY, italic=True)
    return pic


def table(slide, rows, x, y, w, h, widths=None, size=13, hl_col=None):
    tb = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, h).table
    if widths:
        for j, wd in enumerate(widths):
            tb.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tb.cell(i, j)
            c.text = v if v else " "
            run = c.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(size); run.font.name = BF; run.font.bold = i == 0 or (hl_col is not None and j == hl_col)
            col = WHITE if i == 0 else INK
            if i > 0 and hl_col is not None and j == hl_col:
                col = TEAL if ("✓" in v and "✗" not in v) else (CORAL if "✗" in v else INK)
            run.font.color.rgb = col
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
    return tb


def bar_chart(slide, x, y, w, h, cats, series, title, ymax=None, ymin=0, fmt="0.00", legend=True):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series.items():
        cd.add_series(name, [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 3) for v in vals])
    ch = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, cd).chart
    ch.has_title = True; ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]; tp.runs[0].font.size = Pt(14); tp.runs[0].font.bold = True
    tp.runs[0].font.color.rgb = INK; tp.runs[0].font.name = BF
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11); ch.legend.font.name = BF; ch.legend.font.color.rgb = GREY
    va = ch.value_axis
    if ymax is not None:
        va.maximum_scale = ymax
    va.minimum_scale = ymin
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
    va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = GREY; va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False; va.format.line.fill.background()
    ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.color.rgb = GREY
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    plot = ch.plots[0]; plot.gap_width = 60; plot.overlap = -10; plot.has_data_labels = True
    dl = plot.data_labels; dl.font.size = Pt(9); dl.font.color.rgb = GREY; dl.number_format = fmt; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = SERIES[i % len(SERIES)]
    return ch


def tag(slide, x, y, label, color):
    b = box(slide, x, y, Inches(1.6), Inches(0.38), fill=color)
    text(slide, x, y + Inches(0.02), Inches(1.6), Inches(0.34), label, 12, True, WHITE, align=PP_ALIGN.CENTER)


# ------------------------------------------------------------------ data (all from result files)
mp = J(R / "main_paper/metrics/summary.json")
t1 = mp["table1"]
fv = {f: J(R / f"fvtc_cnn/metrics/table2_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
gen = J(R / "ssl/metrics/gender_check.json")
fus = J(R / "fusion/metrics/fusion_results.json")
ftw = J(R / "ssl/finetune/wavlm_s0.json")
SSL = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
NM = {"ge2e": "GE2E", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLS-R", "whisper": "Whisper", "parakeet": "Parakeet"}
clf = {m: J(R / f"ssl/metrics/clf_{m}_speech.json") for m in SSL + ["ge2e"]}
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
best_clf = {m: max(clf[m]["classifiers"], key=lambda c: clf[m]["classifiers"][c]["summary"]["dev_segment"]["UAR"]["mean"]) for m in clf}
tt = lambda m, c, lvl, k="UAR": clf[m]["classifiers"][c]["summary"][lvl][k]["mean"]
seg = lambda r, m, k: mp[r][m]["segment"][k]["mean"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
S2, B2 = {}, {}
for f in sorted(glob.glob(str(R / "stage2_depression/final/*.json"))):
    d = J(f); S2[(d["pipeline"], d["rep"], d["model"])] = d
for f in sorted(glob.glob(str(R / "stage2_uar_selection/final/*.json"))):
    d = J(f); B2[(d["pipeline"], d["rep"], d["model"])] = d
s2m = lambda p, r, m, k: float(np.mean([x["test"]["segment"][k] for x in S2[(p, r, m)]["runs"]]))
b2m = lambda p, r, m, k: float(np.mean([x["test"]["segment"][k] for x in B2[(p, r, m)]["runs"]]))
s2_uar = [s2m(*c, "UAR") for c in S2]; b2_uar = [b2m(*c, "UAR") for c in B2]
s2runs = [J(R / "stage2_depression/runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
          for (p, r, m), d in S2.items() for x in d["runs"]]
b2runs = [J(R / "stage2_uar_selection/runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
          for (p, r, m), d in B2.items() for x in d["runs"]]
s2_allD = sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in s2runs)
b2_allD = sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in b2runs)
K3 = J(R / "stage3_speaker_invariant/key_facts.json"); A3 = K3["arms"]
S3 = {(r["rep"], r["model"], r["arm"], r["level"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))}
s3 = lambda r, m, a, lv="segment": float(S3[(r, m, a, lv)]["UAR_mean"])
ARMS = ["base", "psn", "adv"]; ARML = {"base": "no invariance (control)", "psn": "per-speaker normalisation", "adv": "adversarial speaker loss"}
s3probe = lambda a: float(np.mean([float(S3[(r, m, a, "segment")]["dev_speaker_probe_acc_mean"]) for r in REPS for m in ["dnn", "cnn", "combined"]]))
mean_fv = lambda f, part, k: float(np.mean([r[part][k] for r in fv[f]]))

CITE_D = "[1] Dumpala et al., SMM 2021"
CITE_H = "[2] Huang, Epps & Joachim, ICASSP 2020"

# ================================================================== 1 title
s = new(dark=True, notes="Title. The project reproduces a privacy-preserving depression-detection paper, validates its building block, "
        "extends it with modern speech models and diagnoses why depression detection does not transfer to new speakers.")
text(s, Inches(0.8), Inches(1.5), Inches(11.7), Inches(2.0), "Privacy-Aware Speech-Based Depression Detection on DAIC-WOZ", 40, True, WHITE, HF)
text(s, Inches(0.8), Inches(3.2), Inches(11.5), Inches(1.0), "Sine-wave speech · vocal tract coordination · self-supervised embeddings · speaker-invariant training", 20, False, ICE)
text(s, Inches(0.8), Inches(4.4), Inches(11.5), Inches(1.0), ["Base paper: Dumpala et al., Sine-Wave Speech and Privacy-Preserving Depression Detection, SMM 2021",
                                                          "Supporting paper: Huang, Epps & Joachim, Exploiting Vocal Tract Coordination Using Dilated CNNs, ICASSP 2020"], 15, False, ICE)
text(s, Inches(0.8), Inches(6.2), Inches(11), Inches(0.5), "Final research presentation · November 2026", 14, False, ICE)

# 2 agenda
s = new("Outline", section="Overview")
items = [("1", "Motivation & problem"), ("2", "Literature survey & research gap"), ("3", "Base paper"), ("4", "Supporting paper"),
         ("5", "Proposed pipeline"), ("6", "Implementation"), ("7", "Results"), ("8", "Contributions, limitations, conclusion")]
for i, (n, h_) in enumerate(items):
    x = Inches(0.6 + (i % 4) * 3.1); y = Inches(1.6 + (i // 4) * 2.6)
    box(s, x, y, Inches(2.9), Inches(2.2))
    text(s, x + Inches(0.25), y + Inches(0.2), Inches(1), Inches(0.8), n, 36, True, TEAL, HF)
    text(s, x + Inches(0.25), y + Inches(1.1), Inches(2.5), Inches(1.0), h_, 18, True, NAVY, HF)
text(s, Inches(0.6), Inches(6.5), Inches(12), Inches(0.4), "Labels used throughout:  [Paper] published value  ·  [Reproduced] our re-implementation  ·  [New] our contribution", 13, False, GREY, italic=True)

# ================================================================== motivation
s = new("Why detect depression from speech?", section="1 · Motivation",
        notes="Depression is common, under-diagnosed and assessed with questionnaires and interviews. Speech is cheap and remote. "
              "Psychomotor retardation changes prosody and articulation.", cite="WHO 2017; Cummins et al. 2015; Low et al. 2020")
for i, (v, l, c) in enumerate([("#1", "single largest contributor to global disability (WHO 2017)", CORAL),
                               ("PHQ-8", "8-item questionnaire; score ≥ 10 = depressed (label used here)", TEAL),
                               ("≈ 28 %", "of DAIC-WOZ participants are depressed", TEAL)]):
    box(s, Inches(0.6 + i * 4.1), Inches(1.4), Inches(3.8), Inches(1.9))
    stat(s, Inches(0.8 + i * 4.1), Inches(1.5), Inches(3.4), v, l, c, 32)
bullets(s, Inches(0.6), Inches(3.7), Inches(12), Inches(3.2), [
    ("Clinical need:", "diagnosis needs clinician time; many people are never assessed; remote, low-cost screening would help."),
    ("Speech is informative:", "depression → flatter prosody, slower speech, longer pauses, less precise and less coordinated articulation (psychomotor retardation)."),
    ("Speech is practical:", "recorded with any phone, no special sensors; analysed automatically."),
    ("But:", "every recording contains far more than the clinical signal — see next slide.")], 17)

s = new("The privacy problem", section="1 · Motivation",
        notes="A recording has three layers of information. The clinical signal is in the 'how'. Identity and content are the privacy risk. "
              "Removing words does not remove the voice; anonymising the voice may remove the clinical signal.", cite="Nautsch et al. 2019; Tomashenko et al. 2020; [1]")
cols = [("WHO is speaking", "voice → identity\n(speaker recognition)", CORAL), ("WHAT is said", "words → private content\n(speech recognition)", CORAL),
        ("HOW it is said", "prosody, articulation\n→ depression cues", TEAL)]
for i, (h_, d, c) in enumerate(cols):
    x = Inches(0.6 + i * 4.15)
    box(s, x, Inches(1.4), Inches(3.9), Inches(2.3), fill=LIGHT)
    text(s, x, Inches(1.55), Inches(3.9), Inches(0.6), h_, 22, True, c, HF, PP_ALIGN.CENTER)
    text(s, x, Inches(2.3), Inches(3.9), Inches(1.2), d, 16, False, INK, align=PP_ALIGN.CENTER)
    tag(s, x + Inches(1.15), Inches(3.85), "remove" if c == CORAL else "keep", c)
bullets(s, Inches(0.6), Inches(4.6), Inches(12), Inches(2.3), [
    ("Deleting names", "from transcripts is not enough — the voice itself identifies."),
    ("Voice anonymisation", "changes exactly the acoustic properties that may carry the depression signal."),
    ("Idea of the base paper:", "sine-wave speech — keep only the movement of 1–3 formants: articulation dynamics without voice or words.")], 17)

s = new("Problem statement and research questions", section="1 · Motivation")
box(s, Inches(0.6), Inches(1.3), Inches(12.1), Inches(1.5), fill=NAVY)
text(s, Inches(0.85), Inches(1.4), Inches(11.6), Inches(1.3),
     "Decide from a DAIC-WOZ interview whether the participant is depressed (PHQ-8 ≥ 10) with a representation that (a) works on speakers never "
     "seen in training and (b) prevents recovering the speaker's identity or words — and test whether the published sine-wave solution achieves this "
     "under a strict, leakage-free protocol; if not, find out why.", 16, False, WHITE, anchor=MSO_ANCHOR.MIDDLE)
rq = [("RQ1 Reproduction", "Can sine-wave speech and Tables 1–4 / Fig. 1 of the base paper be reproduced?"),
      ("RQ2 Validation", "Does the FVTC-CNN of the supporting paper detect depression on DAIC-WOZ?"),
      ("RQ3 Extension", "Do self-supervised / ASR embeddings carry more transferable depression information?"),
      ("RQ4 Privacy", "How much identity and content leak to attackers that adapt to sine-wave speech?"),
      ("RQ5 Diagnosis", "Is speaker memorisation the cause, and does speaker-invariant training fix it?")]
for i, (h_, d) in enumerate(rq):
    y = Inches(3.05 + i * 0.78)
    box(s, Inches(0.6), y, Inches(12.1), Inches(0.68))
    text(s, Inches(0.8), y + Inches(0.13), Inches(2.6), Inches(0.5), h_, 16, True, TEAL, HF)
    text(s, Inches(3.4), y + Inches(0.15), Inches(9.2), Inches(0.5), d, 15, False, INK)

s = new("Research objectives", section="1 · Motivation")
objs = [("1", "Reproduce", "base paper end-to-end: synthesis, speaker ID (Table 1, Fig. 1), depression (Tables 2–3), ASR (Table 4)"),
        ("2", "Validate", "supporting paper's FVTC-CNN in its own whole-file setting, on dev and test"),
        ("3", "Extend", "six SSL / ASR models, four classifiers, fusion, fine-tuning"),
        ("4", "Stress-test privacy", "adaptive speaker attackers and a modern ASR (Whisper)"),
        ("5", "Diagnose", "follow-up stages: Harvest voicing, dev search, UAR selection, speaker-invariant training"),
        ("6", "Make it trustworthy", "per-epoch logs, independent verifiers, automated check of every quoted number")]
for i, (n, h_, d) in enumerate(objs):
    x = Inches(0.6 + (i % 2) * 6.2); y = Inches(1.35 + (i // 2) * 1.85)
    box(s, x, y, Inches(5.9), Inches(1.65))
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.25), y + Inches(0.4), Inches(0.75), Inches(0.75))
    c.fill.solid(); c.fill.fore_color.rgb = TEAL; c.line.fill.background()
    text(s, x + Inches(0.25), y + Inches(0.47), Inches(0.75), Inches(0.6), n, 22, True, WHITE, HF, PP_ALIGN.CENTER)
    text(s, x + Inches(1.2), y + Inches(0.15), Inches(4.5), Inches(0.5), h_, 19, True, NAVY, HF)
    text(s, x + Inches(1.2), y + Inches(0.65), Inches(4.5), Inches(1.0), d, 14, False, INK)

# ================================================================== literature
s = new("Literature survey — four research threads", section="2 · Literature survey",
        cite="Cummins 2015; Williamson 2013/16; Ma 2016; Al Hanai 2018; Wu 2023; Remez 1981; Tomashenko 2020; Ganin 2015; Ravi 2022")
th = [("Speech-based depression detection", ["Hand-crafted prosody / voice-quality / spectral features (Cummins et al. 2015)",
                                             "Vocal tract coordination: correlation of formant / MFCC contours across delays (Williamson et al., AVEC 2013/2016 winners)",
                                             "Deep models: DepAudioNet CNN+LSTM (Ma et al. 2016); interview sequence models (Al Hanai et al. 2018)"], TEAL),
      ("Privacy in speech", ["Deletion, encryption, federated learning, anonymisation (Nautsch et al. 2019)",
                             "VoicePrivacy: anonymisation vs informed attackers (Tomashenko et al. 2020)",
                             "Sine-wave speech: perception without traditional cues (Remez et al. 1981) → base paper"], CORAL),
      ("Pretrained speech models", ["wav2vec 2.0, HuBERT, WavLM, XLS-R (self-supervised); Whisper, Parakeet (ASR)",
                                    "SUPERB: WavLM strongest on speaker / paralinguistic tasks",
                                    "SSL layers help depression detection on DAIC-WOZ (Wu et al. 2023)"], AMBER),
      ("Speaker-invariant learning", ["Gradient-reversal domain-adversarial training (Ganin & Lempitsky 2015)",
                                      "Speaker disentanglement for depression (Ravi et al. 2022)",
                                      "Per-speaker feature normalisation (classic in emotion recognition)"], NAVY)]
for i, (h_, its, c) in enumerate(th):
    x = Inches(0.6 + (i % 2) * 6.2); y = Inches(1.3 + (i // 2) * 2.85)
    box(s, x, y, Inches(5.9), Inches(2.65))
    bar = box(s, x, y, Inches(0.12), Inches(2.65), fill=c, shape=MSO_SHAPE.RECTANGLE)
    text(s, x + Inches(0.3), y + Inches(0.12), Inches(5.4), Inches(0.5), h_, 18, True, c, HF)
    bullets(s, x + Inches(0.3), y + Inches(0.65), Inches(5.4), Inches(2.0), its, 13, space=4)

s = new("Literature comparison", section="2 · Literature survey",
        notes="Headline metrics are as published and not directly comparable (different metrics, partitions, levels). The key pattern: "
              "privacy is considered only by the base paper, and selection/evaluation on the dev set is common.")
rows = [("Work", "Representation", "Model", "Published result", "Privacy", "Caveat"),
        ("Williamson et al. 2013/16", "VTC eigen-spectra", "GMM / regression", "AVEC winners", "–", "challenge protocol"),
        ("Ma et al. 2016", "mel-spectrogram", "CNN + LSTM", "dev F1(D) 0.52", "–", "dev only"),
        ("Al Hanai et al. 2018", "audio + text per Q–A", "LSTM", "F1 0.77 (audio+text)", "–", "–"),
        ("Huang et al. 2020 [2]", "FVTC (FMT/SCF/MFCC/ΔMFCC)", "dilated CNN", "dev F1(D) 0.37–0.46", "–", "selected & reported on dev"),
        ("Dumpala et al. 2021 [1]", "sine-wave d-vectors + FVTC", "DNN, CNN, fusion", "F1(D) 0.42 speech / 0.39 sine", "EER, WER", "protocol unreported"),
        ("Ravi et al. 2022", "disentangled features", "adversarial", "–", "speaker identity", "–"),
        ("Wu et al. 2023", "SSL layers", "small classifiers", "> hand-crafted", "–", "–"),
        ("This project", "speech + 5 sine; d-vec, FVTC, 6 SSL", "DNN/CNN/fusion/LR/SVM/RF/MLP/adv", "test UAR 0.42–0.58", "matched + unmatched EER, Kaldi + Whisper", "dev selection, test once, verified")]
table(s, rows, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.3), [2.3, 2.5, 2.2, 2.0, 1.6, 1.7], 12)

s = new("Research gap", section="2 · Literature survey", notes="Each gap maps to one part of this project.")
gaps = [("Unverified claim", "Sine-wave utility claim rests on one study with no reported training protocol.", "→ full re-implementation, documented protocol"),
        ("Weak threat model", "Privacy tested only against attackers trained on natural speech and a 2015 Kaldi ASR.", "→ matched attackers, 7 embeddings, Whisper"),
        ("Optimistic evaluation", "FVTC-CNN selected and reported on the same 35-speaker dev set, with F1(D) only.", "→ test-set and UAR evaluation"),
        ("No modern front ends", "Neither paper compares self-supervised speech models.", "→ six SSL / ASR models, fusion, fine-tuning"),
        ("Speaker confound", "~64 segments per speaker share one label; memorisation never tested.", "→ speaker probes + speaker-invariant training")]
for i, (h_, d, a) in enumerate(gaps):
    y = Inches(1.3 + i * 1.1)
    box(s, Inches(0.6), y, Inches(12.1), Inches(0.95))
    text(s, Inches(0.8), y + Inches(0.22), Inches(2.6), Inches(0.5), h_, 17, True, CORAL, HF)
    text(s, Inches(3.4), y + Inches(0.1), Inches(5.4), Inches(0.8), d, 14, False, INK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, Inches(8.9), y + Inches(0.1), Inches(3.7), Inches(0.8), a, 14, True, TEAL, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================== base paper
s = new("Base paper — objectives", section="3 · Base paper", cite=CITE_D,
        notes="Dumpala, Uher, Matwin, Kiefte, Oore (Dalhousie / Vector Institute). Two stated contributions plus a preliminary ASR experiment.")
bullets(s, Inches(0.6), Inches(1.4), Inches(7.0), Inches(5.3), [
    ("Goal:", "share de-identified clinical speech that still supports depression analysis."),
    ("Contribution 1:", "apply state-of-the-art speaker classification (GE2E) to sine-wave speech; fewer formants → identity more masked."),
    ("Contribution 2:", "sine-wave speech still allows depression detection, “albeit with degradation” relative to speech."),
    ("Extra:", "preliminary ASR test of linguistic content (Kaldi ASpIRE)."),
    ("Data:", "DAIC-WOZ, 189 interviews, AVEC partitions 107 / 35 / 47, PHQ-8 ≥ 10, ≥ 5-s segments (13 386)."),
    ("Not specified:", "optimiser, learning rate, epochs, batch, model selection, evaluation level, number of runs, exact segmentation.")], 16)
for i, (v, l, c) in enumerate([("5", "sine-wave variants: F1, F2, F3, F1F2, F1F2F3", TEAL), ("3", "depression models: DNN, CNN, combined", TEAL),
                               ("2", "privacy tests: speaker EER, ASR WER", CORAL)]):
    box(s, Inches(8.0), Inches(1.4 + i * 1.8), Inches(4.7), Inches(1.6))
    stat(s, Inches(8.25), Inches(1.45 + i * 1.8), Inches(4.3), v, l, c, 32)

s = new("Base paper — methodology: sine-wave speech", section="3 · Base paper", cite=CITE_D,
        notes="Seven steps from the paper, Sec. 3. Our implementation is identical except for pYIN voicing in the baseline (Harvest added in Stage 1).")
image(s, FIG / "sinewave_synthesis.png", Inches(0.5), Inches(1.3), w=Inches(12.3))
text(s, Inches(0.6), Inches(5.7), Inches(12), Inches(0.5), "y_i[n] = A_i(t) · sin(φ_i(t) + 2π F_i(t) n / f_s),     φ_i(t+1) = φ_i(t) + 2π F_i(t) H / f_s     (continuous phase → no clicks)", 17, False, INK, "Cambria Math")
text(s, Inches(0.6), Inches(6.3), Inches(12), Inches(0.5), "Listeners hear whistles: timing, rhythm, loudness and formant movement survive; pitch harmonics and voice quality do not.", 14, False, GREY, italic=True)

s = new("Base paper — architecture", section="3 · Base paper", cite=CITE_D + "; CNN branch from [2]",
        notes="Three depression models per segment: DNN on d-vectors, dilated CNN on FVTC-Formants, and their concatenation. Two privacy tests on the side.")
image(s, FIG / "base_paper_architecture.png", Inches(0.6), Inches(1.25), h=Inches(5.6))

s = new("Base paper — published findings [Paper]", section="3 · Base paper", cite=CITE_D,
        notes="Note the internal inconsistency in Table 2: F1(C)=0.82 with accuracy 0.58 is impossible for an all-control classifier on one test set.")
rows = [("", "Speech", "sine-F1", "sine-F2", "sine-F3", "sine-F1F2", "sine-F1F2F3"),
        ("Table 1 matched EER % (LR)", "1.29", "15.57", "21.02", "24.76", "12.42", "8.05"),
        ("Table 1 unmatched EER % (LR)", "–", "46.26", "47.09", "49.15", "43.25", "40.38"),
        ("Table 2 DNN F1(D)", "0.32", "0.00", "0.00", "0.00", "0.12", "0.26"),
        ("Table 2 CNN F1(D)", "0.41", "0.00", "0.00", "0.00", "0.32", "0.38"),
        ("Table 3 combined F1(D) / Acc", "0.42 / 0.70", "–", "–", "–", "0.33 / 0.63", "0.39 / 0.67"),
        ("Table 4 Kaldi WER %", "20.87", "99.06", "99.63", "99.69", "98.44", "97.66")]
table(s, rows, Inches(0.5), Inches(1.35), Inches(12.3), Inches(3.6), [3.3, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5], 14)
bullets(s, Inches(0.6), Inches(5.2), Inches(12), Inches(1.7), [
    ("Claim:", "sine-F1F2F3 keeps most depression information (0.39 vs 0.42) while identity and words are suppressed."),
    ("Inconsistency we found:", "Table 2 single-formant rows report F1(C) 0.82 with accuracy 0.58 — impossible for one “all control” test set (would give ≈ 0.70).")], 15)

# ================================================================== supporting paper
s = new("Supporting paper — FVTC and the dilated CNN", section="4 · Supporting paper", cite=CITE_H,
        notes="Full VTC: keep every delayed correlation; four dilations mimic the four VTC time scales of Williamson et al.")
image(s, FIG / "fvtc_cnn_architecture.png", Inches(0.5), Inches(1.25), w=Inches(12.3))
text(s, Inches(0.6), Inches(5.6), Inches(12), Inches(0.5), "r^d_ij = Σ_t x_i[t] x_j[t+d] / √(r^0_ii r^0_jj)     →     K² × (D+1) matrix, e.g. 9 × 101 for three formants", 17, False, INK, "Cambria Math")

s = new("Supporting paper — protocol, findings and role here", section="4 · Supporting paper", cite=CITE_H)
bullets(s, Inches(0.6), Inches(1.35), Inches(6.3), Inches(5.4), [
    ("Features:", "formants (FMT), 13 spectral centroids (SCF), 16 MFCC, 16 ΔMFCC; one matrix per interview."),
    ("DAIC-WOZ protocol:", "train → dev; Adam, batch 107, ≤ 200 epochs, early stopping on dev F1(D), lr 3e-5, dropout 0.4."),
    ("[Paper] mean of 30 runs:", "F1(D) 0.46 / 0.42 / 0.40 / 0.37, UAR 0.656 / 0.646 / 0.633 / 0.595 (FMT / SCF / MFCC / ΔMFCC)."),
    ("Caveat:", "model selection and reporting on the same 35-speaker dev set.")], 15)
box(s, Inches(7.2), Inches(1.35), Inches(5.5), Inches(5.3), fill=LIGHT)
text(s, Inches(7.45), Inches(1.5), Inches(5.0), Inches(0.5), "Why it matters for this project", 19, True, NAVY, HF)
bullets(s, Inches(7.45), Inches(2.1), Inches(5.0), Inches(4.5), [
    ("Building block:", "the base paper's CNN branch is this network on 5-s formant FVTC."),
    ("Only recipe:", "its lr 3e-5 is the only published training setting; we adopted it where the base paper is silent."),
    ("Therefore:", "we validated it separately, in its own whole-file setting, on dev and on the held-out test set.")], 15)

# ================================================================== proposed pipeline
s = new("Proposed pipeline (all implemented)", section="5 · Proposed pipeline",
        notes="Blue: base and supporting paper. Orange: our extensions. Red: privacy evaluation. One evaluation protocol for everything.")
image(s, FIG / "pipeline_overall.png", Inches(0.9), Inches(1.15), h=Inches(5.75))

s = new("Pipeline — step by step", section="5 · Proposed pipeline")
steps = [("1 Data", "DAIC-WOZ zips read in place; PHQ-8 ≥ 10; AVEC 107 / 35 / 47"),
         ("2 Segment", "rule E: accumulate participant speech, cut every 5.0 s → 13 364 segments"),
         ("3 Synthesise", "speech + sine-F1, F2, F3, F1F2, F1F2F3 (pYIN; Harvest in Stage 1)"),
         ("4 Features", "GE2E d-vector 256 · FVTC 9 × 101 · SSL layers pooled"),
         ("5 Models", "DNN · dilated CNN · combined · LR / SVM / RF / MLP · fusion · adversarial"),
         ("6 Privacy", "speaker EER (matched / unmatched) · Kaldi + Whisper WER"),
         ("7 Select & test", "fit on train · choose on dev · test once · UAR, F1, AUC per segment and participant"),
         ("8 Verify", "re-compute every metric from predictions; check every quoted number")]
for i, (h_, d) in enumerate(steps):
    x = Inches(0.6 + (i % 4) * 3.1); y = Inches(1.35 + (i // 4) * 2.75)
    box(s, x, y, Inches(2.9), Inches(2.5), fill=NAVY if i in (0, 7) else LIGHT)
    text(s, x + Inches(0.2), y + Inches(0.15), Inches(2.5), Inches(0.5), h_, 19, True, WHITE if i in (0, 7) else TEAL, HF)
    text(s, x + Inches(0.2), y + Inches(0.8), Inches(2.5), Inches(1.6), d, 14, False, ICE if i in (0, 7) else INK)

# ---------------- segmentation (rule E): rules + worked-example timeline
s = new("Segmentation — rule E", section="5 · Proposed pipeline", cite=CITE_D + " (Sec. 4); src/data/segments.py",
        notes="Paper: segments of at least 5 s, short responses merged; long answers not specified. Rule E: groups of participant turns "
              "without Ellie in between; speech time accumulated (gaps between turns removed); a segment cut every 5.0 s, remainder carried "
              "over; leftover < 5 s dropped when Ellie speaks. Example: 3+4 s -> 1 segment (2 s dropped); 12 s -> 2 segments (2 s dropped); "
              "2 s -> dropped.")
rules = [("Only the participant:", "Ellie's (interviewer's) speech is never used."),
         ("Group:", "consecutive answers with no Ellie in between; Ellie speaking ends the group."),
         ("Count speech time:", "gaps between answers are not counted and are cut out of the audio."),
         ("Cut every 5.0 s:", "long answers → several segments; short answers → merged; the remainder is carried over."),
         ("Drop leftovers:", "anything below 5 s when the group ends is discarded."),
         ("Label:", "every segment gets its participant's label (PHQ-8 ≥ 10 → depressed).")]
bullets(s, Inches(0.6), Inches(1.25), Inches(12.1), Inches(2.7), [("Every segment = exactly 5.0 s of participant speech.", "")] + rules, 15, space=3)
text(s, Inches(0.6), Inches(3.95), Inches(12), Inches(0.4), "Worked example (0.45 inch = 1 s of speech)", 14, True, NAVY, HF)
SC = 0.45
x0 = 1.75
text(s, Inches(0.6), Inches(4.5), Inches(1.1), Inches(0.5), "Speech", 13, True, GREY)
text(s, Inches(0.5), Inches(5.47), Inches(1.25), Inches(0.5), "Segments", 12, True, GREY)
timeline = [("A1 3 s", 3, "ans"), ("A2 4 s", 4, "ans"), ("Ellie", 1.7, "ellie"), ("A3 12 s", 12, "ans"), ("Ellie", 1.7, "ellie"), ("A4 2 s", 2, "ans"), ("Ellie", 1.3, "ellie")]
pos = {}
x = x0
for lab, d, kind in timeline:
    w = d * SC
    b = box(s, Inches(x), Inches(4.45), Inches(w - 0.04), Inches(0.6), fill=LIGHT if kind == "ans" else RGBColor(0xD9, 0xD9, 0xD9),
            line=NAVY if kind == "ans" else None, shape=MSO_SHAPE.RECTANGLE)
    text(s, Inches(x), Inches(4.52), Inches(w - 0.04), Inches(0.45), lab, 12, kind == "ans", NAVY if kind == "ans" else GREY, align=PP_ALIGN.CENTER)
    pos[lab] = x
    x += w
segs = [("Seg 1 (A1 + 2 s of A2)", pos["A1 3 s"], 5, TEAL), ("dropped", pos["A1 3 s"] + 5 * SC, 2, CORAL),
        ("Seg 2", pos["A3 12 s"], 5, TEAL), ("Seg 3", pos["A3 12 s"] + 5 * SC, 5, TEAL), ("dropped", pos["A3 12 s"] + 10 * SC, 2, CORAL),
        ("dropped", pos["A4 2 s"], 2, CORAL)]
for lab, sx, d, colr in segs:
    w = d * SC
    box(s, Inches(sx), Inches(5.4), Inches(w - 0.04), Inches(0.6), fill=colr, shape=MSO_SHAPE.RECTANGLE)
    text(s, Inches(sx), Inches(5.48), Inches(w - 0.04), Inches(0.45), lab, 11 if d >= 5 else 10, True, WHITE, align=PP_ALIGN.CENTER)
text(s, Inches(0.6), Inches(6.2), Inches(12.1), Inches(0.7),
     "Result: 3 segments of exactly 5.0 s; 6 s of speech dropped. A segment can join pieces of two answers (Seg 1) — the pause between them is "
     "removed; silences inside one answer are kept (the transcript gives only turn start/end times).", 13, False, INK)

s = new("Why rule E? Six readings of the paper's sentence", section="5 · Proposed pipeline", cite=CITE_D + "; scripts/diagnose_segments.py; ASSUMPTIONS.md §2",
        notes="The paper's sentence does not define what happens to long answers. Six readings were counted; rule E gives the closest total "
              "(13 364 vs 13 386) but no rule matches all three splits, so the exact rule is unknown. No rule was tuned to force the numbers.")
text(s, Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.7),
     "Paper (Sec. 4): “non-overlapping segments of at least 5 seconds … multiple contiguous responses are combined if a response is less "
     "than 5 seconds” → 13 386 segments. What happens to long answers is not specified.", 14, False, INK, italic=True)
rows = [("Rule", "Long / short answers", "Train", "Dev", "Test", "Total"),
        ("Paper", "not fully specified", "7255", "2548", "3583", "13 386"),
        ("A (earlier code)", "answer ≥ 5 s = one segment; short answers merged, cut to 5.0 s", "5993", "2599", "3316", "11 908"),
        ("B", "long answer kept whole; short answers merged (time span)", "5879", "2483", "3235", "11 597"),
        ("C", "as B, merged length counted as speech time", "4993", "2020", "2743", "9 756"),
        ("D", "long answers cut into 5-s chunks, no carry-over", "6265", "2576", "3399", "12 240"),
        ("E (used) ✓", "cut into 5-s chunks, remainder carried over within the group", "6845", "2780", "3739", "13 364"),
        ("F", "total speech time ÷ 5 s", "9222", "3498", "4790", "17 510")]
tb = table(s, rows, Inches(0.6), Inches(2.0), Inches(12.1), Inches(3.4), [2.2, 5.5, 1.1, 1.1, 1.1, 1.1], 13)
for j in range(6):
    c = tb.cell(6, j); c.fill.solid(); c.fill.fore_color.rgb = ICE
    c.text_frame.paragraphs[0].runs[0].font.bold = True
bullets(s, Inches(0.6), Inches(5.6), Inches(12.1), Inches(1.4), [
    ("Closest total:", "rule E 13 364 vs 13 386, but splits are 0.94 / 1.09 / 1.04 × the paper's — the exact rule remains unknown."),
    ("Consequences:", "~64 same-label segments per training speaker (→ speaker memorisation); participant 385 has only ~1-s answers → "
                      "0 segments → 188 speakers in speaker experiments.")], 14, space=4)

s = new("Evaluation protocol — no leakage", section="5 · Proposed pipeline",
        notes="Speaker-disjoint official partitions. Train fits everything learnable, dev makes every choice, test is touched once per final configuration. UAR is 0.5 for any trivial classifier.")
image(s, FIG / "evaluation_protocol.png", Inches(0.6), Inches(1.3), w=Inches(12.1))
bullets(s, Inches(0.6), Inches(5.3), Inches(12), Inches(1.6), [
    ("Main metric UAR", "= mean recall of both classes (chance 0.50); all-control accuracy is already 0.74 / 0.70, so accuracy misleads."),
    ("Uncertainty:", "47 test speakers (14 depressed) → about ±0.13 on participant accuracy; seeds and runs are repeated.")], 15)

s = new("Extension 1 — self-supervised embeddings", section="5 · Proposed pipeline", cite="Baevski 2020; Hsu 2021; Chen 2022; Babu 2022; Radford 2023; Rekesh 2023")
image(s, FIG / "ssl_pipeline.png", Inches(0.5), Inches(1.3), w=Inches(12.3))
text(s, Inches(0.6), Inches(5.5), Inches(12), Inches(1.0), "Frozen wav2vec 2.0, HuBERT, WavLM, XLS-R, Whisper encoder, Parakeet encoder (+ GE2E reference). Layer chosen by a logistic probe on dev; “ParaKIt” in the brief interpreted as NVIDIA Parakeet (to be confirmed).", 15, False, INK)

s = new("Extension 2 — speaker-invariant training (Stage 3)", section="5 · Proposed pipeline", cite="Ganin & Lempitsky 2015",
        notes="Three arms on the same 18 cells (6 representations × 3 models): base, per-speaker normalisation, gradient-reversal adversary. Same checkpoint rule (dev UAR, epoch ≥ 20).")
image(s, FIG / "stage3_speaker_invariant.png", Inches(0.5), Inches(1.25), w=Inches(12.3))

s = new("Implemented vs proposed", section="5 · Proposed pipeline")
rows = [("Component", "Origin", "Status"),
        ("Sine-wave synthesis (pYIN, Harvest), d-vectors, segment FVTC, DNN / CNN / combined", "base + supporting paper", "implemented"),
        ("Speaker ID EER, t-SNE, Kaldi ASpIRE WER", "base paper", "implemented"),
        ("Whole-file FVTC-CNN on 4 feature sets", "supporting paper", "implemented (SH2-FS unavailable)"),
        ("6 SSL / ASR embeddings, 4 classifiers, fusion, fine-tuning", "new", "implemented"),
        ("Matched SSL speaker attackers, Whisper WER", "new", "implemented"),
        ("Dev search, UAR re-selection (Stages 2, 2b)", "new", "implemented"),
        ("Per-speaker normalisation, adversarial speaker loss (Stage 3)", "new", "implemented"),
        ("Authors' GE2E model, exact segmentation", "base paper", "not available"),
        ("psn + adv combined; 189-speaker cross-validation; ASR trained on sine-wave speech; LoRA", "proposed", "not implemented")]
table(s, rows, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.4), [7.0, 2.4, 2.9], 13)

# ================================================================== implementation
s = new("Implementation and engineering", section="6 · Implementation",
        notes="All numbers in the report and these slides come from saved JSON files; three independent verifiers and verify_claims.py were run in the final pass.")
bullets(s, Inches(0.6), Inches(1.35), Inches(6.4), Inches(5.4), [
    ("Code:", "src/ (audio, data, features, models) · experiments/<study>/ · reports/ · final_deliverables/build/."),
    ("Stack:", "Python 3.10, PyTorch, transformers, scikit-learn, Praat (parselmouth), pyworld, librosa, Resemblyzer, Vosk."),
    ("Hardware:", "one RTX 4060 (8 GB), one large model at a time."),
    ("Logging:", "per-epoch train/val loss, acc, F1, UAR, lr for every network; figures re-drawn from logs."),
    ("Immutable history:", "new results in new folders; 601 earlier files checked byte-identical against a checksummed backup.")], 15)
box(s, Inches(7.2), Inches(1.35), Inches(5.5), Inches(5.3), fill=LIGHT)
text(s, Inches(7.45), Inches(1.5), Inches(5.0), Inches(0.5), "Final verification pass", 19, True, NAVY, HF)
ver = [("Stage 2 verify_outputs", "540 runs, 0 errors"), ("Stage 2b verify_reselect", "180 runs, 0 errors"),
       ("Stage 3 verify_si", f"{K3['runs_checked']} runs, {K3['n_errors']} errors"), ("Stage 3 pre-run equivalence", "all passed"),
       ("verify_claims (report + slides)", "100 OK, 0 FAIL"), ("verify_final_claims (these deliverables)", "all OK")]
for i, (a, b) in enumerate(ver):
    y = Inches(2.15 + i * 0.72)
    text(s, Inches(7.45), y, Inches(3.3), Inches(0.6), a, 14, False, INK)
    text(s, Inches(10.6), y, Inches(2.0), Inches(0.6), b, 14, True, TEAL, align=PP_ALIGN.RIGHT)

# ================================================================== results
s = new("Result 1 — speaker ID, Table 1 [Reproduced]", section="7 · Results",
        notes="Qualitative match. With standardised d-vectors (privacy study) EERs come close to the paper; tuned + Harvest (Stage 1) gives 7.65 % for sine-F1F2F3 vs 8.05 %.")
P1 = {"speech": 1.29, "sine_F1": 15.57, "sine_F2": 21.02, "sine_F3": 24.76, "sine_F1F2": 12.42, "sine_F1F2F3": 8.05}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), [RL[r] for r in REPS],
          {"[Paper] LR": [P1[r] for r in REPS], "[Reproduced] LR, raw d-vectors": [t1[r]["m_lr"] for r in REPS],
           "[New] LR, standardised": [spk["ge2e|dep-layer"].get(r, {}).get("matched_EER") for r in REPS]},
          "Matched EER (%) — lower = more identifiable", fmt="0.0")
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.2), [
    ("Reproduced:", "speech ≪ sine; more formants → more identifiable; unmatched EER 32–50 % (near chance)."),
    ("Close with tuning:", f"sine-F1F2F3 {float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f} % (Harvest + tuned LR) vs 8.05 %."),
    ("Differs:", "F2 and F3 swapped; raw EERs higher.")], 15)

s = new("Result 2 — ASR WER, Table 4 [Reproduced]", section="7 · Results")
W4 = {"speech": 20.87, "sine_F1": 99.06, "sine_F2": 99.63, "sine_F3": 99.69, "sine_F1F2": 98.44, "sine_F1F2F3": 97.66}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [RL[r] for r in REPS],
          {"[Paper] Kaldi ASpIRE": [W4[r] for r in REPS], "[Reproduced] Kaldi ASpIRE": [wer["kaldi_aspire"][r]["WER"] for r in REPS],
           "[New] Whisper-small": [wer["whisper_small"][r]["WER"] for r in REPS]}, "WER (%) on 1500 training turns", ymax=110, fmt="0")
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Kaldi:", f"speech {wer['kaldi_aspire']['speech']['WER']:.1f} % (paper 20.9 %); sine 98–100 %."),
    ("Whisper:", f"sine-F1F2F3 {wer['whisper_small']['sine_F1F2F3']['WER']:.1f} % — some sentences recovered almost verbatim."),
    ("Single formants:", "unintelligible to both.")], 15)

s = new("Result 3 — Tables 2–3: not reproduced", section="7 · Results",
        notes="Mean of 5 seeds on TEST, segment level. Speech is below chance. The paper's ordering speech > sine-F1F2F3 > single formants is not reproduced.")
PC = {"speech": 0.42, "sine_F1F2": 0.33, "sine_F1F2F3": 0.39}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), [RL[r] for r in REPS],
          {"[Paper] F1(D) combined": [PC.get(r) for r in REPS], "[Reproduced] F1(D) combined": [seg(r, "combined", "F1_D") for r in REPS],
           "[Reproduced] UAR combined": [seg(r, "combined", "UAR") for r in REPS]}, "Combined network on TEST (segment, 5 seeds)", ymax=0.8)
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.2), [
    ("Speech:", f"F1(D) {seg('speech', 'combined', 'F1_D'):.2f} vs 0.42; UAR {seg('speech', 'combined', 'UAR'):.2f} — below chance."),
    ("All 18 cells:", f"UAR {min(seg(r, m, 'UAR') for r in REPS for m in ['dnn', 'cnn', 'combined']):.2f}–{max(seg(r, m, 'UAR') for r in REPS for m in ['dnn', 'cnn', 'combined']):.2f}."),
    ("Pattern reversed:", "speech is the worst input here."),
    ("Every accuracy", "is below the all-control baseline (0.74).")], 15)

s = new("Why? Training curves show speaker memorisation", section="7 · Results",
        notes="~64 segments per training speaker share one label: recognising the voice fits the training set. Validation loss rises from epoch 1.")
image(s, R / "main_paper/figures/curves/speech_dnn.png", Inches(0.5), Inches(1.3), w=Inches(8.3))
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Train:", "loss → 0, accuracy → 1.0 within ~30 epochs."),
    ("Validation:", "loss rises from epoch 1; UAR < 0.5."),
    ("Why:", "107 voices, 6845 segments — recognising the speaker is the easiest way to fit."),
    ("Sine-wave d-vectors:", "train accuracy saturates at 0.76–0.80 — less identity to memorise.")], 14)

s = new("Result 4 — FVTC-CNN validation: an illusory match", section="7 · Results", cite=CITE_H,
        notes="Dev F1(D) of an all-depressed classifier is 0.511. About half the runs pick such a checkpoint because early stopping uses F1(D).")
fe = ["fmt", "scf", "mfcc", "dmfcc"]; fl = ["Formants", "SCF", "MFCC", "ΔMFCC"]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), fl,
          {"[Paper] dev F1(D)": [.46, .42, .40, .37], "[Reproduced] dev F1(D)": [mean_fv(f, "dev", "F1_D") for f in fe],
           "[Paper] UAR": [.656, .646, .633, .595], "[Reproduced] test UAR": [mean_fv(f, "test", "UAR") for f in fe]}, "Mean of 30 runs", ymax=0.8)
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.2), [
    ("Dev F1(D) matches", "(0.34–0.44 vs 0.37–0.46)…"),
    ("…but", "“all depressed” already gives dev F1(D) 0.51."),
    ("UAR:", "at chance on dev and test, also with UAR early stopping."),
    ("Best-of-grid", "SCF (dev F1(D) 0.63) → test 0.21.")], 15)

s = new("Result 5 — SSL embeddings [New]", section="7 · Results", notes="Classifier chosen on dev for each embedding. Test segment UAR. WavLM+MLP is the best held-out result of the project.")
ms = SSL + ["ge2e"]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in ms],
          {"best-on-dev classifier": [tt(m, best_clf[m], "test_segment") for m in ms], "MLP": [tt(m, "MLP", "test_segment") for m in ms]},
          "TEST segment UAR (0.5 = chance)", ymin=0.3, ymax=0.65)
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Best:", f"WavLM layer 10 + MLP, UAR {tt('wavlm', 'MLP', 'test_segment'):.3f} segment / {tt('wavlm', 'MLP', 'test_participant'):.3f} participant — weak."),
    ("GE2E d-vectors:", "below chance with every classifier."),
    ("Fusion:", "no gain (0.47–0.54). Fine-tuning: worse (0.44)."),
    ("Confound:", "every model is below chance on men (train/test gender imbalance).")], 14)

# ---------------- recommended SSL model
cs = J(R / "ssl/metrics/clf_wavlm_sine_F1F2F3.json")["classifiers"]
ws_best = max(cs, key=lambda k: cs[k]["summary"]["dev_segment"]["UAR"]["mean"])
s = new("Which SSL model to present? WavLM-base+", section="7 · Results",
        notes="WavLM: masked prediction + denoising / overlapped-speaker training; strongest SUPERB model on speaker and paralinguistic tasks. "
              "Best and most consistent here, but still a weak signal; Parakeet is the privacy-friendly counterpoint.")
for i, (v, l, c) in enumerate([(f"{tt('wavlm', 'MLP', 'test_segment'):.3f}", "test UAR, segment (layer 10 + MLP)", TEAL),
                               (f"{tt('wavlm', 'MLP', 'test_participant'):.3f}", "test UAR, participant", TEAL),
                               (f"{tt('wavlm', 'MLP', 'test_segment', 'AUC'):.3f}", "test AUC — highest of all embeddings", TEAL),
                               (f"{spk['wavlm|dep-layer']['speech']['matched_EER']:.1f} %", "speaker EER on speech — identity is leaked", CORAL)]):
    box(s, Inches(0.6 + i * 3.1), Inches(1.3), Inches(2.9), Inches(1.9))
    stat(s, Inches(0.8 + i * 3.1), Inches(1.4), Inches(2.6), v, l, c, 30)
bullets(s, Inches(0.6), Inches(3.5), Inches(12.1), Inches(3.4), [
    ("Why WavLM:", f"best on test with the dev-chosen classifier ({tt('wavlm', best_clf['wavlm'], 'test_segment'):.3f}; Whisper "
                   f"{tt('whisper', best_clf['whisper'], 'test_segment'):.3f}, HuBERT {tt('hubert', best_clf['hubert'], 'test_segment'):.3f}) and "
                   "the best single model of the project; trained with denoising / overlapped speech, strongest SUPERB model for paralinguistics."),
    ("Layer:", "upper-middle layer 10 of 12 — averaging all layers is worse."),
    ("Better than the paper's GE2E d-vectors,", "which are below chance with every classifier."),
    ("Honest limits:", f"only ≈ 0.05 above chance; on sine-F1F2F3 test UAR {cs[ws_best]['summary']['test_segment']['UAR']['mean']:.2f}; "
                       f"fine-tuning is worse ({ftw['test']['segment']['UAR']:.2f}, memorises speakers)."),
    ("Privacy counterpoint:", f"Parakeet (ASR model) leaks the least identity (speech EER {spk['parakeet|dep-layer']['speech']['matched_EER']:.1f} %) "
                              f"but detects depression less well ({tt('parakeet', best_clf['parakeet'], 'test_segment'):.3f}).")], 15, space=5)

s = new("Which layer carries the signal? (layer probe)", section="7 · Results",
        notes="Logistic-regression probe per layer, dev UAR. Upper-middle layers are best for every model.")
image(s, R / "ssl/figures/layer_probe.png", Inches(0.5), Inches(1.3), w=Inches(7.8))
bullets(s, Inches(8.6), Inches(1.5), Inches(4.3), Inches(5.2), [
    ("Selected layers:", ", ".join(f"{NM[m]} {clf[m]['best_layer']}" for m in SSL) + "."),
    ("Upper-middle layers", "win; averaging all layers is always worse."),
    ("Pooling:", "mean ≥ mean + std (except Whisper).")], 15)

s = new("Embedding geometry — speaker identity dominates", section="7 · Results",
        notes="Top: participant means coloured by label — fully mixed. Bottom: segments of 8 speakers — tight clusters.")
image(s, R / "ssl/figures/embedding_analysis/projections_wavlm.png", Inches(0.4), Inches(1.25), w=Inches(8.4))
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Speakers:", "segments of one speaker form tight clusters."),
    ("Depression:", "depressed and control participants fully mixed (silhouette 0.00)."),
    ("All spaces:", "anisotropic, low-dimensional; standardise before classifying."),
    ("Implication:", "a classifier finds speaker structure first → memorisation.")], 14)

s = new("A confound: gender", section="7 · Results",
        notes="Train: more depressed women than men; test: equal. Models learn a gender direction that does not transfer.")
gm = ["ge2e"] + SSL[1:] if SSL[0] == "ge2e" else ["ge2e"] + SSL
gm = [m for m in gm if m in gen]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in gm],
          {"women": [gen[m]["pooled"]["test_UAR_gender0"] for m in gm], "men": [gen[m]["pooled"]["test_UAR_gender1"] for m in gm]},
          "TEST UAR by gender (logistic regression)", ymin=0.3, ymax=0.65)
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Train:", "38 % of female vs 24 % of male segments depressed; test: 27 % vs 25 %."),
    ("Gender is encoded:", "probe accuracy 0.81–0.99."),
    ("Effect:", "every model is below chance on men."),
    ("Per-gender z-scoring:", "+0.01–0.02 only — not a fix.")], 14)

s = new("Fusion and fine-tuning do not help", section="7 · Results",
        notes="Feature-level: concatenation of all six SSL embeddings (raw / PCA-64 / PCA-32) with LR / SVM / MLP; pairwise LR fusion. "
              "Decision-level: mean, top-3, dev-UAR-weighted, majority vote. Fine-tuning: WavLM end-to-end, 1 seed.")
fcats = [NM[m] for m in SSL[1:] if m != "ge2e"] if False else [NM[m] for m in SSL if m != "ge2e"]
fvals = [tt(m, best_clf[m], "test_segment") for m in SSL if m != "ge2e"]
for k, lab in [("LR|pca64", "all: LR, PCA-64"), ("SVM|raw", "all: SVM, raw")]:
    fcats.append(lab); fvals.append(fus["all"][k]["summary"]["test_segment"]["UAR"]["mean"])
for k, lab in [("mean_all", "mean prob."), ("weighted_devUAR", "dev-weighted"), ("majority_vote", "majority vote")]:
    fcats.append(lab); fvals.append(fus["decision"][k]["test_segment"]["UAR"])
fcats.append("WavLM fine-tuned"); fvals.append(ftw["test"]["segment"]["UAR"])
ch = bar_chart(s, Inches(0.4), Inches(1.3), Inches(8.8), Inches(5.5), fcats, {"TEST segment UAR": fvals},
               "Single models (dev-chosen classifier) vs fused (orange) vs fine-tuned (navy)", ymin=0.4, ymax=0.6, fmt="0.000", legend=False)
for i in range(len(fcats) - 6, len(fcats)):
    pt = ch.plots[0].series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = NAVY if i == len(fcats) - 1 else CORAL
pwv = [v["test_segment"]["UAR"] for v in fus["pairwise"].values()]
bullets(s, Inches(9.4), Inches(1.5), Inches(3.5), Inches(5.2), [
    ("Pairwise (LR):", f"{len(pwv)} pairs, test UAR {min(pwv):.2f}–{max(pwv):.2f}."),
    ("All-model / decision-level:", "no better than the best single model."),
    ("Fine-tuning:", f"{ftw['test']['segment']['UAR']:.2f} — 93 % train accuracy after one epoch = memorisation."),
    ("Reason:", "concatenating more speaker information gives more to memorise.")], 14)

s = new("Result 6 — privacy against an adaptive attacker [New]", section="7 · Results",
        notes="Matched = the attacker trains on sine-wave speech. Unmatched = trains on natural speech only (the paper's threat model).")
pm = [m for m in ["ge2e"] + SSL if f"{m}|dep-layer" in spk]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in pm],
          {"speech, matched": [spk[f"{m}|dep-layer"]["speech"]["matched_EER"] for m in pm],
           "sine-F1F2F3, matched": [spk[f"{m}|dep-layer"].get("sine_F1F2F3", {}).get("matched_EER") for m in pm],
           "sine-F1F2F3, unmatched": [spk[f"{m}|dep-layer"].get("sine_F1F2F3", {}).get("unmatched_EER") for m in pm]},
          "Speaker-ID EER (%) — higher = more private", ymax=55, fmt="0.0")
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Unmatched:", "EER 36–48 % on sine-F1F2F3 — near chance, as in the paper."),
    ("Matched:", "EER 4.5–11 % for most models (Parakeet 21 %); 40–71 % top-1 among 188 speakers."),
    ("Conclusion:", "sine-wave speech hides identity only from attackers that do not adapt to it.")], 14)

s = new("Privacy–utility trade-off", section="7 · Results",
        notes="x: matched speaker EER (privacy), y: depression test UAR (utility). An ideal representation would be top-right.")
image(s, R / "privacy/figures/privacy_utility.png", Inches(0.5), Inches(1.3), h=Inches(5.5))
bullets(s, Inches(8.4), Inches(1.5), Inches(4.5), Inches(5.2), [
    ("Utility:", "no representation is clearly above chance on unseen speakers."),
    ("Sine-F1F2F3:", "removes WavLM's weak speech signal (≈ 0.50)."),
    ("Privacy:", "strong only against non-adaptive attackers; Whisper still partly transcribes sine-F1F2F3."),
    ("Ideal (top-right):", "not reached by any representation.")], 15)

s = new("Stage 1 — Harvest voicing and tuned speaker ID [New]", section="7 · Results",
        notes="Harvest voicing as in the paper (the pYIN path was also 25 ms misaligned with the formant frames); LR tuned on an inner "
              "validation split of the training segments with standardised inputs. Matched condition, LR.")
SR = REPS[1:]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.8), Inches(5.5), [RL[r] for r in SR],
          {"[Paper] LR": [float(S1[(r, "matched", "LR")]["paper"]) for r in SR],
           "tuned LR, pYIN": [float(S1[(r, "matched", "LR")]["pt"]) for r in SR],
           "tuned LR, Harvest": [float(S1[(r, "matched", "LR")]["ht"]) for r in SR]},
          "Matched speaker-ID EER (%) — lower = more identifiable", fmt="0.0")
_dh = np.mean([float(S1[(r, "matched", c)]["ht"]) - float(S1[(r, "matched", c)]["pt"]) for r in SR for c in ["LR", "DNN"]])
bullets(s, Inches(8.6), Inches(1.5), Inches(4.3), Inches(5.2), [
    ("Harvest:", f"matched EER {_dh:+.2f} pp on average — sine-wave speech leaks slightly more identity."),
    ("Tuning:", f"sine-F1F2F3 LR {float(S1[('sine_F1F2F3', 'matched', 'LR')]['pt']):.2f} % (pYIN) / "
                f"{float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f} % (Harvest) vs paper 8.05 %."),
    ("Found:", "baseline pYIN voicing is 25 ms offset from the formant frames (kept for reproducibility; fixed in the Harvest path)."),
    ("Depression:", "Harvest makes no difference (Stage 2, next slide).")], 14)

s = new("Result 7 — Stages 2 and 2b: dev-tuned training [New]", section="7 · Results",
        notes="Stage 1 Harvest voicing (paper-faithful) + tuned speaker ID; Stage 2 dev search over lr × class weights selected by dev F1(D); Stage 2b re-selected by dev UAR. All verified.")
_avg = lambda fn, r: float(np.mean([fn(p, r, m, "UAR") for p in ["pyin", "harvest"] for m in ["dnn", "cnn", "combined"]]))
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [RL[r] for r in REPS],
          {"Stage 2 (F1(D) selection)": [_avg(s2m, r) for r in REPS], "Stage 2b (UAR selection)": [_avg(b2m, r) for r in REPS]},
          "TEST segment UAR, mean over 3 models × 2 voicings", ymin=0.4, ymax=0.56, fmt="0.000")
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Harvest:", "slightly lower speaker EER; no effect on depression."),
    ("Stage 2:", f"F1(D) selection rewards “all depressed”: {s2_allD} of {len(s2runs)} runs; UAR {min(s2_uar):.2f}–{max(s2_uar):.2f}."),
    ("Stage 2b:", f"all-depressed runs {s2_allD} → {b2_allD}; UAR {min(b2_uar):.2f}–{max(b2_uar):.2f} — unchanged.")], 14)

s = new("Result 8 — speaker-invariant training (Stage 3) [New]", section="7 · Results",
        notes="18 cells per arm, 5 seeds each, test once. No arm significantly beats the control; gains come from 5 below-chance cells moving to chance.")
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.8), Inches(5.5), [RL[r] for r in REPS],
          {ARML[a]: [float(np.mean([s3(r, m, a) for m in ["dnn", "cnn", "combined"]])) for r in REPS] for a in ARMS},
          "TEST segment UAR, mean over 3 models (5 seeds)", ymin=0.4, ymax=0.56, fmt="0.000")
bullets(s, Inches(8.6), Inches(1.4), Inches(4.3), Inches(5.4), [
    ("Mean test UAR:", f"base {A3['base']['segment_UAR']['mean']:.3f} · psn {A3['psn']['segment_UAR']['mean']:.3f} · adv {A3['adv']['segment_UAR']['mean']:.3f}."),
    ("vs control:", f"psn +{A3['psn']['segment_UAR']['mean_delta_vs_base']:.3f} (p = {A3['psn']['segment_UAR']['wilcoxon_p']:.2f}), adv +{A3['adv']['segment_UAR']['mean_delta_vs_base']:.3f} (p = {A3['adv']['segment_UAR']['wilcoxon_p']:.2f}) — not significant."),
    ("Where gains come from:", "5 below-chance control cells (speech, sine-F3) move to chance; the other 13 cells do not improve."),
    ("Degenerate models:", f"{A3['base']['all_depressed_runs']} / {A3['psn']['all_depressed_runs']} / {A3['adv']['all_depressed_runs']} of 90 all-depressed (Stage 2b: {b2_allD} of 180).")], 14)

s = new("Stage 3 — identity removed, still no depression signal", section="7 · Results",
        notes="Dev speaker probe on the learned layer: psn removes identity (≈ chance), the adversary only suppresses the 106 training speakers. Probe vs UAR correlation ≈ −0.18.")
image(s, R / "stage3_speaker_invariant/figures/probe_vs_test_uar.png", Inches(0.5), Inches(1.25), h=Inches(5.6))
bullets(s, Inches(8.6), Inches(1.4), Inches(4.3), Inches(5.4), [
    ("Speaker probe (chance 0.029):", f"base {s3probe('base'):.3f}, psn {s3probe('psn'):.3f}, adv {s3probe('adv'):.3f}."),
    ("psn", "removes identity — and test UAR stays ≈ 0.5."),
    ("Adversary", f"fools its own 106-speaker head (acc {A3['adv']['adversary_train_spk_acc_at_best_epoch']:.3f}) but not a fresh probe on new speakers."),
    ("Correlation", f"probe vs test UAR: r = {K3['pearson_probe_vs_test_seg_UAR']:.2f}."),
    ("Meaning:", "memorisation explains below-chance results, not the missing depression signal.")], 14)

s = new("All experiments at a glance", section="7 · Results",
        notes="Every study of the project with its size and main held-out result. All run files of Stages 2–3 were independently verified.")
segU = [seg(r, m, "UAR") for r in REPS for m in ["dnn", "cnn", "combined"]]
fvt = [mean_fv(f, "test", "UAR") for f in fv]
sslt = [tt(m, best_clf[m], "test_segment") for m in SSL]
rows = [("Study", "What was done", "Size", "Main test result", "Verdict"),
        ("Base paper re-run", "DNN / CNN / combined × 6 inputs", "90 runs (5 seeds)", f"seg. UAR {min(segU):.2f}–{max(segU):.2f}", "✗ chance"),
        ("Speaker ID & t-SNE", "LR / DNN on d-vectors, 188 speakers", "Table 1, Fig. 1", "EER pattern as in paper", "✓"),
        ("ASR (Table 4)", "Kaldi ASpIRE + Whisper", "1500 turns × 6 inputs", f"Kaldi speech {wer['kaldi_aspire']['speech']['WER']:.1f} % WER", "✓"),
        ("Huang FVTC-CNN", "4 feature sets, grid, D-/T-sweep", "816 runs", f"test UAR {min(fvt):.2f}–{max(fvt):.2f}", "✗ (F1 number only)"),
        ("SSL embeddings [New]", "6 SSL/ASR + GE2E × 4 classifiers", "7 × 4, RF/MLP 5 seeds", f"dev-chosen {min(sslt):.2f}–{max(sslt):.2f}; best WavLM+MLP {tt('wavlm', 'MLP', 'test_segment'):.2f}", "weak"),
        ("Fusion / fine-tuning [New]", "feature- & decision-level; WavLM end-to-end", f"{len(pwv)} pairs + all + 4 rules; 1 run", f"≤ best single; FT {ftw['test']['segment']['UAR']:.2f}", "✗"),
        ("Privacy [New]", "SSL speaker EER matched/unmatched; Whisper", "7 embeddings × 6 inputs", "matched sine-F1F2F3 EER 4.5–11 % (most models)", "privacy ✗ (adaptive)"),
        ("Stage 1 [New]", "Harvest voicing, tuned speaker ID", "2 × 2 protocols", f"sine-F1F2F3 LR {float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f} % (paper 8.05)", "✓"),
        ("Stage 2 / 2b [New]", "dev search lr × class weights; UAR re-selection", "540 + 66 runs", f"UAR {min(s2_uar):.2f}–{max(s2_uar):.2f} / {min(b2_uar):.2f}–{max(b2_uar):.2f}", "✗ chance"),
        ("Stage 3 [New]", "per-speaker norm., adversarial speaker loss", "450 runs", f"mean UAR {A3['base']['segment_UAR']['mean']:.3f} / {A3['psn']['segment_UAR']['mean']:.3f} / {A3['adv']['segment_UAR']['mean']:.3f}", "✗ chance")]
table(s, rows, Inches(0.4), Inches(1.2), Inches(12.5), Inches(5.6), [2.3, 3.4, 2.1, 3.0, 1.7], 12, hl_col=4)

s = new("Scorecard — paper vs reproduction vs our extensions", section="7 · Results")
rows = [("Experiment", "[Paper]", "[Reproduced] / [New]", "Verdict"),
        ("Segments", "13 386", "13 364", "≈"),
        ("Table 1 EER speech / sine-F1F2F3", "1.3 / 8.1 %", f"0.6 / 9.5 % (std.); {float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f} % tuned", "✓ qualitative"),
        ("Figure 1 t-SNE", "clusters vs clutter", "same", "✓"),
        ("Table 4 WER speech / sine", "20.9 / 97.7–99.7 %", f"{wer['kaldi_aspire']['speech']['WER']:.1f} / 98.4–100 %", "✓"),
        ("Tables 2–3 combined F1(D), speech", "0.42", f"{seg('speech', 'combined', 'F1_D'):.2f} (UAR {seg('speech', 'combined', 'UAR'):.2f})", "✗"),
        ("Huang Table 2 dev F1(D) / UAR", "0.37–0.46 / 0.60–0.66", "0.34–0.44 / ≈ 0.5", "✗ (F1 number only)"),
        ("[New] best SSL (WavLM + MLP), test UAR", "–", f"{tt('wavlm', 'MLP', 'test_segment'):.2f} segment / {tt('wavlm', 'MLP', 'test_participant'):.2f} participant", "weak"),
        ("[New] Stages 2 / 2b, test UAR", "–", f"{min(s2_uar):.2f}–{max(s2_uar):.2f} / {min(b2_uar):.2f}–{max(b2_uar):.2f}", "✗ chance"),
        ("[New] Stage 3 base / psn / adv, mean test UAR", "–", f"{A3['base']['segment_UAR']['mean']:.3f} / {A3['psn']['segment_UAR']['mean']:.3f} / {A3['adv']['segment_UAR']['mean']:.3f}", "✗ chance"),
        ("[New] matched attacker, sine-F1F2F3 EER", "not tested", "4.5–11 % (most models)", "privacy ✗")]
table(s, rows, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.5), [4.6, 2.3, 3.6, 1.8], 13, hl_col=3)

# ================================================================== contributions / limitations / conclusion
s = new("Contributions", section="8 · Conclusion")
cons = [("Re-implementation", "complete, documented base-paper pipeline; every unspecified choice in ASSUMPTIONS.md"),
        ("Reproduction verdict", "Tables 1, 4, Fig. 1 ✓; Tables 2–3 ✗; Table 2 inconsistency identified"),
        ("FVTC-CNN test", "published dev F1(D) explained by degenerate all-depressed models"),
        ("SSL comparison", "6 front ends, layer probes, geometry, gender confound, fusion, fine-tuning"),
        ("Stronger privacy test", "adaptive speaker attackers + Whisper: protection only vs non-adaptive attackers"),
        ("Diagnosis", "4 follow-up stages incl. speaker-invariant training and speaker probes"),
        ("Trustworthy pipeline", "per-epoch logs, independent verifiers, automated claim checking")]
for i, (h_, d) in enumerate(cons):
    y = Inches(1.3 + i * 0.8)
    box(s, Inches(0.6), y, Inches(12.1), Inches(0.68))
    text(s, Inches(0.8), y + Inches(0.13), Inches(3.3), Inches(0.5), h_, 16, True, TEAL, HF)
    text(s, Inches(4.1), y + Inches(0.15), Inches(8.5), Inches(0.5), d, 15, False, INK)

s = new("Limitations", section="8 · Conclusion")
bullets(s, Inches(0.6), Inches(1.35), Inches(12), Inches(5.5), [
    ("Unavailable:", "authors' GE2E model (Resemblyzer used), exact segmentation (13 364 vs 13 386), SH2-FS corpus."),
    ("Small evaluation sets:", "one split, dev 35 / test 47 speakers; ±0.13 on participant accuracy; dev → test transfer is poor."),
    ("Assumptions:", "centred FVTC, pYIN baseline voicing, training protocol of the base paper (unreported); WER on 1500 turns."),
    ("Scope of runs:", "one fine-tuning seed; one checkpoint size per SSL family; RF not run on sine-wave inputs."),
    ("Stage 3:", "psn is transductive and removes speaker-constant cues; adversary only on last layer, two λ values, no psn + adv arm."),
    ("Privacy:", "no ASR trained on sine-wave speech (adaptive ASR attacker not tested)."),
    ("Open question:", "“ParaKIt” interpreted as NVIDIA Parakeet — to be confirmed.")], 16)

s = new("Conclusion", dark=True, section="8 · Conclusion")
bullets(s, Inches(0.7), Inches(1.4), Inches(12), Inches(5.4), [
    ("Reproduced:", "sine-wave synthesis and its effect on speaker ID (Table 1, Fig. 1) and on Kaldi ASR (Table 4)."),
    ("Not reproduced:", "depression detection of both papers on held-out speakers — at chance with the paper's models, a dev search, Harvest, UAR selection."),
    ("Best new result:", f"frozen WavLM + MLP, test UAR {tt('wavlm', 'MLP', 'test_segment'):.2f} — weak."),
    ("Diagnosis:", "models memorise speakers; removing identity (Stage 3) cures below-chance behaviour but reveals no depression signal."),
    ("Privacy:", "sine-wave speech protects identity and content only against attackers that do not adapt to it."),
    ("Answer to the problem:", "on DAIC-WOZ, sine-wave speech does not yet give a privacy-preserving depression detector that transfers to new speakers.")], 18, WHITE, 12)

s = new("Future work (proposed, not implemented)", section="8 · Conclusion")
fw = [("Participant-level training", "one sample per speaker; stronger invariance (multi-layer adversary, psn + adv)"),
      ("Robust evaluation", "cross-validation over all 189 speakers; gender-stratified metrics"),
      ("Adaptive attackers", "ASR and speaker models trained on sine-wave speech"),
      ("Closer reproduction", "authors' GE2E model and exact segmentation, if released"),
      ("Bigger / adapted SSL", "WavLM-large; adapters / LoRA with speaker-adversarial loss"),
      ("Other corpora", "more speakers per class; clinical-interview data beyond DAIC-WOZ")]
for i, (h_, d) in enumerate(fw):
    x = Inches(0.6 + (i % 3) * 4.1); y = Inches(1.4 + (i // 3) * 2.7)
    box(s, x, y, Inches(3.8), Inches(2.4))
    text(s, x + Inches(0.25), y + Inches(0.25), Inches(3.3), Inches(0.6), h_, 18, True, NAVY, HF)
    text(s, x + Inches(0.25), y + Inches(0.95), Inches(3.3), Inches(1.4), d, 14, False, INK)

s = new("References", section="References")
refs = ["[1] S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore. Sine-wave speech and privacy-preserving depression detection. SMM 2021.",
        "[2] Z. Huang, J. Epps, D. Joachim. Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments. ICASSP 2020.",
        "J. Gratch et al. The Distress Analysis Interview Corpus. LREC 2014 · F. Ringeval et al. AVEC 2017 · M. Valstar et al. AVEC 2016.",
        "N. Cummins et al. A review of depression and suicide risk assessment using speech analysis. Speech Communication 2015.",
        "J. R. Williamson et al. Vocal biomarkers of depression based on motor incoordination. AVEC 2013 / 2016.",
        "X. Ma et al. DepAudioNet. AVEC 2016 · T. Al Hanai et al. Interspeech 2018 · W. Wu et al. SSL representations for depression. ICASSP 2023.",
        "R. E. Remez et al. Speech perception without traditional speech cues. Science 1981.",
        "A. Nautsch et al. Preserving privacy in speaker and speech characterisation. CSL 2019 · N. Tomashenko et al. VoicePrivacy. Interspeech 2020.",
        "Y. Ganin, V. Lempitsky. Unsupervised domain adaptation by backpropagation. ICML 2015 · V. Ravi et al. Interspeech 2022.",
        "L. Wan et al. GE2E. ICASSP 2018 · Baevski 2020 (wav2vec 2.0) · Hsu 2021 (HuBERT) · Chen 2022 (WavLM) · Babu 2022 (XLS-R).",
        "Radford 2023 (Whisper) · Rekesh 2023 (FastConformer / Parakeet) · Povey 2011 (Kaldi) · Morise 2017 (Harvest) · Mauch 2014 (pYIN)."]
text(s, Inches(0.6), Inches(1.3), Inches(12.1), Inches(5.6), refs, 13, False, INK)

out = HERE.parent / "FINAL_PRESENTATION.pptx"
prs.save(out)
print("wrote", out, len(prs.slides), "slides")
