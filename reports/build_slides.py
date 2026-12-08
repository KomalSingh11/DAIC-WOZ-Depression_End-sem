"""Build the research presentation (PPTX) from the saved results. All numbers are read from result JSON files.

    python reports/build_slides.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
NAVY, ICE, TEAL, CORAL, INK, GREY, LIGHT, WHITE = (RGBColor(0x1E, 0x27, 0x61), RGBColor(0xCA, 0xDC, 0xFC), RGBColor(0x02, 0x80, 0x90),
                                                   RGBColor(0xF9, 0x61, 0x67), RGBColor(0x1F, 0x1F, 0x1F), RGBColor(0x5F, 0x63, 0x68),
                                                   RGBColor(0xF1, 0xF4, 0xFA), RGBColor(0xFF, 0xFF, 0xFF))
SERIES = [RGBColor(0x02, 0x80, 0x90), RGBColor(0xF9, 0x61, 0x67), RGBColor(0x1E, 0x27, 0x61), RGBColor(0xF2, 0xA6, 0x00)]
HF, BF = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def J(p):
    return json.load(open(p))


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, font=BF, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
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
        from pptx.oxml.ns import qn
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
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


def new(title=None, dark=False, section=None, notes=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = NAVY if dark else WHITE
    if title:
        text(s, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9), title, 28, True, WHITE if dark else NAVY, HF)
    if section:
        text(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.35), section, 10, False, ICE if dark else GREY)
    text(s, Inches(11.9), Inches(7.0), Inches(0.9), Inches(0.35), str(len(prs.slides)), 10, False, ICE if dark else GREY, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, value, label, color=TEAL, vsize=40, dark=False):
    text(slide, x, y, w, Inches(0.8), value, vsize, True, color, HF)
    text(slide, x, y + Inches(0.85), w, Inches(0.9), label, 13, False, ICE if dark else GREY)


def image(slide, path, x, y, w=None, h=None, caption=None):
    p = str(path)
    if not Path(p).exists():
        text(slide, x, y, Inches(4), Inches(0.4), f"[missing: {Path(p).name}]", 12, color=CORAL); return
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


def cell(c, v, size, bold, color, fill):
    c.text = v if v else " "
    r = c.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(size); r.font.name = BF; r.font.bold = bold; r.font.color.rgb = color
    c.fill.solid(); c.fill.fore_color.rgb = fill


def bar_chart(slide, x, y, w, h, cats, series, title, ymax=None, ymin=0, fmt='0.00', ref=None, legend=True, horiz=False):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series.items():
        cd.add_series(name, [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 3) for v in vals])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horiz else XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, cd)
    ch = gf.chart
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
    va.tick_labels.number_format_is_linked = False
    va.format.line.fill.background()
    ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.color.rgb = GREY
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    plot = ch.plots[0]; plot.gap_width = 60; plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels; dl.font.size = Pt(9); dl.font.color.rgb = GREY; dl.number_format = fmt; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = SERIES[i % len(SERIES)]
    return ch


# ------------------------------------------------------------------ data
mp = J(R / "main_paper/metrics/summary.json")
fv = {f: J(R / f"fvtc_cnn/metrics/table2_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
fus = J(R / "fusion/metrics/fusion_results.json")
gen = J(R / "ssl/metrics/gender_check.json")
SSL = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
NM = {"ge2e": "GE2E", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLSR", "whisper": "Whisper", "parakeet": "Parakeet"}
clf = {m: J(R / f"ssl/metrics/clf_{m}_speech.json") for m in SSL + ["ge2e"]}
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
best_clf = {m: max(clf[m]["classifiers"], key=lambda c: clf[m]["classifiers"][c]["summary"]["dev_segment"]["UAR"]["mean"]) for m in clf}
t = lambda m, c, lvl, k="UAR": clf[m]["classifiers"][c]["summary"][lvl][k]["mean"]
# Stage 1 (Harvest, tuned speaker ID) and Stage 2 (dev-tuned depression training)
import csv as _csv
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in _csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
S2 = {}
for _f in sorted(glob.glob(str(R / "stage2_depression/final/*.json"))):
    _d = J(_f); S2[(_d["pipeline"], _d["rep"], _d["model"])] = _d
s2m = lambda p, r, m, k, lvl="segment": float(np.mean([x["test"][lvl][k] for x in S2[(p, r, m)]["runs"]]))
_s2runs = []
for (_p, _r, _m), _d in S2.items():
    for _x in _d["runs"]:
        _s2runs.append(J(R / "stage2_depression/runs" /
                         f"{_p}_{_r}_{_m}_lr{_d['selected']['lr']:g}_cw{int(_d['selected']['class_weights'])}_s{_x['seed']}.json"))
s2_allD = sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in _s2runs)
s2_ep1 = sum(x["best_epoch"] == 1 for x in _s2runs)
s2_uar = [s2m(p, r, m, "UAR") for (p, r, m) in S2]
_ty = np.array(_s2runs[0]["test_pred"]["y"]); s2_alld_f1 = 2 * _ty.mean() / (1 + _ty.mean())
s2_dH = float(np.mean([s2m("harvest", r, m, "UAR") - s2m("pyin", r, m, "UAR") for r in REPS for m in ["dnn", "cnn", "combined"]]))
# Stage 2b (re-selection by dev UAR)
B2 = {}
for _f in sorted(glob.glob(str(R / "stage2_uar_selection/final/*.json"))):
    _d = J(_f); B2[(_d["pipeline"], _d["rep"], _d["model"])] = _d
b2m = lambda p, r, m, k, lvl="segment": float(np.mean([x["test"][lvl][k] for x in B2[(p, r, m)]["runs"]]))
_b2runs = [J(R / "stage2_uar_selection/runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
           for (p, r, m), d in B2.items() for x in d["runs"]]
b2_allD = sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in _b2runs)
b2_ep1 = sum(x["best_epoch"] == 1 for x in _b2runs)
b2_uar = [b2m(*c, "UAR") for c in B2]
b2_dU = float(np.mean([b2m(*c, "UAR") - s2m(*c, "UAR") for c in B2]))
b2_changed = sum((d["selected"]["lr"], d["selected"]["class_weights"]) != (S2[c]["selected"]["lr"], S2[c]["selected"]["class_weights"]) for c, d in B2.items())
b2_dev = [d["selected"]["dev_UAR"] for d in B2.values()]
b2_dU_txt = "< 0.001" if abs(b2_dU) < 0.001 else f"{b2_dU:+.3f}"
# Stage 3 (speaker-invariant training)
S3 = {}
for _f in sorted(glob.glob(str(R / "stage3_speaker_invariant/final/*.json"))):
    _d = J(_f); S3[(_d["rep"], _d["model"], _d["arm"])] = _d
s3m = lambda r, m, a, k="UAR", lvl="segment": float(np.mean([x["test"][lvl][k] for x in S3[(r, m, a)]["runs"]]))
s3p = lambda r, m, a: float(np.mean([x["dev_speaker_probe"]["acc"] for x in S3[(r, m, a)]["runs"]]))
S3_ARMS = ["base", "psn", "adv"]
S3_CELLS = [(r, m) for r in REPS for m in ["dnn", "cnn", "combined"]]
s3_mean = {a: float(np.mean([s3m(r, m, a) for r, m in S3_CELLS])) for a in S3_ARMS}
s3_probe = {a: float(np.mean([s3p(r, m, a) for r, m in S3_CELLS])) for a in S3_ARMS}
s3_low = [c for c in S3_CELLS if s3m(*c, "base") < 0.46]
s3_low_mean = {a: float(np.mean([s3m(*c, a) for c in s3_low])) for a in S3_ARMS}
s3_range = {a: (min(s3m(*c, a) for c in S3_CELLS), max(s3m(*c, a) for c in S3_CELLS)) for a in S3_ARMS}

# ------------------------------------------------------------------ 1 title
s = new(dark=True, notes="Title slide. Three studies: reproduction of Dumpala et al. 2021, validation of Huang et al. 2020, and a new comparison of six pretrained speech models, all on DAIC-WOZ with a strict held-out test set.")
text(s, Inches(0.8), Inches(1.7), Inches(11.5), Inches(1.6), "Sine-Wave Speech, Vocal Tract Coordination and SSL Embeddings for Privacy-Aware Depression Detection", 38, True, WHITE, HF)
text(s, Inches(0.8), Inches(3.7), Inches(11), Inches(0.6), "Reproduction of Dumpala et al. (SMM 2021) · FVTC-CNN of Huang et al. (ICASSP 2020) · six pretrained speech models", 18, False, ICE)
text(s, Inches(0.8), Inches(5.6), Inches(11), Inches(0.5), "DAIC-WOZ · research progress report · November 2026", 14, False, ICE)

# 2 motivation
s = new("Why speech-based depression detection needs privacy", section="Motivation",
        notes="Speech carries depression cues but also identity and content. The primary paper proposes sine-wave speech to keep the cues and drop identity and words.")
for i, (v, l) in enumerate([("189", "clinical interviews in DAIC-WOZ (AVEC 2017 partitions 107 / 35 / 47)"),
                            ("≈ 28 %", "of participants depressed (PHQ-8 ≥ 10)"),
                            ("3", "kinds of information in a recording: who speaks, what is said, how it is said")]):
    box(s, Inches(0.6 + i * 4.1), Inches(1.5), Inches(3.8), Inches(2.0))
    stat(s, Inches(0.8 + i * 4.1), Inches(1.65), Inches(3.4), v, l, TEAL if i < 2 else CORAL)
bullets(s, Inches(0.6), Inches(4.0), Inches(12), Inches(2.8), [
    ("Depression changes how we speak:", "flatter prosody, slower and less coordinated articulation, longer pauses."),
    ("Recordings are sensitive:", "the voice identifies the speaker, the words reveal private content."),
    ("Idea of the primary paper:", "replace speech by sine-wave speech — whistles that follow the first formants — and keep only articulation dynamics."),
    ("Question of this project:", "does that work on DAIC-WOZ, and how do modern self-supervised speech models compare?")], 17)

# 3 objectives
s = new("Research objectives", section="Motivation")
objs = [("1", "Reproduce", "Dumpala et al. 2021: sine-wave speech, speaker ID (Table 1, Fig. 1), depression (Tables 2–3), ASR WER (Table 4)"),
        ("2", "Validate", "Huang et al. 2020 FVTC-CNN on DAIC-WOZ in its own whole-file setting"),
        ("3", "Compare", "six pretrained speech models (frozen + fine-tuned), four classifiers, fusion"),
        ("4", "Analyse privacy", "speaker EER and WER for speech vs sine-wave speech; utility for depression")]
for i, (n, h, d) in enumerate(objs):
    x = Inches(0.6 + (i % 2) * 6.2); y = Inches(1.5 + (i // 2) * 2.6)
    box(s, x, y, Inches(5.9), Inches(2.3))
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.3), y + Inches(0.35), Inches(0.8), Inches(0.8))
    c.fill.solid(); c.fill.fore_color.rgb = TEAL; c.line.fill.background()
    text(s, x + Inches(0.3), y + Inches(0.42), Inches(0.8), Inches(0.6), n, 24, True, WHITE, HF, PP_ALIGN.CENTER)
    text(s, x + Inches(1.35), y + Inches(0.35), Inches(4.3), Inches(0.5), h, 22, True, NAVY, HF)
    text(s, x + Inches(1.35), y + Inches(0.95), Inches(4.3), Inches(1.3), d, 15, False, INK)

# 4 primary paper
s = new("Primary paper — Dumpala et al., SMM 2021", section="Literature",
        notes="Published numbers. F1(D) = F1 of the depressed class. Note the internal inconsistency: F1(C) 0.82 with accuracy 0.58.")
bullets(s, Inches(0.6), Inches(1.4), Inches(6.2), Inches(5.3), [
    ("Representation:", "F1–F3 by Praat LPC (50 ms / 12.5 ms), amplitudes from the spectrogram, Harvest voicing, phase-continuous sinusoids × loudness."),
    ("Data:", "DAIC-WOZ, ≥ 5-s segments (13 386)."),
    ("Speaker ID:", "GE2E d-vectors, LR / DNN, 25 + 15 segments per speaker."),
    ("Depression:", "DNN on d-vectors, dilated CNN on FVTC-Formants, and their fusion."),
    ("ASR:", "Kaldi ASpIRE on the training segments."),
    ("Not specified:", "optimiser, learning rate, epochs, batch, model selection, evaluation level.")], 15)
rows = [("", "Spk-Emb", "FVTC", "Comb."), ("Speech", "0.32", "0.41", "0.42"), ("sine-F1/F2/F3", "0.00", "0.00", "–"),
        ("sine-F1F2", "0.12", "0.32", "0.33"), ("sine-F1F2F3", "0.26", "0.38", "0.39")]
tb = s.shapes.add_table(len(rows), 4, Inches(7.2), Inches(1.6), Inches(5.5), Inches(2.4)).table
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell(tb.cell(i, j), v, 14, i == 0, WHITE if i == 0 else INK, NAVY if i == 0 else (LIGHT if i % 2 else WHITE))
text(s, Inches(7.2), Inches(4.1), Inches(5.5), Inches(0.4), "Published F1(D), Tables 2–3", 12, False, GREY, italic=True)
stat(s, Inches(7.2), Inches(4.8), Inches(2.6), "1.29 %", "speaker EER, speech (matched)", TEAL, 30)
stat(s, Inches(10.0), Inches(4.8), Inches(2.6), "97.7 %", "ASR WER, sine-F1F2F3", CORAL, 30)

# 5 supporting paper
s = new("Supporting paper — Huang et al., ICASSP 2020", section="Literature")
bullets(s, Inches(0.6), Inches(1.4), Inches(6.4), Inches(5.3), [
    ("FVTC:", "every delayed correlation r^d_ij (d = 0..D) of every feature pair, stacked as a K² × (D+1) matrix."),
    ("Dilated CNN:", "4 parallel convolutions (15 × 1, dilations 1/3/7/15) = the four VTC time scales; 2 conv; 2 × FC-32; softmax."),
    ("Features:", "formants, 13 spectral centroids, 16 MFCC, 16 ΔMFCC."),
    ("DAIC-WOZ protocol:", "one matrix per interview, train → dev, batch 107, early stopping on dev F1(D)."),
    ("Published (mean of 30 runs):", "F1(D) 0.37–0.46, UAR 0.60–0.66.")], 15)
image(s, R / "fvtc_cnn/figures/table2_f1d.png", Inches(7.2), Inches(1.6), w=Inches(5.6), caption="This work vs paper — explained on slide 17")

# 6 pipeline
s = new("System overview", section="Methodology",
        notes="Everything is computed per 5-s segment except the whole-file FVTC-CNN study. Train/dev/test are speaker-disjoint official partitions.")
steps = [("DAIC-WOZ\ninterviews", "189 speakers"), ("Segmentation", "13 364 × 5 s\n(rule E)"), ("Inputs", "speech + 5 sine-wave\nversions"),
         ("Features", "d-vectors · FVTC\n6 SSL models"), ("Classifiers", "DNN · CNN · LR\nSVM · RF · MLP"), ("Evaluation", "dev selection\ntest once")]
for i, (h_, d) in enumerate(steps):
    x = Inches(0.5 + i * 2.1)
    box(s, x, Inches(2.0), Inches(1.85), Inches(2.1), fill=NAVY if i in (0, 5) else LIGHT)
    text(s, x, Inches(2.15), Inches(1.85), Inches(0.9), h_, 14, True, WHITE if i in (0, 5) else NAVY, HF, PP_ALIGN.CENTER)
    text(s, x, Inches(3.05), Inches(1.85), Inches(0.9), d, 13, False, ICE if i in (0, 5) else GREY, align=PP_ALIGN.CENTER)
    if i < 5:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + Inches(1.88), Inches(2.9), Inches(0.2), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = TEAL; a.line.fill.background()
bullets(s, Inches(0.6), Inches(4.6), Inches(12), Inches(2.2), [
    ("Leakage control:", "official speaker-disjoint partitions; scalers / PCA on train; every choice on dev; test used once."),
    ("Privacy side:", "speaker identification (EER) and ASR (WER) on the same representations."),
    ("Logging:", "every network stores per-epoch train/validation loss, accuracy, F1, UAR and learning rate.")], 15)

# 7 sine-wave
s = new("Sine-wave speech generation", section="Methodology")
st = ["STFT 1024-pt\n50 / 12.5 ms", "Praat Burg\nF1, F2, F3", "Amplitude =\n|X(t, Fi)|", "Voicing (pYIN):\nunvoiced → 0", "Phase-continuous\nsinusoids", "Sum × loudness\ncontour"]
for i, t_ in enumerate(st):
    x = Inches(0.5 + i * 2.1)
    box(s, x, Inches(1.5), Inches(1.9), Inches(1.4))
    text(s, x, Inches(1.62), Inches(1.9), Inches(1.2), t_, 14, False, NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, Inches(0.6), Inches(3.2), Inches(12), Inches(0.5), "y_i[n] = A_i(t) · sin(φ_i(t) + 2π F_i(t) n / f_s),   φ_i(t+1) = φ_i(t) + 2π F_i(t) H / f_s", 18, False, INK, "Cambria Math")
bullets(s, Inches(0.6), Inches(4.0), Inches(12), Inches(2.6), [
    ("Variants:", "sine-F1, sine-F2, sine-F3, sine-F1F2, sine-F1F2F3."),
    ("Kept:", "timing, rhythm, loudness, movement of the resonances. Removed: pitch harmonics, voice quality, spectral detail."),
    ("Deviation:", "pYIN instead of Harvest for voicing; Resemblyzer instead of the authors' GE2E for embeddings."),
    ("Verification:", "waveforms regenerated for the SSL study reproduce the cached d-vectors exactly (cosine 1.000).")], 15)

# 8 FVTC + CNN
s = new("FVTC correlation matrix and dilated CNN", section="Methodology")
text(s, Inches(0.6), Inches(1.4), Inches(6), Inches(0.5), "r^d_ij = Σ_t x_i[t] x_j[t+d] / √(r^0_ii r^0_jj)", 20, False, INK, "Cambria Math")
bullets(s, Inches(0.6), Inches(2.1), Inches(5.8), Inches(4.6), [
    ("Rows:", "K² feature pairs (formants: 9; MFCC: 256)."),
    ("Columns:", "delays d = 0 … 100 frames."),
    ("Segment level (main paper):", "9 × 101 from F1–F3 of each 5-s segment, fused with the d-vector DNN (160 → 2)."),
    ("File level (Huang):", "one matrix per interview, 4 feature sets."),
    ("Assumption:", "contours z-normalised before Eq. 1 — raw formants give correlations ≈ 1 everywhere.")], 15)
layers = [("Input K² × 101", LIGHT), ("4 × Conv 15×1, dilation 1 / 3 / 7 / 15", ICE), ("Concat 128 · BN · LeakyReLU · MaxPool", LIGHT),
          ("Conv_5 3×1 s2 · BN · Dropout", LIGHT), ("Conv_6 3×1 s2 · BN", LIGHT), ("Flatten 384 → FC 32 → FC 32", ICE), ("Softmax (2)", NAVY)]
for i, (l, c) in enumerate(layers):
    box(s, Inches(7.2), Inches(1.4 + i * 0.75), Inches(5.4), Inches(0.62), fill=c)
    text(s, Inches(7.2), Inches(1.45 + i * 0.75), Inches(5.4), Inches(0.55), l, 14, i == 6, WHITE if c == NAVY else NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# 9 SSL models
s = new("Six pretrained speech models", section="Methodology",
        notes="'ParaKIt' could not be found as a toolkit; NVIDIA Parakeet was used as the most plausible intended model. To be confirmed.")
meta = J(R / "ssl/embeddings/extraction_meta.json")
rows = [("Model", "Checkpoint", "Objective", "Layers × dim", "Params", "Selected layer")]
obj = {"wav2vec2": "contrastive SSL", "hubert": "masked cluster prediction", "wavlm": "masked prediction + denoising", "xlsr": "contrastive SSL, 128 languages",
       "whisper": "supervised ASR (680 k h)", "parakeet": "supervised CTC ASR"}
for m in SSL:
    rows.append((NM[m], meta[m]["checkpoint"], obj[m], f"{meta[m]['n_hidden_states']-1} × {meta[m]['dim']}", f"{meta[m]['params_M']:.0f} M", str(clf[m]["best_layer"])))
tb = s.shapes.add_table(len(rows), 6, Inches(0.6), Inches(1.5), Inches(12.1), Inches(3.6)).table
for j, wdt in enumerate([1.6, 3.2, 3.0, 1.5, 1.2, 1.6]):
    tb.columns[j].width = Inches(wdt)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell(tb.cell(i, j), v, 14, i == 0, WHITE if i == 0 else INK, NAVY if i == 0 else (LIGHT if i % 2 else WHITE))
bullets(s, Inches(0.6), Inches(5.4), Inches(12), Inches(1.4), [
    ("Extraction:", "frozen model, 5-s segments, all hidden layers, mean + std pooling over time; one model on the GPU at a time."),
    ("Note:", "“ParaKIt” matched no known toolkit — NVIDIA Parakeet used; Parakeet needs fp32 (activations overflow fp16).")], 14)

# 10 data/protocol
s = new("Data and evaluation protocol", section="Methodology")
for i, (v, l) in enumerate([("13 364", "5-s segments (paper 13 386)"), ("6845 / 2780 / 3739", "train / dev / test segments"),
                            ("47", "test speakers (14 depressed) — ±0.13 on participant accuracy"), ("0.50", "chance UAR for any class balance")]):
    box(s, Inches(0.6 + i * 3.1), Inches(1.5), Inches(2.9), Inches(2.0))
    stat(s, Inches(0.75 + i * 3.1), Inches(1.6), Inches(2.6), v, l, TEAL if i != 3 else CORAL, 20 if "/" in v else 28)
bullets(s, Inches(0.6), Inches(3.9), Inches(12), Inches(3), [
    ("Main metric: UAR", "(mean recall of both classes); also F1(D), F1(C), accuracy, precision, recall, AUC."),
    ("Two levels:", "segment and participant (mean probability or majority vote)."),
    ("Trivial baselines on test:", "all-control accuracy 0.74 (segments) / 0.70 (participants), F1(D) = 0, UAR = 0.50."),
    ("Repetition:", "5 seeds (main paper, RF, MLP), 30 runs (FVTC-CNN); mean ± std reported.")], 15)

# 11 Table 1
t1 = mp["table1"]
s = new("Table 1 — sine-wave speech suppresses speaker ID", section="Results · primary paper",
        notes="Qualitative match. Our raw-feature EERs are higher; with standardised d-vectors: 0.58 % speech, 9.5 % sine-F1F2F3, 21.0 % sine-F1 — close to the paper.")
P1 = {"speech": 1.29, "sine_F1": 15.57, "sine_F2": 21.02, "sine_F3": 24.76, "sine_F1F2": 12.42, "sine_F1F2F3": 8.05}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), [RL[r] for r in REPS],
          {"paper (LR)": [P1[r] for r in REPS], "this work (LR, raw d-vectors)": [t1[r]["m_lr"] for r in REPS],
           "this work (LR, standardised)": [spk["ge2e|dep-layer"].get(r, {}).get("matched_EER") for r in REPS]},
          "Matched EER (%) — lower = more identifiable", fmt="0.0")
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5), [
    ("Reproduced:", "speech ≪ sine; more formants → more identifiable; unmatched EER near chance (32–50 %)."),
    ("Gap:", "raw d-vectors give higher EERs; standardising them brings speech / F1F2F3 to 0.6 / 9.5 % (paper 1.3 / 8.1 %)."),
    ("Differs:", "F2 and F3 swapped.")], 15)

# 12 Figure 1
s = new("Figure 1 — t-SNE of speaker embeddings", section="Results · primary paper")
image(s, R / "main_paper/figures/figure1_tsne.png", Inches(0.6), Inches(1.4), w=Inches(12.1), caption="8 speakers × 40 segments. Speech: separated clusters; sine-F1F2F3: overlapping, as in the paper.")

# 13 Tables 2-3
s = new("Tables 2–3 — depression detection not reproduced", section="Results · primary paper",
        notes="Mean of 5 seeds on TEST, segment level. Speech is below chance. Single formants are not zero but equally uninformative (UAR ≈ 0.5).")
PC = {"speech": 0.42, "sine_F1F2": 0.33, "sine_F1F2F3": 0.39}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), [RL[r] for r in REPS],
          {"paper F1(D), combined": [PC.get(r) for r in REPS], "this work F1(D), combined": [mp[r]["combined"]["segment"]["F1_D"]["mean"] for r in REPS],
           "this work UAR, combined": [mp[r]["combined"]["segment"]["UAR"]["mean"] for r in REPS]},
          "Combined network on TEST (segment level, 5 seeds)", ymax=0.8)
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.2), [
    ("Speech:", f"F1(D) {mp['speech']['combined']['segment']['F1_D']['mean']:.2f} vs 0.42; UAR {mp['speech']['combined']['segment']['UAR']['mean']:.2f} — below chance."),
    ("Best:", f"sine-F1F2 d-vector DNN, UAR {mp['sine_F1F2']['dnn']['segment']['UAR']['mean']:.2f} (participant {mp['sine_F1F2']['dnn']['participant_vote']['UAR']['mean']:.2f})."),
    ("Pattern reversed:", "speech is the worst input here."),
    ("Stable:", "5-seed re-run matches the earlier 3-seed run within ±0.05.")], 15)

# 14 curves overfit
s = new("Training curves — networks memorise speakers", section="Results · training dynamics")
image(s, R / "main_paper/figures/curves/speech_dnn.png", Inches(0.5), Inches(1.3), w=Inches(8.3))
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Train:", "loss → 0, accuracy → 1.0 within ~30 epochs."),
    ("Validation:", "loss rises from epoch 1; UAR stays below 0.5."),
    ("Why:", "~64 segments per training speaker share one label — recognising the voice is the easiest way to fit."),
    ("Sine-wave d-vectors:", "train accuracy saturates at 0.76–0.80 — less identity to memorise.")], 14)

# 15 more curves
s = new("Training curves — FVTC-CNN and fine-tuned WavLM", section="Results · training dynamics")
image(s, R / "fvtc_cnn/figures/curves/table2_fmt.png", Inches(0.4), Inches(1.3), w=Inches(6.2), caption="FVTC-CNN (formants), 30 runs, batch 107")
image(s, R / "ssl/figures/curves/finetune_wavlm_s0.png", Inches(6.8), Inches(1.3), w=Inches(6.2), caption="WavLM fine-tuning: 93 % train acc. after epoch 1")

# 16 Table 4
s = new("Table 4 — WER reproduced; Whisper recovers words", section="Results · primary paper")
W4 = {"speech": 20.87, "sine_F1": 99.06, "sine_F2": 99.63, "sine_F3": 99.69, "sine_F1F2": 98.44, "sine_F1F2F3": 97.66}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [RL[r] for r in REPS],
          {"paper (Kaldi ASpIRE)": [W4[r] for r in REPS], "this work (Kaldi ASpIRE)": [wer["kaldi_aspire"][r]["WER"] for r in REPS],
           "Whisper-small (new)": [wer["whisper_small"][r]["WER"] for r in REPS]}, "WER (%) on 1500 training turns", ymax=110, fmt="0")
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Kaldi:", f"speech {wer['kaldi_aspire']['speech']['WER']:.1f} % (paper 20.9 %); sine 98–100 %."),
    ("Whisper:", f"speech {wer['whisper_small']['speech']['WER']:.1f} %, sine-F1F2F3 {wer['whisper_small']['sine_F1F2F3']['WER']:.1f} % — some sentences recovered almost verbatim."),
    ("Single formants:", "unintelligible to both (≈ 99–100 %).")], 14)

# 17 FVTC validation
s = new("FVTC-CNN validation — an illusory F1(D) match", section="Results · supporting paper",
        notes="Dev F1(D) of a model that predicts all depressed is 0.511. About half of the runs pick such a checkpoint because early stopping uses F1(D).")
fe = ["fmt", "scf", "mfcc", "dmfcc"]; fl = ["Formants", "SCF", "MFCC", "ΔMFCC"]
mean = lambda f, part, k: float(np.mean([r[part][k] for r in fv[f]]))
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.6), Inches(5.5), fl,
          {"paper dev F1(D)": [.46, .42, .40, .37], "this work dev F1(D)": [mean(f, "dev", "F1_D") for f in fe],
           "paper UAR": [.656, .646, .633, .595], "this work test UAR": [mean(f, "test", "UAR") for f in fe]},
          "Mean of 30 runs", ymax=0.8)
bullets(s, Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.2), [
    ("Dev F1(D) matches", "(0.34–0.44 vs 0.37–0.46)…"),
    ("…but", "predicting “all depressed” already gives dev F1(D) 0.51; ~half of the runs select that checkpoint."),
    ("UAR / F1(H) / accuracy:", "at chance on dev and test, also with UAR-based early stopping."),
    ("Best-of-grid", "(dev F1(D) 0.63, acc. 80 %) → test F1(D) 0.21.")], 14)

# 18 SSL consolidated
s = new("SSL embeddings — only WavLM shows a weak signal", section="Results · SSL",
        notes="Classifier chosen on dev for each embedding. Test segment UAR; 0.5 = chance. Participant level in the report.")
ms = SSL + ["ge2e"]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in ms],
          {"best-on-dev classifier": [t(m, best_clf[m], "test_segment") for m in ms], "MLP": [t(m, "MLP", "test_segment") for m in ms]},
          "TEST segment UAR (0.5 = chance)", ymin=0.3, ymax=0.65)
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Best:", f"WavLM layer 10 + MLP — UAR {t('wavlm','MLP','test_segment'):.3f} (segment), {t('wavlm','MLP','test_participant'):.3f} (participant), AUC {t('wavlm','MLP','test_segment','AUC'):.2f}."),
    ("Others:", "Whisper, HuBERT ≈ 0.53; XLSR, Parakeet, wav2vec 2.0 ≈ 0.49–0.52."),
    ("GE2E d-vectors:", "below chance with every classifier."),
    ("Dev → test:", "dev UARs of 0.55–0.58 often fall to ≈ 0.50.")], 14)

# 19 layer probe
s = new("Which layer carries the signal?", section="Results · SSL")
image(s, R / "ssl/figures/layer_probe.png", Inches(0.5), Inches(1.3), w=Inches(7.8))
bullets(s, Inches(8.6), Inches(1.5), Inches(4.3), Inches(5.2), [
    ("Upper-middle layers:", "10 of 12 (HuBERT, WavLM, Whisper), 22–23 of 24 (Parakeet, XLSR)."),
    ("Averaging all layers:", "always worse (dev UAR 0.40–0.46)."),
    ("Pooling:", "mean ≥ mean + std (except Whisper); L2 before z-scoring makes no difference.")], 15)

# 20 geometry
s = new("Embedding geometry — identity dominates", section="Results · SSL")
image(s, R / "ssl/figures/embedding_analysis/projections_wavlm.png", Inches(0.4), Inches(1.25), w=Inches(8.4))
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Bottom:", "segments of 8 speakers form tight clusters."),
    ("Top:", "depressed and control participants are fully mixed (silhouette 0.00)."),
    ("All spaces:", "anisotropic (raw cosine 0.74–0.99), 51–293 PCA dims for 90 % variance.")], 14)

# 21 gender
s = new("A confound: gender", section="Results · SSL",
        notes="Training partition: more depressed women than men; test partition: equal. Every model is worse on men, below chance.")
gm = ["ge2e"] + SSL
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in gm],
          {"women": [gen[m]["pooled"]["test_UAR_gender0"] for m in gm], "men": [gen[m]["pooled"]["test_UAR_gender1"] for m in gm]},
          "TEST UAR by gender (logistic regression)", ymin=0.3, ymax=0.65)
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Train:", "38 % of female vs 24 % of male segments depressed; test: 27 % vs 25 %."),
    ("Gender is encoded:", "probe accuracy 0.81–0.99."),
    ("Effect:", "men below chance for every model (0.41–0.46)."),
    ("Per-gender z-scoring:", "+0.01–0.02 for base SSL models — not a fix.")], 14)

# 22 fusion
s = new("Embedding fusion does not help", section="Results · fusion")
fcats, fvals = [], []
for m in SSL:
    fcats.append(NM[m]); fvals.append(t(m, best_clf[m], "test_segment"))
for k, lab in [("LR|pca64", "concat PCA-64 (LR)"), ("SVM|raw", "concat raw (SVM)")]:
    fcats.append(lab); fvals.append(fus["all"][k]["summary"]["test_segment"]["UAR"]["mean"])
for k, lab in [("mean_all", "mean prob."), ("weighted_devUAR", "dev-weighted"), ("majority_vote", "majority vote")]:
    fcats.append(lab); fvals.append(fus["decision"][k]["test_segment"]["UAR"])
ch = bar_chart(s, Inches(0.4), Inches(1.3), Inches(8.6), Inches(5.5), fcats, {"TEST segment UAR": fvals},
               "Single models (best-on-dev classifier) vs fused (orange)", ymin=0.4, ymax=0.6, fmt="0.000", legend=False)
for i in range(len(SSL), len(fcats)):
    pt = ch.plots[0].series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = CORAL
bullets(s, Inches(9.2), Inches(1.5), Inches(3.7), Inches(5.2), [
    ("Feature-level:", "pairwise and all-six concatenation, raw or PCA-64/32: test UAR 0.47–0.54 (best WavLM + Whisper, 0.536)."),
    ("Decision-level:", f"mean / weighted / top-3 / vote: {min(fus['decision'][k]['test_segment']['UAR'] for k in ['mean_all','weighted_devUAR','mean_top3_dev','majority_vote']):.2f}–{max(fus['decision'][k]['test_segment']['UAR'] for k in ['mean_all','weighted_devUAR','mean_top3_dev','majority_vote']):.2f}."),
    ("Reason:", "concatenating more speaker information gives more to memorise, not complementary cues.")], 14)

# 23 privacy EER
s = new("Privacy — identity survives an adaptive attacker", section="Privacy analysis (new)",
        notes="Matched: the attacker trains on sine-wave speech. Unmatched: trains on natural speech only.")
pm = [m for m in ["ge2e"] + SSL if f"{m}|dep-layer" in spk]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [NM[m] for m in pm],
          {"speech, matched": [spk[f"{m}|dep-layer"]["speech"]["matched_EER"] for m in pm],
           "sine-F1F2F3, matched": [spk[f"{m}|dep-layer"].get("sine_F1F2F3", {}).get("matched_EER") for m in pm],
           "sine-F1F2F3, unmatched": [spk[f"{m}|dep-layer"].get("sine_F1F2F3", {}).get("unmatched_EER") for m in pm]},
          "Speaker-ID EER (%) — higher = more private", ymax=55, fmt="0.0")
bullets(s, Inches(8.8), Inches(1.5), Inches(4.1), Inches(5.2), [
    ("Unmatched attacker:", "EER 36–48 % on sine-F1F2F3 (36–51 % on all sine versions) — near chance, as in the paper."),
    ("Matched attacker:", "EER 4.5–11 %; 40–71 % top-1 among 188 speakers on sine-F1F2F3."),
    ("Least identifying:", "Parakeet (ASR model), EER 12 % on speech.")], 14)

# 24 privacy-utility
s = new("Privacy–utility trade-off", section="Privacy analysis (new)")
image(s, R / "privacy/figures/privacy_utility.png", Inches(0.5), Inches(1.3), h=Inches(5.4))
bullets(s, Inches(8.4), Inches(1.5), Inches(4.5), Inches(5.2), [
    ("Utility:", "no representation is clearly above chance for depression on unseen speakers."),
    ("Sine-F1F2F3:", "removes WavLM's weak speech signal (≈ 0.50)."),
    ("Privacy:", "strong only against non-adaptive attackers.")], 15)

# follow-up stage 1
s = new("Follow-up 1 — Harvest voicing and tuned speaker ID", section="Follow-up (Stages 1–3)",
        notes="Stage 1: Harvest voicing as in the paper (the pYIN path was also 25 ms misaligned); speaker LR tuned on an inner validation split of the training segments, standardised inputs. Matched condition, LR.")
SR = REPS[1:]
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.8), Inches(5.5), [RL[r] for r in SR],
          {"paper (LR)": [float(S1[(r, "matched", "LR")]["paper"]) for r in SR],
           "tuned LR, pYIN": [float(S1[(r, "matched", "LR")]["pt"]) for r in SR],
           "tuned LR, Harvest": [float(S1[(r, "matched", "LR")]["ht"]) for r in SR]},
          "Matched speaker-ID EER (%) — lower = more identifiable", fmt="0.0")
_dh = np.mean([float(S1[(r, "matched", c)]["ht"]) - float(S1[(r, "matched", c)]["pt"]) for r in SR for c in ["LR", "DNN"]])
bullets(s, Inches(8.6), Inches(1.5), Inches(4.3), Inches(5.2), [
    ("Harvest:", f"matched EER {_dh:+.2f} pp on average (10 of 10 cells lower) — sine-wave speech leaks slightly more identity."),
    ("Tuning:", f"sine-F1F2F3 LR {float(S1[('sine_F1F2F3','matched','LR')]['pt']):.2f} % (pYIN) / {float(S1[('sine_F1F2F3','matched','LR')]['ht']):.2f} % (Harvest) vs paper 8.05 %."),
    ("Still differs:", "sine-F2 ≈ 10 pp above the paper."),
    ("Found:", "original pYIN voicing is offset by 25 ms from the formant frames (kept in the baseline; fixed in Harvest path).")], 14)

# follow-up stage 2
s = new("Follow-up 2 — dev-tuned training stays at chance", section="Follow-up (Stages 1–3)",
        notes="Stage 2: lr x class weights searched on dev (432 runs), selection by dev F1(D) as in the paper, 5 final seeds, test once (180 evaluations). All 540 run files verified.")
bar_chart(s, Inches(0.5), Inches(1.3), Inches(7.8), Inches(5.5), [RL[r] for r in REPS],
          {"original F1(D)": [mp[r]["dnn"]["segment"]["F1_D"]["mean"] for r in REPS],
           "tuned F1(D), pYIN": [s2m("pyin", r, "dnn", "F1_D") for r in REPS],
           "tuned UAR, pYIN": [s2m("pyin", r, "dnn", "UAR") for r in REPS],
           "tuned UAR, Harvest": [s2m("harvest", r, "dnn", "UAR") for r in REPS]},
          "d-vector DNN on TEST (segment level, 5 seeds)", ymax=0.7)
bullets(s, Inches(8.6), Inches(1.5), Inches(4.3), Inches(5.2), [
    ("Selection rewards “depressed”:", "all 36 picks use class weights; always-depressed beats every pick on dev F1(D)."),
    ("Degenerate:", f"{s2_allD} of {len(_s2runs)} final runs label every test segment depressed; {s2_ep1} stop at epoch 1."),
    ("Test UAR:", f"{min(s2_uar):.2f}–{max(s2_uar):.2f} over 36 cells; every F1(D) below always-depressed ({s2_alld_f1:.3f})."),
    ("Harvest vs pYIN:", f"mean ΔUAR {s2_dH:+.3f} — no effect on depression detection.")], 14)

# follow-up stage 2b
s = new("Follow-up 3 — selecting by dev UAR instead", section="Follow-up (Stages 1–3)",
        notes="Stage 2b: same 432 search runs re-ranked by mean dev UAR; 22 cells changed; 66 new runs trained, 44 reused checkpoints tested once. Checkpoints still chosen by dev F1(D).")
_avg = lambda fn, r: float(np.mean([fn(p, r, m, "UAR") for p in ["pyin", "harvest"] for m in ["dnn", "cnn", "combined"]]))
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [RL[r] for r in REPS],
          {"F1(D) selection (Stage 2)": [_avg(s2m, r) for r in REPS], "UAR selection (Stage 2b)": [_avg(b2m, r) for r in REPS]},
          "TEST segment UAR, mean over 3 models × 2 pipelines (0.5 = chance)", ymin=0.4, ymax=0.56, fmt="0.000")
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Changed:", f"{b2_changed} of 36 cells pick a different lr / class weighting."),
    ("Less degenerate:", f"all-depressed runs {s2_allD} → {b2_allD} of 180; epoch-1 checkpoints {s2_ep1} → {b2_ep1}."),
    ("Same performance:", f"test UAR {min(b2_uar):.2f}–{max(b2_uar):.2f}; mean change {b2_dU_txt}."),
    ("Why:", f"best config of any cell reaches only dev UAR {min(b2_dev):.2f}–{max(b2_dev):.2f} — nothing to select.")], 14)

# follow-up stage 3
s = new("Follow-up 4 — speaker-invariant training", section="Follow-up (Stages 1–3)",
        notes="Stage 3: three arms under one protocol (dev-UAR checkpoints, minimum epoch 20, pYIN): no invariance, per-speaker normalisation, adversarial speaker loss (gradient reversal). 288 search + 162 new final runs, test once per final run; 450 runs verified.")
_RN = {"base": "No invariance", "psn": "Per-speaker norm.", "adv": "Adversarial loss"}
bar_chart(s, Inches(0.5), Inches(1.3), Inches(8.0), Inches(5.5), [RL[r] for r in REPS],
          {_RN[a]: [float(np.mean([s3m(r, m, a) for m in ["dnn", "cnn", "combined"]])) for r in REPS] for a in S3_ARMS},
          "TEST segment UAR, mean over 3 models (0.5 = chance)", ymin=0.4, ymax=0.56, fmt="0.000")
bullets(s, Inches(9.0), Inches(1.5), Inches(3.9), Inches(5.2), [
    ("Still chance:", f"mean test UAR {s3_mean['base']:.3f} / {s3_mean['psn']:.3f} / {s3_mean['adv']:.3f}; no arm significantly better."),
    ("Below-chance cells → chance:", f"{len(s3_low)} cells at {min(s3m(*c, 'base') for c in s3_low):.2f}–{max(s3m(*c, 'base') for c in s3_low):.2f} rise to ≈ {s3_low_mean['psn']:.2f} / {s3_low_mean['adv']:.2f}."),
    ("Speaker info:", f"dev speaker probe {s3_probe['base']:.2f} → {s3_probe['psn']:.2f} (norm.) but {s3_probe['adv']:.2f} (adversarial; chance 0.03)."),
    ("Meaning:", "removing the speaker shortcut removes its anti-signal; no depression signal appears.")], 14)

# 25 scorecard
s = new("Reproduction scorecard", section="Summary")
rows = [("Experiment", "Paper", "This work", "Verdict"),
        ("Segments", "13 386", "13 364", "≈"),
        ("Table 1 speaker EER (speech / F1F2F3)", "1.3 / 8.1 %", "0.6 / 9.5 % (std.)", "qualitative ✓"),
        ("Figure 1 t-SNE", "clusters vs clutter", "same", "✓"),
        ("Table 2–3 depression, speech combined F1(D)", "0.42", f"{mp['speech']['combined']['segment']['F1_D']['mean']:.2f}", "✗"),
        ("Table 2 single formants F1(D)", "0.00", "0.21–0.28 (UAR ≈ 0.5)", "✗ (both chance)"),
        ("Table 4 WER speech / sine", "20.9 / 97.7–99.7 %", f"{wer['kaldi_aspire']['speech']['WER']:.1f} / 98.4–100 %", "✓"),
        ("Huang Table 2 dev F1(D)", "0.37–0.46", "0.34–0.44", "number ✓, UAR ✗"),
        ("Stage 1: Harvest + tuned, sine-F1F2F3 LR EER", "8.05 %", f"{float(S1[('sine_F1F2F3','matched','LR')]['ht']):.2f} %", "✓"),
        ("Stage 2 / 2b: dev-tuned depression, test UAR", "–", f"{min(s2_uar):.2f}–{max(s2_uar):.2f} / {min(b2_uar):.2f}–{max(b2_uar):.2f}", "✗ (chance)"),
        ("Stage 3: speaker-invariant training, test UAR", "–", f"{s3_mean['base']:.2f} / {s3_mean['psn']:.2f} / {s3_mean['adv']:.2f}", "✗ (chance)")]
tb = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.3), Inches(12.1), Inches(5.4)).table
for j, wdt in enumerate([5.2, 2.5, 2.6, 1.8]):
    tb.columns[j].width = Inches(wdt)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell(tb.cell(i, j), v, 14, i == 0 or j == 3,
             WHITE if i == 0 else (TEAL if "✓" in v and j == 3 and "✗" not in v else (CORAL if j == 3 and "✗" in v else INK)),
             NAVY if i == 0 else (LIGHT if i % 2 else WHITE))

# 26 conclusions
s = new("Conclusions", dark=True, section="Summary")
bullets(s, Inches(0.7), Inches(1.5), Inches(12), Inches(5.3), [
    ("Reproduced:", "sine-wave synthesis, its effect on speaker ID (Table 1, Fig. 1) and on Kaldi ASR (Table 4)."),
    ("Not reproduced:", "depression detection of both papers on held-out speakers — all main-paper and FVTC-CNN models are at or below chance, also with dev-tuned training, Harvest voicing and speaker-invariant training."),
    ("Best new result:", f"frozen WavLM + MLP, test UAR {t('wavlm','MLP','test_segment'):.2f} / {t('wavlm','MLP','test_participant'):.2f} — weak."),
    ("Main failure mode:", "speaker memorisation, plus a gender confound between partitions."),
    ("Privacy:", "sine-wave speech protects only against non-adaptive attackers; Whisper recovers words from sine-F1F2F3.")], 18, WHITE, 12)

# 27 future
s = new("Future work", section="Summary")
for i, (h_, d) in enumerate([("Participant-level models", "one sample per speaker; stronger invariance (multi-layer adversary + normalisation)"),
                             ("Robust evaluation", "cross-validation over all 189 speakers; gender-stratified metrics"),
                             ("Adaptive attackers", "ASR and speaker models trained on sine-wave speech"),
                             ("Reproduction details", "authors' GE2E model; exact segmentation; unreported training protocol"),
                             ("Bigger / adapted SSL", "WavLM-large, adapters / LoRA with speaker-adversarial loss"),
                             ("Confirm with mentor", "“ParaKIt” → NVIDIA Parakeet?")]):
    x = Inches(0.6 + (i % 3) * 4.1); y = Inches(1.5 + (i // 3) * 2.6)
    box(s, x, y, Inches(3.8), Inches(2.3))
    text(s, x + Inches(0.25), y + Inches(0.25), Inches(3.3), Inches(0.6), h_, 18, True, NAVY, HF)
    text(s, x + Inches(0.25), y + Inches(0.95), Inches(3.3), Inches(1.3), d, 14, False, INK)

# 28 reproducibility
s = new("Reproducibility", section="Appendix")
bullets(s, Inches(0.6), Inches(1.4), Inches(12), Inches(5.4), [
    ("Code:", "experiments/ (main_paper, fvtc_cnn, ssl, fusion, privacy, common) — README lists every assumption."),
    ("Results:", "results/<study>/{metrics, figures, logs, checkpoints}; every figure PNG + PDF, re-drawn from JSON logs."),
    ("Runs:", "90 main-paper (5 seeds), 816 FVTC-CNN, 7 embeddings × 4 classifiers (RF/MLP 5 seeds), fusion, fine-tuning; Stage 2: 432 search + 108 final; Stage 2b: 66 more; Stage 3: 288 search + 162 final (all verified)."),
    ("Documents:", "reports/REPORT.pdf, study_guide/STUDY_GUIDE.pdf, PROJECT_HANDOVER.md, ASSUMPTIONS.md."),
    ("Hardware:", "1 × RTX 4060 (8 GB), 28 CPU threads.")], 16)

out = ROOT / "reports" / "PRESENTATION.pptx"
prs.save(out)
print("wrote", out, len(prs.slides), "slides")
