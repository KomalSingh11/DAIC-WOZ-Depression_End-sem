"""Our results laid out exactly like the tables of the two papers (same rows, columns, metrics, decimals).

For every published table: the published version ([Paper], typed from the paper) and ours in the identical layout, computed here
from the result files (read only). Output: final_deliverables/PAPER_FORMAT_TABLES.pdf

    python final_deliverables/build/build_paper_tables.py [--project /home/lokesh/DAIC-WOZ-Depression]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
OUT = Path(__file__).resolve().parent.parent / "PAPER_FORMAT_TABLES.pdf"
J = lambda p: json.load(open(p))

FD = "/usr/share/fonts/truetype/dejavu/"
for n, f in (("SF", "DejaVuSerif.ttf"), ("SF-B", "DejaVuSerif-Bold.ttf"), ("SF-I", "DejaVuSerif-Italic.ttf"), ("SS", "DejaVuSans.ttf"),
             ("SS-B", "DejaVuSans-Bold.ttf")):
    pdfmetrics.registerFont(TTFont(n, FD + f))
CAP = ParagraphStyle("cap", fontName="SF", fontSize=9, leading=11.5, spaceAfter=4)
H1 = ParagraphStyle("h1", fontName="SS-B", fontSize=15, leading=19, spaceAfter=6, textColor=colors.HexColor("#1E2761"))
H2 = ParagraphStyle("h2", fontName="SS-B", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=4, textColor=colors.HexColor("#257de0"))
TXT = ParagraphStyle("txt", fontName="SS", fontSize=8.6, leading=11.5, spaceAfter=4)
NOTE = ParagraphStyle("note", fontName="SS", fontSize=7.8, leading=10, textColor=colors.HexColor("#555555"), spaceAfter=10)
TAG = {"paper": ("[Paper]", "#5F6368"), "ours": ("[Ours]", "#028090"), "extra": ("[Ours, additional]", "#B07800")}


def ptable(caption, header, rows, kind, spans=(), colw=None, note=None, rowhdr=1):
    """Paper-style table: caption above, top/bottom thick rules, thin rule under the header, no vertical lines."""
    tag, col = TAG[kind]
    cap = Paragraph(f'<font color="{col}"><b>{tag}</b></font> {caption}', CAP)
    data = header + rows
    nh = len(header)
    st = [("FONT", (0, 0), (-1, -1), "SF", 8.6), ("FONT", (0, 0), (-1, nh - 1), "SF", 8.6),
          ("ALIGN", (rowhdr, 0), (-1, -1), "CENTER"), ("ALIGN", (0, 0), (rowhdr - 1, -1), "LEFT"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black), ("LINEBELOW", (0, nh - 1), (-1, nh - 1), 0.6, colors.black),
          ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
          ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
    if kind != "paper":
        st.append(("BACKGROUND", (0, nh), (-1, -1), colors.HexColor("#f3faf9" if kind == "ours" else "#fdf7e9")))
    for (c0, r0, c1, r1) in spans:
        st.append(("SPAN", (c0, r0), (c1, r1)))
        if r0 == r1 and c1 > c0 and r0 < nh - 1:
            st.append(("LINEBELOW", (c0, r0), (c1, r0), 0.4, colors.black))
    t = Table(data, colWidths=colw, style=TableStyle(st), hAlign="LEFT")
    items = [cap, t]
    if note:
        items.append(Spacer(1, 2)); items.append(Paragraph(note, NOTE))
    else:
        items.append(Spacer(1, 10))
    return KeepTogether(items)


f2 = lambda x: f"{x:.2f}"
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}

mp = J(R / "main_paper/metrics/summary.json")
t1 = mp["table1"]
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
wer = J(R / "privacy/metrics_wer.json")

story = [Paragraph("Results in the format of the published tables", H1),
         Paragraph("Each published table is reproduced in its original layout (same rows, columns, metrics and decimals). "
                   "<b>[Paper]</b> = values printed in the paper. <b>[Ours]</b> = our reproduction of the same experiment, closest to the "
                   "paper's protocol, on the official AVEC 2017 test partition (base paper) or development partition (supporting paper, as in "
                   "that paper). <b>[Ours, additional]</b> = the same table under a variant the paper leaves open (evaluation level, tuning, "
                   "test partition). All [Ours] values are computed from the project's result files by "
                   "<font name='SS'>final_deliverables/build/build_paper_tables.py</font>; depression results are means over 5 seeds "
                   "(base paper) or 30 runs (supporting paper).", TXT),
         Paragraph("Dumpala et al., <i>Sine-Wave Speech and Privacy-Preserving Depression Detection</i>, SMM 2021 (base paper)", H2)]

# ---------------------------------------------------------------- Dumpala Table 1
P1 = {"speech": (1.29, 0.97, None, None), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
hdr1 = [["Input Representation", "Matched", "", "Unmatched", ""], ["", "Logistic Regressor", "DNN", "Logistic Regressor", "DNN"]]
sp1 = [(1, 0, 2, 0), (3, 0, 4, 0), (0, 0, 0, 1)]
cw1 = [3.9 * cm, 3.0 * cm, 2.0 * cm, 3.0 * cm, 2.0 * cm]
cap1 = ("Table 1: Speaker classification performance in terms of EER (%) when the train and test representations are matched "
        "(same train and test representations) and unmatched (trained with speech and tested with different sine-wave representations).")
fmt = lambda v: "–" if v is None else f"{v:.2f}"
story.append(ptable(cap1, hdr1, [[RL[r]] + [fmt(v) for v in P1[r]] for r in REPS], "paper", sp1, cw1))
rows = [[RL[r], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]), "–" if r == "speech" else f2(t1[r]["u_lr"]), "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS]
story.append(ptable(cap1, hdr1, rows, "ours", sp1, cw1,
                    "Ours: Resemblyzer GE2E d-vectors (authors' model not public), pYIN voicing, sklearn-default LR, DNN 128-64-128, "
                    "188 speakers × 25 train / 15 test segments, as in the paper."))
g = lambda r, c, cl: float(S1[(r, c, cl)]["ht"])
rows = [[RL[r], f2(g(r, "matched", "LR")), f2(g(r, "matched", "DNN")), "–" if r == "speech" else f2(g(r, "unmatched", "LR")),
         "–" if r == "speech" else f2(g(r, "unmatched", "DNN"))] for r in REPS]
story.append(ptable(cap1, hdr1, rows, "extra", sp1, cw1,
                    "Additional: Harvest voicing (as in the paper) and standardised inputs with hyper-parameters chosen on an inner "
                    "validation split of the training segments (Stage 1); DNN mean of 5 seeds."))

# ---------------------------------------------------------------- Dumpala Table 2
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
hdr2 = [["Input Represent", "Spk-Emb", "", "", "FVTC-Formants", "", ""], ["", "F1 (D)", "F1 (C)", "Acc.", "F1 (D)", "F1 (C)", "Acc."]]
sp2 = [(1, 0, 3, 0), (4, 0, 6, 0), (0, 0, 0, 1)]
cw2 = [3.0 * cm] + [1.55 * cm] * 6
cap2 = ("Table 2: Depression detection performance using different sine-wave representations of speech. The speaker-specific "
        "embeddings (spk-Emb) and FVTC-Formants are considered to train and test the DNN and dilated CNN models, respectively.")
story.append(PageBreak())
story.append(ptable(cap2, hdr2, [[RL[r]] + [f2(v) for v in P2[r]] for r in REPS], "paper", sp2, cw2))


def lvl_rows(models, lvl, reps):
    return [[RL[r]] + [f2(mp[r][m][lvl][k]["mean"]) for m in models for k in ("F1_D", "F1_C", "Acc")] for r in reps]


story.append(ptable(cap2, hdr2, lvl_rows(["dnn", "cnn"], "segment", REPS), "ours", sp2, cw2,
                    "Ours: segment level (one decision per 5-s segment, 3739 test segments), mean of 5 seeds; Adam lr 3e-5, batch 16, "
                    "≤ 200 epochs, epoch chosen on dev macro-F1. Test UAR of these models: "
                    + ", ".join(f"{RL[r]} {mp[r]['dnn']['segment']['UAR']['mean']:.2f}/{mp[r]['cnn']['segment']['UAR']['mean']:.2f}" for r in REPS)
                    + " (Spk-Emb/FVTC; chance 0.50)."))
story.append(ptable(cap2, hdr2, lvl_rows(["dnn", "cnn"], "participant_vote", REPS), "extra", sp2, cw2,
                    "Additional: participant level (majority vote over each participant's segments, 47 test participants); same models. "
                    "The paper does not state which level it reports."))

# ---------------------------------------------------------------- Dumpala Table 3
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
R3 = ["speech", "sine_F1F2", "sine_F1F2F3"]
hdr3 = [["Input Represent", "F1 (D)", "F1 (C)", "Acc."]]
cw3 = [3.0 * cm] + [1.7 * cm] * 3
cap3 = "Table 3: Depression detection performance when speaker embeddings are combined with FVTC-Formants."
story.append(ptable(cap3, hdr3, [[RL[r]] + [f2(v) for v in P3[r]] for r in R3], "paper", (), cw3))
story.append(ptable(cap3, hdr3, lvl_rows(["combined"], "segment", R3), "ours", (), cw3,
                    "Ours: combined network (DNN branch 128 + CNN branch 32 → softmax 2), segment level, mean of 5 seeds. Test UAR: "
                    + ", ".join(f"{RL[r]} {mp[r]['combined']['segment']['UAR']['mean']:.2f}" for r in R3)
                    + ". Rows for sine-F1/F2/F3 (not reported in the paper) are in RESULTS_COMPARISON_TABLES.pdf."))
story.append(ptable(cap3, hdr3, lvl_rows(["combined"], "participant_vote", R3), "extra", (), cw3,
                    "Additional: participant level (majority vote), same models."))

# ---------------------------------------------------------------- Dumpala Table 4
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
      "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
hdr4 = [["Input Representation", "WER (%)", "Sub. (%)", "Ins. (%)", "Del. (%)"]]
cw4 = [3.4 * cm] + [1.9 * cm] * 4
cap4 = ("Table 4: ASR performance when tested with different sine-wave representations of speech. Sub., Ins., Del. refer to "
        "substitution, insertion and deletion errors, respectively.")
story.append(PageBreak())
story.append(ptable(cap4, hdr4, [[RL[r]] + [f"{v:.2f}" if v else "0.0" for v in P4[r]] for r in REPS], "paper", (), cw4))
story.append(ptable(cap4, hdr4, [[RL[r]] + [f"{wer['kaldi_aspire'][r][k]:.2f}" for k in ("WER", "Sub", "Ins", "Del")] for r in REPS], "ours", (), cw4,
                    "Ours: the same Kaldi ASpIRE chain model (via Vosk) on 1500 complete training-participant turns (2–20 s) instead of the "
                    "7255 training segments (segment-level reference texts are not exact)."))
story.append(ptable(cap4, hdr4, [[RL[r]] + [f"{wer['whisper_small'][r][k]:.2f}" for k in ("WER", "Sub", "Ins", "Del")] for r in REPS], "extra", (), cw4,
                    "Additional: Whisper-small (a modern ASR model, not in the paper) on the same turns."))

# ---------------------------------------------------------------- Huang Table 1
story.append(Paragraph("Huang, Epps &amp; Joachim, <i>Exploiting Vocal Tract Coordination Using Dilated CNNs for Depression Detection "
                       "in Naturalistic Environments</i>, ICASSP 2020 (supporting paper)", H2))
FE = [("fmt", "Formants"), ("scf", "SCF"), ("mfcc", "MFCCs"), ("dmfcc", "dMFCCs")]
PH1 = {"fmt": (0.373, 71.1, 0.615, 85.7), "scf": (0.386, 60.2, 0.500, 82.9), "mfcc": (0.468, 80.5, 0.700, 82.9), "dmfcc": (0.366, 64.8, 0.588, 80.0)}
hdrh1 = [["", "SH2-FS", "", "DAIC-WOZ", ""], ["", "F1 (D)", "Accuracy", "F1 (D)", "Accuracy"]]
sph1 = [(1, 0, 2, 0), (3, 0, 4, 0), (0, 0, 0, 1)]
cwh1 = [2.6 * cm] + [2.0 * cm] * 4
caph1 = "Table 1: F1(depression) and accuracy on SH2-FS and DAIC-WOZ, for which the chance-level F1(D) are 0.264 and 0.286 respectively."
story.append(ptable(caph1, hdrh1, [[n, f"{PH1[f][0]:.3f}", f"{PH1[f][1]:.1f}%", f"{PH1[f][2]:.3f}", f"{PH1[f][3]:.1f}%"] for f, n in FE], "paper", sph1, cwh1))
best = {f: max(J(R / f"fvtc_cnn/metrics/grid_{f}.json"), key=lambda x: (x["dev"]["F1_D"], x["dev"]["Acc"])) for f, _ in FE}
story.append(ptable(caph1, hdrh1, [[n, "n/a", "n/a", f"{best[f]['dev']['F1_D']:.3f}", f"{100 * best[f]['dev']['Acc']:.1f}%"] for f, n in FE], "ours", sph1, cwh1,
                    "Ours: DAIC-WOZ development set, best run of the lr {1e-3 … 1e-6} × dropout {0.2, 0.3, 0.4} grid (3 runs each) by dev "
                    "F1(D), as in the paper. SH2-FS is not available (n/a). An 'everyone depressed' classifier scores F1(D) 0.511 on this "
                    "dev set (12 of 35 depressed); the paper's 0.286 is a different chance definition."))
story.append(ptable(caph1, hdrh1, [[n, "n/a", "n/a", f"{best[f]['test']['F1_D']:.3f}", f"{100 * best[f]['test']['Acc']:.1f}%"] for f, n in FE], "extra", sph1, cwh1,
                    "Additional: the same selected configurations evaluated once on the DAIC-WOZ test partition (47 speakers)."))

# ---------------------------------------------------------------- Huang Table 2 (DAIC-WOZ FVTC-CNN rows)
PH2 = {"fmt": (0.46, 0.82, 73.5, 0.656), "scf": (0.42, 0.78, 69.6, 0.646), "mfcc": (0.40, 0.84, 74.8, 0.633), "dmfcc": (0.37, 0.77, 75.2, 0.595)}
NM2 = {"fmt": "FVTC-CNN (FMT)", "scf": "FVTC-CNN (SCF)", "mfcc": "FVTC-CNN (MFCC)", "dmfcc": "FVTC-CNN (dMFCC)"}
hdrh2 = [["", "", "F1(D)/F1(H)", "Accuracy", "UAR"]]
cwh2 = [1.9 * cm, 3.4 * cm, 2.4 * cm, 2.0 * cm, 1.6 * cm]
caph2 = "Table 2: Result comparisons for FVTC-CNN (DAIC-WOZ rows of the proposed FVTC-CNN; baseline rows of other systems omitted)."
story.append(PageBreak())


def h2rows(get):
    rows = []
    for i, (f, _) in enumerate(FE):
        a, b, c, d = get(f)
        rows.append(["DAIC-WOZ" if i == 0 else "", NM2[f], f"{a:.2f}/{b:.2f}", f"{c:.1f}%", f"{d:.3f}"])
    return rows


story.append(ptable(caph2, hdrh2, h2rows(lambda f: PH2[f]), "paper", [(0, 1, 0, 4)], cwh2, rowhdr=2))
m30 = lambda f, part, k, fn="table2": float(np.mean([x[part][k] for x in J(R / f"fvtc_cnn/metrics/{fn}_{f}.json")]))
story.append(ptable(caph2, hdrh2, h2rows(lambda f: (m30(f, "dev", "F1_D"), m30(f, "dev", "F1_C"), 100 * m30(f, "dev", "Acc"), m30(f, "dev", "UAR"))),
                    "ours", [(0, 1, 0, 4)], cwh2,
                    "Ours: DAIC-WOZ development set, mean of 30 runs (lr 3e-5, dropout 0.4, D = 100, batch 107, early stopping on dev "
                    "F1(D)), as in the paper. F1(H) = F1 of the healthy (control) class.", rowhdr=2))
story.append(ptable(caph2, hdrh2, h2rows(lambda f: (m30(f, "test", "F1_D"), m30(f, "test", "F1_C"), 100 * m30(f, "test", "Acc"), m30(f, "test", "UAR"))),
                    "extra", [(0, 1, 0, 4)], cwh2,
                    "Additional: the same 30 runs per feature set evaluated on the DAIC-WOZ test partition.", rowhdr=2))

story.append(Paragraph("Reading the comparison", H2))
story.append(Paragraph(
    "Tables 1 and 4 of the base paper reproduce (same ordering, unmatched EER near chance, WER ≈ 98–100 % on sine-wave speech). "
    "Tables 2 and 3 do not: our F1(D) values are not zero for single formants, are lower for speech, and the accompanying UAR (given in "
    "the notes) is at chance for every input. For the supporting paper, the development-set F1(D) is close to the published values, "
    "but accuracy and UAR are much lower, and the selected configurations do not transfer to the test partition. Full context, every "
    "other model and all follow-up stages: RESULTS_COMPARISON_TABLES.pdf and FINAL_RESEARCH_REPORT.pdf.", TXT))


def deco(c, d):
    c.saveState(); c.setFont("SS", 7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(1.8 * cm, 1.1 * cm, "Results in the format of the published tables — DAIC-WOZ sine-wave speech project")
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                  title="Results in the format of the published tables").build(story, onFirstPage=deco, onLaterPages=deco)
print("wrote", OUT)
