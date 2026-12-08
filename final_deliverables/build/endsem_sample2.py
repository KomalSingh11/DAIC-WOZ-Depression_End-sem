"""End-sem slides, sample_2: charts (figures/*.pdf for LaTeX) + a PREVIEW PDF that mimics main.tex.

LaTeX is not installed on this machine, so the preview is drawn with reportlab using the same layout,
text and numbers as end_sem_slides/sample_2/main.tex. The final look comes from compiling main.tex on Overleaf.

    python final_deliverables/build/endsem_sample1.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.colors import HexColor, white, black
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


# ---- Fira Sans (same font as \usepackage{FiraSans} in main.tex)
from matplotlib import font_manager
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
FONTS = Path(__file__).resolve().parent / "fonts"
for nm, fn in (("Fira", "Regular"), ("Fira-Bold", "Bold"), ("Fira-Italic", "Italic"), ("Fira-SemiBold", "SemiBold")):
    pdfmetrics.registerFont(TTFont(nm, str(FONTS / f"FiraSans-{fn}.ttf")))
    font_manager.fontManager.addfont(str(FONTS / f"FiraSans-{fn}.ttf"))
addMapping("Fira", 0, 0, "Fira"); addMapping("Fira", 1, 0, "Fira-Bold")
addMapping("Fira", 0, 1, "Fira-Italic"); addMapping("Fira", 1, 1, "Fira-Bold")

OUT = Path(__file__).resolve().parent.parent / "end_sem_slides" / "sample_2"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, GREEN, PLUM, RED, GRAY = "#0C284E", "#127066", "#604096", "#A62630", "#ECF1F7"
LIGHT, GOLD = "#AFC0D9", "#C9972E"

# ----------------------------------------------------------------------------- charts
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


rules, counts = ["A", "B", "C", "D", "E", "F"], [11908, 11597, 9756, 12240, 13364, 17510]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
y = list(range(len(rules)))[::-1]
ax.barh(y, counts, color=[NAVY if r == "E" else LIGHT for r in rules], edgecolor=NAVY, height=0.6)
for yi, c in zip(y, counts):
    ax.text(c + 150, yi, f"{c:,}".replace(",", " "), va="center", fontsize=8)
ax.axvline(13386, color=RED, ls="--", lw=1.6, label="paper: 13 386")
ax.legend(fontsize=8, loc="upper right", frameon=False)
ax.set_yticks(y); ax.set_yticklabels([f"Rule {r}" for r in rules])
ax.set_xlim(8000, 19500); ax.set_xlabel("number of 5-s segments")
ax.set_title("Six cutting rules vs paper", fontsize=10)
save(fig, "segmentation_rules")

xs = ["Speech", "F1F2F3", "F1F2", "F1", "F3", "F2"]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(xs, [1.29, 8.05, 12.42, 15.57, 24.76, 21.02], "-o", color=NAVY, lw=2, label="Paper")
ax.plot(xs, [2.72, 15.13, 19.57, 23.96, 25.65, 33.49], "-s", color=RED, lw=2, label="Ours")
ax.plot(xs, [0.43, 7.65, 12.22, 17.39, 22.77, 31.19], "-^", color=GREEN, lw=2, label="Ours (tuned + Harvest)")
ax.set_ylim(0, 40); ax.set_ylabel("speaker EER (%)  - higher = more private")
ax.set_xlabel(r"fewer tones = less speaker information $\rightarrow$")
ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="upper left", frameon=False)
save(fig, "speaker_eer")

models, uar = ["wav2vec2", "Whisper", "WavLM"], [0.485, 0.536, 0.543]
fig, ax = plt.subplots(figsize=(4.4, 2.4))
for i, (m, u) in enumerate(zip(models, uar)):
    ax.hlines(i, 0.45, u, color=NAVY, lw=3)
    ax.plot(u, i, "o", color=NAVY, ms=9)
    ax.text(u + 0.0035, i, f"{u:.3f}", va="center", fontsize=9, fontweight="bold")
ax.axvline(0.5, color=RED, ls="--", lw=1.6)
ax.text(0.501, len(models) - 0.5, " guessing (0.50)", color=RED, ha="left", fontsize=8)
ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
ax.set_xlim(0.45, 0.56); ax.set_ylim(-0.6, len(models) - 0.3); ax.set_xlabel("test UAR")
ax.grid(axis="x", alpha=0.3)
save(fig, "ssl_uar")

# ----------------------------------------------------------------------------- preview helpers
W, H, M = 453.54, 255.12, 28.35  # 16:9 beamer page (16 x 9 cm), 1 cm side margins
TW = W - 2 * M
N_TOTAL = 18
c = canvas.Canvas(str(OUT / "sample_2_preview.pdf"), pagesize=(W, H))
c.setTitle("End-sem slides - sample_2 (preview)")


def g(s): return f'<font color="{GREEN}"><b>{s}</b></font>'
def p(s): return f'<font color="{PLUM}"><b>{s}</b></font>'
def r(s): return f'<font color="{RED}"><b>{s}</b></font>'
def nb(s): return f'<font color="{NAVY}"><b>{s}</b></font>'


def para(text, x, top, w, size=8.5, color=black, align=0, bold=False, lead=None):
    st = ParagraphStyle("s", fontName="Fira-Bold" if bold else "Fira", fontSize=size,
                        leading=lead or size * 1.25, textColor=color, alignment=align)
    pa = Paragraph(text, st)
    _, h = pa.wrap(w, 1000)
    pa.drawOn(c, x, H - top - h)
    return top + h


def page(title, sub=None, n=None):
    bh = 42 if sub else 30
    c.setFillColor(HexColor(NAVY)); c.rect(0, H - bh, W, bh, stroke=0, fill=1)
    c.setFillColor(white); c.setFont("Fira-Bold", 12.5); c.drawString(M, H - 19, title)
    if sub:
        c.setFillColor(HexColor("#EAD9B3")); c.setFont("Fira", 8.5); c.drawString(M, H - 32, sub)
    c.setFillColor(HexColor(GOLD)); c.rect(0, 0, W, 2.6, stroke=0, fill=1)
    c.setFillColor(HexColor(NAVY)); c.setFont("Fira-Bold", 6.5)
    c.drawRightString(W - 18, 10, f"{n} / {N_TOTAL}")
    return bh + 8


def bullets(items, x, top, w, size=8.5, gap=6):
    for it in items:
        c.setFillColor(HexColor(GOLD))
        yy = H - top - size * 0.95
        tri = c.beginPath(); tri.moveTo(x, yy - 3.2); tri.lineTo(x, yy + 3.2); tri.lineTo(x + 5.5, yy); tri.close()
        c.drawPath(tri, stroke=0, fill=1)
        top = para(it, x + 11, top, w - 11, size) + gap
    return top


def block(x, top, w, title, body, color=NAVY, size=8, center=False):
    st = ParagraphStyle("b", fontName="Fira", fontSize=size, leading=size * 1.3, alignment=1 if center else 0)
    pa = Paragraph(body, st); _, bh = pa.wrap(w - 10, 1000)
    th = 14
    c.setFillColor(HexColor(GRAY)); c.roundRect(x, H - top - th - bh - 10, w, th + bh + 10, 4, stroke=0, fill=1)
    c.setFillColor(HexColor(color)); c.roundRect(x, H - top - th, w, th, 4, stroke=0, fill=1)
    c.rect(x, H - top - th, w, 4, stroke=0, fill=1)
    c.setFillColor(white); c.setFont("Fira-Bold", 8.5)
    (c.drawCentredString(x + w / 2, H - top - 10, title) if center else c.drawString(x + 5, H - top - 10, title))
    pa.drawOn(c, x + 5, H - top - th - 5 - bh)
    return top + th + bh + 10


def box(cx, cy_top, w, text, kind="box", size=6.5, h=None):
    fill, stroke, col = {"box": ("#EAEDF4", NAVY, black), "dbox": (NAVY, NAVY, white), "rbox": ("#F6E8E8", RED, black),
                         "gbox": ("#E5F1EC", GREEN, black), "red": (RED, RED, white)}[kind]
    st = ParagraphStyle("x", fontName="Fira-Bold" if kind in ("dbox", "red") else "Fira", fontSize=size,
                        leading=size * 1.2, alignment=1, textColor=col)
    pa = Paragraph(text, st); _, ph = pa.wrap(w - 6, 500)
    hh = max(h or 0, ph + 7, 17)
    c.setFillColor(HexColor(fill)); c.setStrokeColor(HexColor(stroke)); c.setLineWidth(0.7)
    c.roundRect(cx - w / 2, H - cy_top - hh, w, hh, 3, stroke=1, fill=1)
    pa.drawOn(c, cx - (w - 6) / 2, H - cy_top - hh / 2 - ph / 2)
    return hh


def arrow(x1, t1, x2, t2, color=NAVY):
    y1, y2 = H - t1, H - t2
    c.setStrokeColor(HexColor(color)); c.setFillColor(HexColor(color)); c.setLineWidth(1.1)
    c.line(x1, y1, x2, y2)
    import math
    a = math.atan2(y2 - y1, x2 - x1); L = 5
    pth = c.beginPath(); pth.moveTo(x2, y2)
    pth.lineTo(x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4))
    pth.lineTo(x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4)); pth.close()
    c.drawPath(pth, stroke=0, fill=1)


def table(rows, colw, x, top, size=6.6, header=True, stripes=True, hl_row=None, first_bold=False, align_center_from=None,
          rules=True):
    st = ParagraphStyle("t", fontName="Fira", fontSize=size, leading=size * 1.22)
    sth = ParagraphStyle("th", parent=st, fontName="Fira-Bold", textColor=white)
    data = []
    for i, row in enumerate(rows):
        cells = []
        for j, cell in enumerate(row):
            s = sth if (header and i == 0) else st
            txt = cell
            if first_bold and j == 0 and not (header and i == 0): txt = f"<b>{cell}</b>"
            if hl_row == i: txt = f'<font color="{RED}">{txt}</font>'
            if align_center_from is not None and j >= align_center_from:
                s = ParagraphStyle("c", parent=s, alignment=1)
            cells.append(Paragraph(txt, s))
        data.append(cells)
    t = Table(data, colWidths=colw)
    sty = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header: sty.append(("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)))
    if stripes:
        for i in range(2 if header else 1, len(rows), 2): sty.append(("BACKGROUND", (0, i), (-1, i), HexColor(GRAY)))
    if rules: sty.append(("LINEBELOW", (0, -1), (-1, -1), 0.8, black))
    t.setStyle(TableStyle(sty))
    tw, th = t.wrap(0, 0); t.drawOn(c, x, H - top - th)
    return top + th


def goal(x, top, w, text):
    st = ParagraphStyle("g", fontName="Fira", fontSize=8, leading=10)
    pa = Paragraph(text, st); _, h = pa.wrap(w - 22, 200)
    c.setFillColor(HexColor("#F8F0DF")); c.rect(x, H - top - h - 10, w, h + 10, stroke=0, fill=1)
    c.setFillColor(HexColor(GOLD)); c.rect(x, H - top - h - 10, 3, h + 10, stroke=0, fill=1)
    yy = H - top - 5 - 8 * 0.4
    tri = c.beginPath(); tri.moveTo(x + 9, yy - 3); tri.lineTo(x + 9, yy + 3); tri.lineTo(x + 14, yy); tri.close()
    c.setFillColor(HexColor(NAVY)); c.drawPath(tri, stroke=0, fill=1)
    pa.drawOn(c, x + 18, H - top - h - 5)
    return top + h + 10


def image(name, x, top, w, maxh):
    from reportlab.lib.utils import ImageReader
    im = ImageReader(str(FIG / f"{name}.png")); iw, ih = im.getSize()
    s = min(w / iw, maxh / ih); dw, dh = iw * s, ih * s
    c.drawImage(im, x + (w - dw) / 2, H - top - dh, dw, dh)
    return top + dh


def placeholder(title, n, text):
    page(title, n=n)
    bw, bh = TW * 0.8, 70
    x0, t0 = (W - bw) / 2, 95
    c.setStrokeColor(HexColor(RED)); c.setLineWidth(0.8); c.setFillColor(white); c.rect(x0, H - t0 - bh, bw, bh, stroke=1, fill=1)
    para("STUDY B -- TO BE FILLED (Isha Singh)", x0, t0 + 16, bw, 11, HexColor(RED), 1, True)
    para(text, x0 + 15, t0 + 38, bw - 30, 8, align=1)
    c.showPage()


# ----------------------------------------------------------------------------- slides
# 1 title (same navy bar + gold line as the other slides)
page("BTP End-Semester Presentation", n=1)
d = 14  # shift below the bar
c.setFillColor(HexColor(NAVY)); c.setFont("Fira-Bold", 17); c.drawCentredString(W / 2, H - 70 - d, "Speech, Identity, and Depression")
c.setFillColor(HexColor("#A97E26")); c.setFont("Fira-Bold", 11.5)
c.drawCentredString(W / 2, H - 90 - d, "Exploring the Overlap Through Acoustic Representations")
c.setStrokeColor(HexColor(GOLD)); c.setLineWidth(1); c.line(W / 2 - TW * 0.35, H - 98 - d, W / 2 + TW * 0.35, H - 98 - d)
c.setFillColor(black); c.setFont("Fira", 9); c.drawCentredString(W / 2 - 40, H - 114 - d, "Supervisor:")
c.setFont("Fira-Bold", 9); c.drawString(W / 2 - 14, H - 114 - d, "Dr. Mrinmoy Bhattacharjee")
c.setFillColor(HexColor("#8A8A8A")); c.setFont("Fira-Italic", 7.5); c.drawCentredString(W / 2, H - 132 - d, "Presented By:")
c.setFillColor(black); c.setFont("Fira-Bold", 8.5)
c.drawString(W / 2 - 62, H - 143 - d, "Komal Singh"); c.drawString(W / 2 + 5, H - 143 - d, "(2023UMA0217)")
c.drawString(W / 2 - 62, H - 154 - d, "Isha Singh"); c.drawString(W / 2 + 5, H - 154 - d, "(2023UMA0214)")
c.setFillColor(HexColor("#555555")); c.setFont("Fira", 7)
c.drawCentredString(W / 2, H - 174 - d, "Department of Mathematics & Computing, Indian Institute of Technology Jammu")
c.showPage()

# 2 motivation
t = page("Motivation", n=2) + 10
bullets([f"Depression changes {g('how we speak')}: slower, flatter, less energy",
         f"A recorded interview could help to {g('screen')} for depression",
         f"But the same recording also reveals {p('who')} is speaking and {p('what')} is said",
         f"A model may learn the {p('speaker')} instead of the depression"], M + 4, t, TW * 0.56, 8.5, 9)
block(M + TW * 0.6, t, TW * 0.4, "Two Complementary Studies",
      f"{nb('Study A')} - <i>hide</i> the speaker<br/><font size=7>sine-wave speech, DAIC-WOZ</font><br/><br/>"
      f'<font color="{RED}"><b>Study B</b></font> - <i>use</i> the speaker<br/><font size=7>speaker embeddings, E-DAIC</font>',
      center=True)
goal(M, 188, TW * 0.7, "Goal: depression detection that works on <b>new speakers</b> and <b>protects their identity</b>")
c.showPage()

# 3 literature table
t = page("Literature Survey (Study A)", n=3) + 2
rows = [["Area", "Paper", "Core idea", "Limitation / Our response"],
        ["Sine-wave speech", "Remez et al., Science 1981", "3 whistles that follow the formants still carry speech", "Listening study only &#8594; we use it as a privacy filter"],
        ["Vocal biomarkers", "Williamson et al., AVEC 2013", "Depression makes formant movements less coordinated", "Hand-made features &#8594; learned with a CNN"],
        ["Deep learning on DAIC-WOZ", "Ma et al., DepAudioNet 2016", "CNN + LSTM on spectrograms", "Tuned on a small dev set &#8594; we test once on new speakers"],
        ["Formant coordination", "Huang et al., ICASSP 2020", "FVTC features + dilated CNN", "No privacy &#8594; we run it on sine-wave speech"],
        ["Speaker embeddings", "Wan et al., GE2E 2018", "256-number voice “fingerprint”", "Carries identity &#8594; used as feature and as attacker"],
        ["Voice privacy", "Tomashenko et al., VoicePrivacy 2020", "Attackers know the hiding method", "Base paper skipped this &#8594; we train smarter attackers"],
        ["Base paper", "Dumpala et al., SMM 2021", "Sine-wave speech for private depression detection", "No training details, no speaker check &#8594; full rebuild"],
        ["Speaker removal", "Ravi et al., Interspeech 2022", "Remove identity while detecting depression", "&#8594; we test speaker-invariant training"],
        ["Pretrained speech models", "wav2vec 2.0, WavLM, Whisper (2020-23)", "Features learned from huge unlabelled audio", "Not tried here &#8594; we compare all three"]]
cw = [x * 28.35 for x in (2.5, 2.9, 3.6, 4.3)]
table(rows, cw, (W - sum(cw)) / 2, t, size=6.3, hl_row=7, first_bold=True)
c.showPage()

# 4 literature story (short)
t = page("From Literature to Our Question", "How the field developed, and what was missing", n=4)
axis_top = t + 40
c.setStrokeColor(HexColor(NAVY)); c.setLineWidth(1.6); arrow(M, axis_top, W - M, axis_top)
pts = [(1981, "Sine-wave speech", "box", True), (2013, "Depression changes speech", "box", False),
       (2016, "Deep learning on DAIC-WOZ", "box", True), (2020, "Formant features + CNN", "box", False),
       (2021, "Our base paper", "red", True), ("2022-23", "Big pretrained models", "gbox", False)]
for i, (yr, txt, kind, up) in enumerate(pts):
    x = M + 25 + i * (TW - 50) / 5
    c.setFillColor(HexColor(RED if kind == "red" else NAVY)); c.circle(x, H - axis_top, 2.8, stroke=0, fill=1)
    c.setFont("Fira-Bold", 6.5); c.drawCentredString(x, H - axis_top + (-9 if up else 5), str(yr))
    if up:
        box(x, axis_top - 30, 56, txt, kind, 6.5, h=20); c.setStrokeColor(HexColor(NAVY)); c.line(x, H - axis_top, x, H - axis_top + 10)
    else:
        box(x, axis_top + 10, 56, txt, kind, 6.5, h=20); c.setStrokeColor(HexColor(NAVY)); c.line(x, H - axis_top, x, H - axis_top - 10)
c.setFillColor(HexColor(RED)); c.setFont("Fira-Bold", 8.5); c.drawCentredString(W / 2, H - 132, "What was missing")
for i, txt in enumerate(["No training details", "Never checked if models learn the <i>speaker</i>", "Privacy tested only with a weak attacker"]):
    box(W / 2 + (i - 1) * 118, 140, 102, txt, "rbox", 7, h=24)
goal((W - TW * 0.8) / 2, 190, TW * 0.8, "<b>Our question:</b> can we detect depression from speech <i>without</i> relying on who is speaking?")
c.showPage()

# 5
placeholder("Literature Survey (Study B)", 5, "Literature of Study B: speaker embeddings for paralinguistics, acoustic descriptors, related work on E-DAIC, research gap.")

# 6 base paper: depression path + privacy path
t = page("Base Paper (Study A): Sine-Wave Speech", "Dumpala et al., Sine-wave speech and privacy-preserving depression detection, SMM 2021", n=6)
cm = 28.35 * 0.93                      # tikz cm -> preview pt (scaled to fit)
ox, oy = M + 4, t + 2.05 * cm          # tikz origin (x=0, y=0) in preview coords
X = lambda v: ox + v * cm
Tt = lambda v: oy - v * cm             # tikz y -> top-distance
c.setFillColor(HexColor("#E8F3EE")); c.roundRect(X(5.25), H - Tt(-0.4), 8.1 * cm, 2.35 * cm, 4, stroke=0, fill=1)
c.setFillColor(HexColor("#F7EAEA")); c.roundRect(X(5.25), H - Tt(-2.85), 8.1 * cm, 2.25 * cm, 4, stroke=0, fill=1)
c.setFont("Fira-Bold", 6.5); c.setFillColor(HexColor(GREEN)); c.drawString(X(5.32), H - Tt(1.95) - 8, "1. Task: detect depression")
c.setFillColor(HexColor(RED)); c.drawString(X(5.32), H - Tt(-2.85) + 3, "2. Privacy test: is the person still exposed?")
def nd(x, y, w, txt, kind):
    hh = box(X(x), 0, w * cm, txt, kind, 6)       # measure
    return hh
nodes = {"in": (0.9, -0.2, 1.6, "Speech segment (5 s)", "dbox"), "sw": (3.55, -0.2, 2.3, "Sine-wave speech<br/>1-3 tones follow F1, F2, F3", "box"),
         "dv": (6.6, 1.2, 2.2, "Speaker embedding (GE2E, 256)", "box"), "fv": (6.6, 0.2, 2.2, "Formant features (FVTC)", "box"),
         "dnn": (9.1, 1.2, 1.5, "DNN", "box"), "cnn": (9.1, 0.2, 1.5, "Dilated CNN", "box"),
         "out": (11.9, 0.7, 2.3, "Combined &#8594;<br/>depressed / not", "gbox"),
         "spk": (6.6, -1.15, 2.2, "Speaker identification", "box"), "asr": (6.6, -2.05, 2.2, "Speech recognition (Kaldi)", "box"),
         "eer": (9.1, -1.15, 1.5, "EER", "box"), "wer": (9.1, -2.05, 1.5, "WER", "box"),
         "pv": (11.9, -1.6, 2.3, "High EER + WER &#8594;<br/>speaker &amp; words hidden", "rbox")}
hts = {"in": 26, "sw": 26, "out": 22, "pv": 22}
for k, (x, y, w, txt, kind) in nodes.items():
    hh = hts.get(k, 17); box(X(x), Tt(y) - hh / 2, w * cm, txt, kind, 6, h=hh)
L = lambda k: (X(nodes[k][0]) - nodes[k][2] * cm / 2, Tt(nodes[k][1]))
R = lambda k: (X(nodes[k][0]) + nodes[k][2] * cm / 2, Tt(nodes[k][1]))
arrow(*R("in"), *L("sw"))
bx = R("sw")[0] + 0.3 * cm
c.setStrokeColor(HexColor(NAVY)); c.setLineWidth(1.1)
c.line(R("sw")[0], H - Tt(-0.2), bx, H - Tt(-0.2)); c.line(bx, H - Tt(1.2), bx, H - Tt(-2.05))
for k in ("dv", "fv", "spk", "asr"): arrow(bx, L(k)[1], *L(k))
for a, b in (("dv", "dnn"), ("fv", "cnn"), ("spk", "eer"), ("asr", "wer")): arrow(*R(a), *L(b))
for a, b in (("dnn", "out"), ("cnn", "out"), ("eer", "pv"), ("wer", "pv")): arrow(*R(a), *L(b))
goal((W - TW * 0.85) / 2, Tt(-2.85) + 12, TW * 0.85, "<b>Claim:</b> sine-wave speech keeps depression cues (F1(D) 0.39 vs 0.42 on speech) while hiding the speaker and the words.")
c.showPage()

# 7
placeholder("Base Paper (Study B)", 7, "Base paper of Study B: idea, pipeline (speaker embeddings + acoustic features + temporal model) and claims.")

# 8 dataset
t = page("Dataset (Study A): DAIC-WOZ", n=8) + 25
rows = [["Interviews", "189 (virtual interviewer)"], ["Label", "PHQ-8 &#8805; 10 = depressed"], ["Split", "107 / 35 / 47 speakers"],
        ["Unit", "5-s segments"], ["Inputs", "speech + 5 sine-wave versions"]]
tb = table(rows, [55, 115], M, t, size=8, header=False, stripes=False)
c.setLineWidth(0.8); c.setStrokeColor(black); c.line(M, H - t + 1, M + 170, H - t + 1)
block(M, tb + 14, TW * 0.44, "Our effort", "The paper does not describe how it cut the audio, so we <b>built and compared six rules</b>; rule E is closest.", RED)
image("segmentation_rules", M + TW * 0.47, 45, TW * 0.52, 175)
c.showPage()

# 9
placeholder("Dataset (Study B): E-DAIC", 9, "E-DAIC: participants, split, segmentation and feature files.")

# 10 journey
t = page("From Paper to Proof: Our Journey", "How the Study A results were obtained", n=10) + 20
c.setFont("Fira-Bold", 8.5)
for row, (lab, col, kind, items) in enumerate([
        ("Rebuild the paper", NAVY, "box", ["Fill in the paper's<br/>missing details", "Make sine-wave speech<br/>+ features", "Train DNN, CNN<br/>and combined model"]),
        ("Make it trustworthy", GREEN, "gbox", ["Test once,<br/>only on new speakers", "Fair score (UAR)<br/>+ 5 random seeds", "~2 000 runs<br/>re-checked by scripts"])]):
    top = t + row * 45
    c.setFillColor(HexColor(col)); c.drawRightString(M + 62, H - top - 15, lab)
    xs10 = [M + 120, M + 230, M + 340]
    for i, it in enumerate(items):
        box(xs10[i], top, 88, it, kind, 7, h=27)
        if i: arrow(xs10[i - 1] + 44, top + 13.5, xs10[i] - 44, top + 13.5, col)
arrow(M + 230, t + 45 + 27, M + 230, t + 112)
box(M + 230, t + 112, 312, "Privacy results reproduced  &#8226;  depression results at chance - and we found why", "dbox", 7.5, h=20)
c.showPage()

# 11 speaker
t = page("Results (Study A): Sine-Wave Speech Hides the Speaker", n=11)
image("speaker_eer", M, t + 2, TW * 0.56, 195)
x = M + TW * 0.6; w = TW * 0.4
t2 = block(x, t + 25, w, "Reproduced", f"Fewer tones &#8594; the speaker is {g('harder to recognise')}, the same pattern as the paper.")
t2 = block(x, t2 + 8, w, "Our effort", "Second pipeline (Harvest + tuned classifier): 3 tones <b>7.65 %</b> vs paper <b>8.05 %</b>.", RED)
para("EER = how often the speaker check is wrong. Higher = more private.", x, t2 + 6, w, 6.5)
c.showPage()

# 12 depression
t = page("Results (Study A): Depression Detection", n=12) + 25
rows = [["Model", "Input", "Paper F1(D)", "Ours F1(D)", "Ours UAR"],
        ["Speaker emb. DNN", "Speech", "0.32", "0.18", "<b>0.43</b>"], ["FVTC CNN", "Speech", "0.41", "0.27", "<b>0.48</b>"],
        ["Combined", "Speech", "0.42", "0.20", "<b>0.42</b>"], ["Speaker emb. DNN", "Sine (3 tones)", "0.26", "0.30", "<b>0.54</b>"],
        ["FVTC CNN", "Sine (3 tones)", "0.38", "0.29", "<b>0.49</b>"], ["Combined", "Sine (3 tones)", "0.39", "0.28", "<b>0.52</b>"]]
tb = table(rows, [62, 52, 38, 38, 36], M, t, size=7.3, stripes=False, align_center_from=2)
para("UAR = average recall of both classes; 0.50 = guessing.", M, tb + 6, TW * 0.55, 6.5)
x = M + TW * 0.6; w = TW * 0.4
t2 = block(x, t, w, "Not reproduced", f"All 18 models: UAR 0.42-0.56, i.e. {r('close to guessing')}.", RED)
block(x, t2 + 8, w, "Why?", f"Models {p('memorise the 107 training voices')} (train accuracy 100 %) instead of learning depression.")
c.showPage()

# 13 words + attackers
t = page("Results (Study A): Are the Words and the Speaker Really Hidden?", n=13) + 4
w = TW * 0.48
b1 = block(M, t, w, "1. Can a machine read the words?", "<br/>" * 7)
tb1 = table([["Input", "Kaldi (paper)", "Kaldi (ours)", "Whisper (ours)"],
       ["Normal speech", "20.9", "21.1", "11.9"], ["Sine (3 tones)", "97.7", "98.3", r("88.5")]],
      [58, 47, 44, 54], M + 5, t + 18, size=7, stripes=False, align_center_from=1)
para("Word error rate (%). 100 % = nothing understood.", M + 5, tb1 + 4, w, 6.3)
bullets([f"Old recogniser: words {g('hidden')}", f"New Whisper: {r('some words come back')}"], M + 4, b1 + 6, w, 7.8, 3)
x = M + TW * 0.52
b2 = block(x, t, w, "2. Can an attacker recognise the speaker?", "<br/>" * 7)
tb2 = table([["Attacker trained on", "EER", "Speaker"], ["Normal speech", "36-48 %", g("hidden")], ["Sine-wave speech", "4.5-11 %", r("found")]],
      [80, 50, 50], x + 5, t + 18, size=7, stripes=False, align_center_from=1)
para("Tested on sine-wave speech (3 tones). 50 % = guessing.", x + 5, tb2 + 4, w, 6.3)
bullets([f"Smart attacker picks the right person {r('40-71 %')} of the time among 188 (guessing: 0.5 %)"], x + 4, b2 + 6, w, 7.8, 3)
goal((W - TW * 0.8) / 2, 212, TW * 0.8, "Sine-wave speech protects privacy <b>only against attackers who do not adapt</b>.")
c.showPage()

# 14 SSL
t = page("Results (Study A): Three Pretrained Speech Models", n=14)
ti = image("ssl_uar", M, t + 25, TW * 0.55, 135)
para("Test UAR, same procedure for all three. Red line = guessing (0.50).", M, ti + 4, TW * 0.55, 6.5, align=1)
x = M + TW * 0.59 + TW * 0.205
tt = t + 18
for i, s in enumerate(["Frozen model on each 5-s segment", "Best layer chosen on dev set", "Simple classifier (LR / SVM / RF / MLP)"]):
    h = box(x, tt, 120, s, "box", 6.8, h=18)
    if i < 2: arrow(x, tt + h, x, tt + h + 7)
    tt += h + 7
block(M + TW * 0.59, tt + 6, TW * 0.41, "Best: WavLM",
      f"UAR <b>0.55</b> per segment, <b>0.57</b> per person - better than the paper's input (0.44), but {r('still weak')}.", GREEN)
c.showPage()

# 15 differences
t = page("Differences from the Paper and Why (Study A)", n=15) + 10
rows = [["Difference", "Why"], ["Speaker encoder", "authors' GE2E model is not public &#8594; used Resemblyzer"],
        ["Training settings", "optimiser, learning rate, epochs and model choice not reported"],
        ["Segment count", "cutting rule not described: 13 364 vs 13 386"], ["Depression results", "our models learn the speakers, not depression"],
        ["F1(D) only in paper", "can be high for a useless model &#8594; we added UAR"], ["Paper's Table 2", "F1(C) 0.82 with accuracy 0.58 does not add up"]]
cw = [3.6 * 28.35, 9.2 * 28.35]
table(rows, cw, (W - sum(cw)) / 2, t, size=8.2)
c.showPage()

# 16
placeholder("Results (Study B)", 16, "Study B results (tables / charts), investigation and differences.")

# 17 future
t = page("Future Work", n=17) + 10
w = TW * 0.48
items = ["One pooled sample per person (no speaker shortcut)", "Cross-validation over all 189 speakers",
         "Larger E-DAIC corpus (link to Study B)", "Attackers trained on sine-wave speech"]
block(M, t, w, "Study A", "<br/>" * 9, size=8)
bullets(items, M + 8, t + 22, w - 12, 8, 6)
x = M + TW * 0.52
block(x, t, w, "Study B", f'<br/><br/><font color="{RED}">To be filled by Isha Singh</font><br/><br/><br/>', RED, center=True)
c.showPage()
# 18 thank you
page("Thank You", n=18)
c.setFillColor(HexColor(NAVY)); c.setFont("Fira-Bold", 30); c.drawCentredString(W / 2, H - 105, "Thank You!")
c.setStrokeColor(HexColor(GOLD)); c.setLineWidth(1.2); c.line(W / 2 - TW * 0.225, H - 118, W / 2 + TW * 0.225, H - 118)
c.setFillColor(HexColor("#A97E26")); c.setFont("Fira-Bold", 14.5); c.drawCentredString(W / 2, H - 142, "Questions are welcome")
c.setFillColor(black); c.setFont("Fira", 8.5); c.drawCentredString(W / 2, H - 178, "Komal Singh   \u00b7   Isha Singh")
c.setFillColor(HexColor("#555555")); c.setFont("Fira", 7.5)
c.drawCentredString(W / 2, H - 190, "Supervisor: Dr. Mrinmoy Bhattacharjee   \u00b7   IIT Jammu")
c.showPage()
c.save()
print("preview + charts written to", OUT)
