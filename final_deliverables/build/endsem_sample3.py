"""Preview of the four sample_3 slides (literature survey, Study A pipeline, Study A pipeline details, conclusion of both studies).

Re-uses the drawing helpers of endsem_sample2.py (same look: Fira Sans, navy bar, gold line). Page numbers are those the slides
will have in the final 26-slide deck (slide 10 replaced, one slide inserted after it, conclusion replaced).

    python final_deliverables/build/endsem_sample3.py  -> end_sem_slides/sample_3/sample_3_preview.pdf (+ .png per slide)
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_3"').replace("sample_2_preview.pdf", "sample_3_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 24").replace('__file__', repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_3"

# ---------------------------------------------------------------- slide 3: literature survey (one slide, like Study B)
t = page("Literature Survey (Study A)", "Four studies that shape our work", n=3) + 2
rows = [["Area", "Paper", "Core idea", "Finding / Our response"],
        ["Sine-wave speech", "Remez et al., Science 1981", "3 whistles that follow the formants still carry speech", "Listening study only &#8594; we use it as a privacy filter"],
        ["Formant coordination", "Huang et al., ICASSP 2020", "FVTC features + dilated CNN", "No privacy &#8594; we run it on sine-wave speech"],
        ["Base paper", "Dumpala et al., SMM 2021", "Sine-wave speech for private depression detection", "No training details &#8594; full rebuild"],
        ["Self-supervised speech", "wav2vec 2.0, WavLM, Whisper (2020-23)", "Features learned from huge unlabelled audio", "Not tried here &#8594; we compare all three"]]
cw = [x * 28.35 for x in (2.4, 3.0, 3.7, 4.4)]
tb = table(rows, cw, (W - sum(cw)) / 2, t, size=6.4, hl_row=3, first_bold=True)
c.setFillColor(HexColor(RED)); c.setFont("Fira-Bold", 8.5); c.drawCentredString(W / 2, H - (tb + 16), "What was missing")
for i, txt in enumerate(["No training details", "Never checked if models learn the <i>speaker</i>", "Privacy tested only with a weak attacker"]):
    box(W / 2 + (i - 1) * 112, tb + 22, 98, txt, "rbox", 7, h=22)
goal((W - TW * 0.8) / 2, tb + 56, TW * 0.8, "<b>Our question:</b> can we detect depression from speech <i>without</i> relying on who is speaking?")
c.showPage()

# ---------------------------------------------------------------- slide 9: one simple Study A pipeline
t = page("Our Pipeline (Study A)", "How the Study A results were obtained", n=9) + 26
xs = [M + 120 + i * 100 for i in range(3)]
for row, (lab, col, kind, items) in enumerate([
        ("Prepare the audio", NAVY, "box", ["DAIC-WOZ interviews<br/>(189 people)", "Cut into<br/>5-second pieces", "Turn into<br/>sine-wave speech"]),
        ("Learn and test", GREEN, "gbox", ["Features: voice +<br/>mouth movement", "Three models<br/>(DNN, CNN, combined)", "Test on new people:<br/>depression + privacy"])]):
    top = t + row * 46
    para(f'<font color="{col}"><b>{lab}</b></font>', M + 10, top + 9, 62, 9, align=2)
    for i, it in enumerate(items):
        box(xs[i], top, 86, it, kind, 7.4, h=27)
        if i: arrow(xs[i - 1] + 43, top + 13.5, xs[i] - 43, top + 13.5, col)
c.setStrokeColor(HexColor(NAVY)); c.setLineWidth(1.1)
c.line(xs[2], H - (t + 27), xs[2], H - (t + 36)); c.line(xs[2], H - (t + 36), xs[0], H - (t + 36))
arrow(xs[0], t + 36, xs[0], t + 46)
box(xs[1], t + 92, 300, "Settings chosen on validation people  &#8226;  test people used only once  &#8226;  5 runs averaged", "dbox", 7.4, h=20)
para("Extension: the same pieces also go through three pretrained speech models (wav2vec 2.0, Whisper, WavLM).", M, t + 124, TW, 7.4, align=1)
c.showPage()

# ---------------------------------------------------------------- slide 24: conclusion of both studies
t = page("Conclusion", "What both studies show", n=22) + 18
chips = {"Study A": [("Reproduced", "Privacy: speaker EER 7.65 % vs 8.05 %", "gbox"),
                     ("Not reproduced", "Depression: UAR 0.42-0.56 (chance)", "rbox"),
                     ("Extended", "WavLM: UAR 0.55, best of Study A", "gbox"),
                     ("Limit", "Smart attacker still finds the speaker", "rbox")],
         "Study B": [("Reproduced", "OpenSMILE results, within 0.01 BA", "gbox"),
                     ("Not reproduced", "ECAPA gain: fails on unseen speakers", "rbox"),
                     ("Extended", "XLS-R layer 8: BA 0.61, best result", "gbox"),
                     ("Limit", "PHQ-8 regression close to the mean", "rbox")]}
for row, (lab, items) in enumerate(chips.items()):
    top = t + row * 44
    para(f'<font color="{NAVY}"><b>{lab}</b></font>', M, top + 10, 40, 8.5, align=2)
    for i, (head, body, kind) in enumerate(items):
        box(M + 82 + i * 85, top, 76, f"<b>{head}</b><br/>{body}", kind, 6.5, h=32)
goal((W - TW * 0.85) / 2, t + 100, TW * 0.85,
     "<b>Together:</b> speaker-identity features (GE2E, ECAPA) fail on new speakers, while <b>self-supervised speech models</b> "
     "(WavLM, XLS-R) carry the best - but still modest - depression information. Speaker-independent testing is essential.")
c.showPage()
c.save()
subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "sample_3_preview.pdf"), str(OUT / "slide")], check=True)
print("wrote", OUT / "sample_3_preview.pdf")
