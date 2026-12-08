"""Preview of the sample_5 slide: simplified slide 12 "Results (Study A): Is Sine-Wave Speech Really Private?" (2 x 2 picture).

    python final_deliverables/build/endsem_sample5.py -> end_sem_slides/sample_5/sample_5_preview.pdf + .png + .pptx, main.tex
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_5"').replace("sample_2_preview.pdf", "sample_5_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 24").replace("__file__", repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_5"
fig = OUT / "figures"
if fig.exists() and not any(fig.iterdir()):
    fig.rmdir()
for old in OUT.glob("slide-*.png"):
    old.unlink()

t = page("Results (Study A): Is Sine-Wave Speech Really Private?",
         "The paper's test vs. our stronger test (sine-wave speech, 3 tones)", n=12) + 10
cw, ch = 150, 44
cx1, cx2 = M + 160, M + 160 + cw + 14
# column headers
for cx, txt in ((cx1, "Can a machine read the words?"), (cx2, "Can it tell who is speaking?")):
    c.setFillColor(HexColor(NAVY)); c.setFont("Fira-Bold", 8.6); c.drawCentredString(cx, H - (t + 8), txt)
rows = [("Paper's test", NAVY, "gbox",
         [f"Old recogniser (Kaldi):<br/><b>98 %</b> of words wrong<br/>{g('Words hidden')}",
          f"Attacker trained on normal speech:<br/>error <b>36-48 %</b> (&#8776; guessing)<br/>{g('Speaker hidden')}"]),
        ("Our stronger test", RED, "rbox",
         [f"Modern recogniser (Whisper):<br/><b>88.5 %</b> of words wrong<br/>{r('About 1 word in 10 comes back')}",
          f"Attacker trained on sine-wave speech:<br/>right person <b>40-71 %</b> of the time<br/>{r('Speaker found')} (guessing: 0.5 %)"])]
for i, (lab, col, kind, cells) in enumerate(rows):
    top = t + 16 + i * (ch + 10)
    para(f'<font color="{col}"><b>{lab}</b></font>', M + 4, top + ch / 2 - 6, 70, 8.6, align=2)
    for cx, txt in zip((cx1, cx2), cells):
        box(cx, top, cw, txt, kind, 7.3, h=ch)
goal((W - TW * 0.82) / 2, t + 132, TW * 0.82, "Sine-wave speech protects privacy <b>only against tools that were not trained for it</b>.")
para("Words wrong = word error rate (100 % = nothing understood). Speaker error = EER (50 % = guessing).", M, t + 160, TW, 6.3, align=1)
c.showPage(); c.save()

subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "sample_5_preview.pdf"), str(OUT / "slide")], check=True)
from pptx import Presentation
from pptx.util import Emu
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
for png in sorted(OUT.glob("slide-*.png")):
    prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "sample_5_preview.pptx")
s2 = (HERE.parent / "end_sem_slides" / "sample_2" / "main.tex").read_text()
(OUT / "main.tex").write_text(s2[:s2.index("\\begin{document}")] + "\\begin{document}\n\n"
                              + (OUT / "privacy_slide.tex").read_text() + "\n\\end{document}\n")
print("wrote", OUT / "sample_5_preview.pdf")
