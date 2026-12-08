"""Preview of the sample_4 slide "Our Pipeline and Models (Study A)": ONE slide that replaces "Our Pipeline (Study A)"
(slide 9 of 24) and also shows the depression models and the speaker-identification models.
(The earlier two separate slides are kept in sample_4/separate_slides, built by endsem_sample4_separate.py.)

    python final_deliverables/build/endsem_sample4.py -> end_sem_slides/sample_4/sample_4_preview.pdf + .png + .pptx, main.tex
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_4"').replace("sample_2_preview.pdf", "sample_4_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 24").replace("__file__", repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_4"
fig = OUT / "figures"
if fig.exists() and not any(fig.iterdir()):
    fig.rmdir()
for old in OUT.glob("slide-*.png"):
    old.unlink()

t = page("Our Pipeline and Models (Study A)", "How the Study A results were obtained", n=9) + 8
# ---- pipeline row
bw = 66; xs = [M + 36 + i * 83 for i in range(5)]
items = [("DAIC-WOZ interviews<br/>(189 people)", "box"), ("Cut into<br/>5-second pieces", "box"), ("Turn into<br/>sine-wave speech", "box"),
         ("Features: GE2E (256),<br/>FVTC (9 x 101)", "gbox"), ("Test on new people:<br/>depression + privacy", "gbox")]
for i, (txt, kind) in enumerate(items):
    box(xs[i], t, bw + 6, txt, kind, 6.3, h=26)
    if i:
        arrow(xs[i - 1] + (bw + 6) / 2, t + 13, xs[i] - (bw + 6) / 2, t + 13)

# ---- model blocks
tb = t + 44
wl, wr = TW * 0.56, TW * 0.41
xl, xr = M, M + TW - wr


def rows(x, top, w, lines, size=6.6, lab_w=62):
    y = top
    for lab, txt in lines:
        para(f"<b>{lab}</b>", x, y, lab_w, size)
        y = para(txt, x + lab_w, y, w - lab_w, size) + 4
    return y


block(xl, tb, wl, "Depression models (as in the paper)", "<br/>" * 6 + "<br/>")
y = rows(xl + 7, tb + 20, wl - 14, [("DNN", "256 &#8594; 128 &#8594; 128 &#8594; 128 &#8594; 2"),
                                    ("Dilated CNN", "9 x 101 &#8594; 4 dilated convs (1, 3, 7, 15) &#8594; 2 convs + dropout 0.4 &#8594; 32 &#8594; 32 &#8594; 2"),
                                    ("Combined", "DNN part (128) + CNN part (32) &#8594; 160 &#8594; 2")])
para("Training: Adam (lr 0.00003), batch 16, up to 200 epochs, early stopping.", xl + 7, y + 2, wl - 14, 6.4)
block(xr, tb, wr, "Speaker identification (privacy test)", "<br/>" * 6 + "<br/>")
y = rows(xr + 7, tb + 20, wr - 14, [("Logistic regression", "256 &#8594; 188 speakers"),
                                    ("Speaker DNN", "256 &#8594; 128 &#8594; 64 &#8594; 128 &#8594; 188")], lab_w=74)
para("25 pieces to train, 15 to test per speaker.<br/>Score = EER (higher = more private).", xr + 7, y + 2, wr - 14, 6.4)

box(W / 2, tb + 106, 330, "Settings chosen on validation people  &#8226;  test people used only once  &#8226;  5 runs averaged", "dbox", 7.2, h=19)
c.showPage(); c.save()

subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "sample_4_preview.pdf"), str(OUT / "slide")], check=True)
from pptx import Presentation
from pptx.util import Emu
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
for png in sorted(OUT.glob("slide-*.png")):
    prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "sample_4_preview.pptx")
s2 = (HERE.parent / "end_sem_slides" / "sample_2" / "main.tex").read_text()
(OUT / "main.tex").write_text(s2[:s2.index("\\begin{document}")] + "\\begin{document}\n\n"
                              + (OUT / "pipeline_models_slide.tex").read_text() + "\n\\end{document}\n")
print("wrote", OUT / "sample_4_preview.pdf")
