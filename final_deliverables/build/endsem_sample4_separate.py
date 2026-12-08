"""Preview of the sample_4 slide "Model Architecture (Study A)" (to go after "Our Pipeline (Study A)", slide 10 of 25).

    python final_deliverables/build/endsem_sample4.py -> end_sem_slides/sample_4/separate_slides_preview.pdf + .png + .pptx, main.tex
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_4" / "separate_slides"').replace("sample_2_preview.pdf", "separate_slides_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 26").replace("__file__", repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_4" / "separate_slides"
for d in (OUT / "figures",):
    if d.exists() and not any(d.iterdir()):
        d.rmdir()

t = page("Model Architecture (Study A)", "The three depression models of the base paper", n=10) + 4
gap = 8; w1, w2, w3 = TW * 0.315, TW * 0.34, TW * 0.315
x1 = M; x2 = x1 + w1 + gap * 0.5; x3 = x2 + w2 + gap * 0.5
bh = 150
for x, w, title in ((x1, w1, "1. DNN"), (x2, w2, "2. Dilated CNN"), (x3, w3, "3. Combined network")):
    block(x, t, w, title, "<br/>" * 12, center=True)


def chain(cx, top, w, items, gap=6, hh=17):
    y = top
    for i, (txt, kind) in enumerate(items):
        real = box(cx, y, w, txt, kind, 6.4, h=hh)   # box() returns its real height (2-line boxes are taller)
        if i < len(items) - 1:
            arrow(cx, y + real, cx, y + real + gap)
        y += real + gap


chain(x1 + w1 / 2, t + 20, w1 - 22, [("Input: speaker embedding<br/>(GE2E, 256 numbers)", "gbox"), ("Dense 128 (ReLU)", "box"),
                                     ("Dense 128 (ReLU)", "box"), ("Dense 128 (ReLU)", "box"), ("Depressed / not", "dbox")])
chain(x2 + w2 / 2, t + 20, w2 - 22, [("Input: FVTC table<br/>(9 x 101)", "gbox"), ("4 dilated convs in parallel<br/>(dilation 1, 3, 7, 15)", "box"),
                                     ("2 more convs + pooling,<br/>dropout 0.4", "box"), ("Dense 32 &#8594; 32", "box"), ("Depressed / not", "dbox")])
cx = x3 + w3 / 2
box(cx - 24, t + 22, 42, "DNN part<br/>(128)", "gbox", 6.4, h=22); box(cx + 24, t + 22, 42, "CNN part<br/>(32)", "gbox", 6.4, h=22)
arrow(cx - 24, t + 44, cx - 6, t + 58); arrow(cx + 24, t + 44, cx + 6, t + 58)
box(cx, t + 58, w3 - 22, "Join both (160)", "box", 6.4, h=18)
arrow(cx, t + 76, cx, t + 86)
box(cx, t + 86, w3 - 22, "Depressed / not", "dbox", 6.4, h=18)
para("Voice fingerprint + mouth-movement pattern together; the paper's best model.", x3 + 8, t + 114, w3 - 16, 6.3, align=1)
goal((W - TW * 0.88) / 2, t + 158, TW * 0.88,
     "<b>Same training for all:</b> Adam (learning rate 0.00003), batch 16, up to 200 epochs, early stopping, 5 runs averaged.")
c.showPage()

# ---------------------------------------------------------------- slide 11: speaker identification (privacy test)
t = page("Speaker Identification (Study A)", "The privacy test: can a model tell who is speaking?", n=11) + 4
w1, w2, w3 = TW * 0.30, TW * 0.30, TW * 0.37
x1 = M; x2 = x1 + w1 + 6; x3 = x2 + w2 + 6
for x, w, title in ((x1, w1, "1. Logistic regression"), (x2, w2, "2. Speaker DNN"), (x3, w3, "3. How the test works")):
    block(x, t, w, title, "<br/>" * 12, center=True)
chain(x1 + w1 / 2, t + 20, w1 - 20, [("Input: speaker embedding<br/>(GE2E, 256 numbers)", "gbox"), ("One score per speaker<br/>(softmax)", "box"),
                                     ("Who is speaking?", "dbox")])
chain(x2 + w2 / 2, t + 20, w2 - 20, [("Input: speaker embedding<br/>(256 numbers)", "gbox"), ("Dense 128 (ReLU)", "box"),
                                     ("Dense 64 (ReLU)", "box"), ("Dense 128 (ReLU)", "box"), ("One output per speaker (188)", "dbox")])
bullets(["<b>188 speakers</b>: 25 pieces each to train, 15 to test",
         "<b>Matched:</b> the attacker trains on the same kind of audio (sine-wave)",
         "<b>Unmatched:</b> the attacker trains on normal speech only",
         f"<b>Score: EER</b> - 0 % = always identified, 50 % = guessing; {g('higher = more private')}"], x3 + 8, t + 22, w3 - 14, 7.2, 5)
goal((W - TW * 0.88) / 2, t + 158, TW * 0.88,
     "<b>Same speaker models as the paper</b>, so our EER compares directly with its Table 1. Speaker DNN: Adam (learning rate 0.001), batch 16, 200 epochs.")
c.showPage(); c.save()

subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "separate_slides_preview.pdf"), str(OUT / "slide")], check=True)
from pptx import Presentation
from pptx.util import Emu
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
for png in sorted(OUT.glob("slide-*.png")):
    prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "separate_slides_preview.pptx")
# a stand-alone main.tex (sample_2 preamble + this slide) to compile and check in Overleaf
s2 = (HERE.parent / "end_sem_slides" / "sample_2" / "main.tex").read_text()
(OUT / "main.tex").write_text(s2[:s2.index("\\begin{document}")] + "\\begin{document}\n\n"
                              + (OUT / "architecture_slide.tex").read_text() + "\n"
                              + (OUT / "speaker_id_slide.tex").read_text() + "\n\\end{document}\n")
print("wrote", OUT / "separate_slides_preview.pdf")
