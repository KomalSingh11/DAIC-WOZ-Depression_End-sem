"""Build the FINAL end-sem deck from the user's final PDF + the sample_3 slides.

* user's deck: ~/Downloads/BTP_1_FINAL_END_SEM_PPT__Copy_.pdf (25 slides, compiled in Overleaf)
* replaced: slides 3 + 4 (one literature slide, like Study B), slide 10 (Study A pipeline), slide 23 "Conclusion (Study B)" (both studies)
* inserted: "Pipeline Details (Study A)" after slide 10  -> 25 slides
* every kept slide gets its page number rewritten to "n / 25" (same font, colour and position)

All pages are rendered at 300 dpi (pdftoppm), so the result is a sharp image-based PDF + PPTX.

    python final_deliverables/build/final_ppt.py [--calibrate]
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
USER = Path.home() / "Downloads" / "BTP_1_FINAL_END_SEM_PPT__Copy_.pdf"
NEW = HERE.parent / "end_sem_slides" / "sample_3" / "sample_3_preview.pdf"
NEW4 = HERE.parent / "end_sem_slides" / "sample_4" / "sample_4_preview.pdf"   # slide 9: pipeline + models
NEW5 = HERE.parent / "end_sem_slides" / "sample_5" / "sample_5_preview.pdf"   # slide 12: simplified privacy results
NEW6 = HERE.parent / "end_sem_slides" / "sample_6" / "sample_6_preview.pdf"   # slide 23: future work (Study A extended)
NEW7 = HERE.parent / "end_sem_slides" / "sample_7" / "sample_7_preview.pdf"   # slide 14: differences (last row removed)
OUTDIR = HERE.parent / "end_sem_slides" / "final"
OUTDIR.mkdir(parents=True, exist_ok=True)
DPI = 300
S = DPI / 72.0
NAVY = (12, 40, 78)
FONT = ImageFont.truetype(str(HERE / "fonts" / "FiraSans-Bold.ttf"), round(6.55 * S))
RIGHT_PT, BASE_PT = 447.56, 250.55        # right edge and baseline of the page number (from pdftotext -bbox)
PATCH_PT = (400.0, 243.8, 450.5, 252.4)   # white box over the old number (above the gold line)


def render(pdf, prefix, td):
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", str(pdf), f"{td}/{prefix}"], check=True)
    return sorted(Path(td).glob(f"{prefix}-*.png"))


def renumber(img, n, total):
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = (v * S for v in PATCH_PT)
    d.rectangle([x0, y0, x1, y1], fill="white")
    d.text((RIGHT_PT * S, BASE_PT * S), f"{n} / {total}", font=FONT, fill=NAVY, anchor="rs")
    return img


with tempfile.TemporaryDirectory() as td:
    u = render(USER, "u", td)
    assert len(u) == 25, len(u)
    if "--calibrate" in sys.argv:  # compare our redrawn "2 / 25" with the original
        orig = Image.open(u[1]).convert("RGB")
        box = tuple(round(v * S) for v in (395, 240, 453, 255))
        a = orig.crop(box); b = renumber(orig.copy(), 2, 25).crop(box)
        both = Image.new("RGB", (a.width, a.height * 2 + 10), "red"); both.paste(a, (0, 0)); both.paste(b, (0, a.height + 10))
        both.resize((both.width * 2, both.height * 2)).save(OUTDIR / "calibration.png"); print("wrote calibration.png"); sys.exit()
    s = render(NEW, "s", td)
    assert len(s) == 3, len(s)
    k = render(NEW4, "k", td)
    assert len(k) == 1, len(k)
    v = render(NEW5, "v", td)
    assert len(v) == 1, len(v)
    fw = render(NEW6, "w", td)
    assert len(fw) == 1, len(fw)
    d7 = render(NEW7, "d", td)
    assert len(d7) == 1, len(d7)
    # final order: (source image, needs renumbering)
    # slides 3+4 -> one literature slide; slide 10 -> one simple pipeline slide; slide 23 -> joint conclusion  (24 slides)
    order = [(u[0], True), (u[1], True), (s[0], False)] + [(u[i], True) for i in range(4, 9)] + [(k[0], False)] \
        + [(u[10], True), (u[11], True), (v[0], False), (u[13], True), (d7[0], False)] + [(u[i], True) for i in range(15, 22)] \
        + [(s[2], False), (fw[0], False), (u[24], True)]
    total = len(order)
    pages = []
    for n, (path, fix) in enumerate(order, 1):
        img = Image.open(path).convert("RGB")
        if fix:
            img = renumber(img, n, total)
        pages.append(img)

    # PDF (page size = beamer 16:9, 453.54 x 255.12 pt)
    pdf_path = OUTDIR / "BTP_1_FINAL_END_SEM_PPT_updated.pdf"
    pages[0].save(pdf_path, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    # PPTX
    from pptx import Presentation
    from pptx.util import Emu
    prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    for i, img in enumerate(pages, 1):
        f = Path(td) / f"final-{i:02d}.png"; img.save(f)
        sl = prs.slides.add_slide(prs.slide_layouts[6]); sl.shapes.add_picture(str(f), 0, 0, prs.slide_width, prs.slide_height)
    prs.save(OUTDIR / "BTP_1_FINAL_END_SEM_PPT_updated.pptx")
print("wrote", pdf_path, "and .pptx,", total, "slides")
