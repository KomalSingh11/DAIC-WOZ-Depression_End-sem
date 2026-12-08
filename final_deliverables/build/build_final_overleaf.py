"""Overleaf project for the FINAL 24-slide end-sem deck.

* The 5 slides we changed are real LaTeX (from final_slides_to_paste.tex: A literature, B pipeline + models,
  C conclusion, D privacy, E future work).
* Every other slide is page N of the user's own compiled deck (original_slides.pdf), placed full-page
  (vector, unchanged); its old page number is covered and the correct "n / 24" is printed by Beamer.

    python final_deliverables/build/build_final_overleaf.py
    -> end_sem_slides/final/overleaf/{main.tex, original_slides.pdf}  and  end_sem_slides/BTP_Final_Overleaf.zip
"""
import re
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SL = HERE.parent / "end_sem_slides"
USER_PDF = Path.home() / "Downloads" / "BTP_1_FINAL_END_SEM_PPT__Copy_.pdf"
OUT = SL / "final" / "overleaf"
OUT.mkdir(parents=True, exist_ok=True)

# ---- preamble: the same as the deck (sample_2) + graphicx page inclusion
s2 = (SL / "sample_2" / "main.tex").read_text()
pre = s2[:s2.index("\\begin{document}")]
pre = pre.replace("%  BTP End-Semester Presentation -- sample_2 (16:9, official navy + gold colours)",
                  "%  BTP End-Semester Presentation -- FINAL deck (24 slides), Overleaf project")

# ---- the 5 changed slides, by label
paste = (SL / "final" / "final_slides_to_paste.tex").read_text()
frames = re.findall(r"\\begin\{frame\}.*?\\end\{frame\}", paste, flags=re.S)
assert len(frames) == 6, len(frames)
LIT, PIPE, CONCL, PRIV, FUTURE, _DIFF = frames  # order in the paste file: (A)...(F); (F) is read from sample_7 below
assert "Literature Survey" in LIT and "Pipeline and Models" in PIPE and "{Conclusion}" in CONCL
assert "Really Private" in PRIV and "{Future Work}" in FUTURE


def page(n):
    """Full-page copy of page n of the original deck, with the page number re-drawn by Beamer."""
    return rf"""{{\setbeamertemplate{{background}}{{}}\setbeamertemplate{{footline}}{{}}
\begin{{frame}}[plain]
  \begin{{tikzpicture}}[remember picture, overlay]
    \node[anchor=south west, inner sep=0] at (current page.south west)
      {{\includegraphics[width=\paperwidth, height=\paperheight, page={n}]{{original_slides.pdf}}}};
    \begin{{scope}}[shift={{(current page.south west)}}]
      \fill[white] (400pt, 2.72pt) rectangle (450.5pt, 11.32pt);   % hide the old "x / 25"
      \node[anchor=base east, inner sep=0, font=\scriptsize\bfseries, text=bnavy] at (447.56pt, 4.57pt)
        {{\insertframenumber\,/\,\inserttotalframenumber}};
    \end{{scope}}
  \end{{tikzpicture}}
\end{{frame}}}}
"""


# final order (24 slides): original page numbers or one of our LaTeX slides
DIFF = (SL / "sample_7" / "differences_slide.tex").read_text()
DIFF = DIFF[DIFF.index("\\begin{frame}"):].strip()   # slide 14 without the "Paper's Table 2" row
ORDER = [1, 2, LIT, 5, 6, 7, 8, 9, PIPE, 11, 12, PRIV, 14, DIFF, 16, 17, 18, 19, 20, 21, 22, CONCL, FUTURE, 25]
assert len(ORDER) == 24
body = []
for i, item in enumerate(ORDER, 1):
    tag = f"original page {item}" if isinstance(item, int) else "changed slide (LaTeX)"
    body.append(f"% ===================================================================== slide {i}: {tag}")
    body.append(page(item) if isinstance(item, int) else item + "\n")

main = (pre + "\\begin{document}\n\n" + "\n".join(body) + "\n\\end{document}\n")
(OUT / "main.tex").write_text(main)
shutil.copy(USER_PDF, OUT / "original_slides.pdf")
(OUT / "README.txt").write_text(
    "FINAL end-sem deck (24 slides) - Overleaf project\n\n"
    "Upload the whole zip to Overleaf (New Project -> Upload Project) and press Recompile.\n"
    "Compiler: pdfLaTeX (default). Compile twice if the page numbers look wrong at first.\n\n"
    "- Slides 3, 9, 12, 14, 22, 23 are LaTeX (literature A, pipeline + models, privacy, differences, conclusion, future work): edit them here.\n"
    "- All other slides are taken page by page from original_slides.pdf (your own compiled deck), unchanged.\n"
    "  To edit one of those, change it in your original Overleaf project and replace original_slides.pdf.\n")

body_nc = "\n".join(l for l in main.splitlines() if not l.lstrip().startswith("%"))
print("frames", body_nc.count("\\begin{frame}"), body_nc.count("\\end{frame}"), "braces", body_nc.count("{") - body_nc.count("}"),
      "tikz", body_nc.count("\\begin{tikzpicture}"), body_nc.count("\\end{tikzpicture}"),
      "non-ascii", sorted({c for c in main if ord(c) > 127}))

zp = SL / "BTP_Final_Overleaf.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("main.tex", "original_slides.pdf", "README.txt"):
        z.write(OUT / f, f)
print("wrote", zp)
