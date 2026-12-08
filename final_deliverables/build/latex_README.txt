BTP Final Presentation (LaTeX Beamer) -- how to use on Overleaf
=================================================================

Files:  main.tex  -- the whole presentation (23 slides, 4:3, Madrid theme with section bar, like the sample deck).
                     All diagrams and charts are drawn in LaTeX (TikZ / pgfplots): no image files are needed.

Upload (choose one):
  A) Overleaf -> New Project -> Upload Project -> choose BTP_Final_Presentation_LaTeX.zip
  B) In your existing project: click Upload and upload main.tex (replace the existing main.tex).
Compiler: pdfLaTeX (Overleaf default).

Slide plan:
  1 Title
  Introduction:        2 Speech carries more than words (common) | 3 Motivation (common)
  Base Paper & Data:   4 Base paper -- Study A | 5 Base paper -- Study B (placeholder)
                       6 Dataset -- Study A (six segmentation rules chart) | 7 Dataset -- Study B (placeholder)
  Literature:          8-10 Study A | 11-13 Study B (placeholders)
  Results (A):         14 Our effort (two flowcharts) | 15 Speaker ID (line chart) | 16 Depression (table)
                       17 Speech recognition + stronger attackers | 18 Six SSL models (lollipop chart)
                       19 Investigation (flowchart of stages 1-3) | 20 Differences from the paper and why
  Study B:             21 Results -- Study B (placeholder)
  References:          22 References
  Future work:         23 Future work (Study A filled, Study B box empty)

Editing Study B slides: search main.tex for  \placeholderB{  and replace that line with normal slide content.
Flowchart boxes:  \node[box=3cm] (name) {text};   dark box: dbox,  red box: rbox,  green box: gbox;  arrows: \draw[arr] (a) -- (b);
"Our effort" boxes:  \effort{text}
All Study A numbers were generated from the project's verified result files (final_deliverables/build/build_latex_slides.py).
