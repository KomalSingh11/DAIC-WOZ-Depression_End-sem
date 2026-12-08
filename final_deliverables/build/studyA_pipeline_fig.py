"""Study A pipeline figure for the combined end-sem report, in the same style as Study B's Figure
(blue = as in the reference paper, orange = added / changed in this work).

    python final_deliverables/build/studyA_pipeline_fig.py  -> final_deliverables/build/figures/studyA_pipeline.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "studyA_pipeline.png"
BLUE, ORANGE, EDGE, TXT = "#DCE7F5", "#FCE3C4", "#33475B", "#33475B"

W, H = 17.5, 6.7
fig = plt.figure(figsize=(W, H), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

BW, BH = 3.55, 2.1
xs = [0.35 + i * 4.35 for i in range(4)]
top, bot = 4.15, 1.2

boxes = [  # (x, y, title, body, colour)
    (xs[0], top, "DAIC-WOZ interview", "189 participants\nPHQ-8 labels\n107 / 35 / 47 split", BLUE),
    (xs[1], top, "Segmentation", "rule E (6 rules compared)\n5-s pieces, participant only\n13,364 pieces", ORANGE),
    (xs[2], top, "Sine-wave speech", "Praat formants F1-F3\nvoicing: Harvest (+ pYIN)\n5 versions (F1 ... F1F2F3)", BLUE),
    (xs[3], top, "Features", "GE2E d-vector (256)\nvia Resemblyzer\nFVTC 9 x 101 (centred)", ORANGE),
    (xs[3], bot, "Depression models", "DNN on GE2E\ndilated CNN on FVTC\ncombined network", BLUE),
    (xs[2], bot, "Evaluation", "new speakers, test once\nF1(D) + UAR\nper piece and per person", ORANGE),
    (xs[1], bot, "Privacy tests", "speaker EER\n(matched / unmatched)\nKaldi speech recognition", BLUE),
    (xs[0], bot, "Extensions", "wav2vec 2.0 · Whisper · WavLM\nsmarter attacker, Whisper ASR\nStages 1-3 (why at chance)", ORANGE),
]
centers = []
for x, y, title, body, col in boxes:
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.25", fc=col, ec=EDGE, lw=2))
    ax.text(x + BW / 2, y + BH - 0.42, title, ha="center", va="center", fontsize=17, fontweight="bold", color="#1F2D3A")
    ax.text(x + BW / 2, y + BH / 2 - 0.3, body, ha="center", va="center", fontsize=13.2, color=TXT, linespacing=1.25)
    centers.append((x, y))


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=2.4, color=EDGE))


for i in range(3):  # top row, left to right
    arrow(xs[i] + BW + 0.08, top + BH / 2, xs[i + 1] - 0.08, top + BH / 2)
arrow(xs[3] + BW / 2, top - 0.08, xs[3] + BW / 2, bot + BH + 0.08)  # down on the right
for i in (3, 2, 1):  # bottom row, right to left
    arrow(xs[i] - 0.08, bot + BH / 2, xs[i - 1] + BW + 0.08, bot + BH / 2)

for (x, col, lab) in ((0.4, BLUE, "as in the reference paper"), (6.0, ORANGE, "added / changed in this work")):
    ax.add_patch(FancyBboxPatch((x, 0.28), 0.6, 0.38, boxstyle="round,pad=0.01,rounding_size=0.05", fc=col, ec=EDGE, lw=1.5))
    ax.text(x + 0.8, 0.47, lab, va="center", fontsize=15)

fig.savefig(OUT, dpi=100)
print("wrote", OUT)
