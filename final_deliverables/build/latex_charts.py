"""Pre-render the three charts of the LaTeX presentation as PDF images (so Overleaf does not need pgfplots).
Values are the same verified numbers that were written into main.tex.

    python final_deliverables/build/latex_charts.py   -> final_deliverables/latex_presentation/figures/*.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "latex_presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, NAVY_L, RED, GREEN = "#3B3F8F", "#B9BCE6", "#B32424", "#2E7A2E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1) six segmentation rules vs paper (horizontal bars)
rules = ["A", "B", "C", "D", "E", "F"]
counts = [11908, 11597, 9756, 12240, 13364, 17510]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
y = range(len(rules))[::-1]
colors = [NAVY if r == "E" else NAVY_L for r in rules]
ax.barh(list(y), counts, color=colors, edgecolor=NAVY, height=0.6)
for yi, c in zip(y, counts):
    ax.text(c + 150, yi, f"{c:,}".replace(",", " "), va="center", fontsize=8)
ax.axvline(13386, color=RED, ls="--", lw=1.6, label="paper: 13 386")
ax.legend(fontsize=8, loc="upper right", frameon=False)
ax.set_yticks(list(y)); ax.set_yticklabels(rules)
ax.set_xlim(8000, 19500); ax.set_xlabel("number of segments")
ax.set_title("Six segmentation rules vs paper", fontsize=10)
save(fig, "segmentation_rules")

# 2) speaker EER "privacy ladder"
xs = ["Speech", "F1F2F3", "F1F2", "F1", "F3", "F2"]
paper = [1.29, 8.05, 12.42, 15.57, 24.76, 21.02]
ours = [2.72, 15.13, 19.57, 23.96, 25.65, 33.49]
tuned = [0.43, 7.65, 12.22, 17.39, 22.77, 31.19]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(xs, paper, "-o", color=NAVY, lw=2, label="Paper")
ax.plot(xs, ours, "-s", color=RED, lw=2, label="Ours")
ax.plot(xs, tuned, "-^", color=GREEN, lw=2, label="Ours (tuned + Harvest)")
ax.set_ylim(0, 40); ax.set_ylabel("speaker EER (%)"); ax.set_xlabel(r"less speaker information $\rightarrow$")
ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="upper left", frameon=False)
save(fig, "speaker_eer")

# 3) SSL lollipop
models = ["wav2vec2", "Whisper", "WavLM"]
uar = [0.485, 0.536, 0.543]
labels = ["0.49", "0.54", "0.54"]   # same rounding as on the slide (0.485 -> 0.49)
fig, ax = plt.subplots(figsize=(4.2, 2.4))
for i, (m, u, lab) in enumerate(zip(models, uar, labels)):
    ax.hlines(i, 0.45, u, color=NAVY, lw=3)
    ax.plot(u, i, "o", color=NAVY, ms=9)
    ax.text(u + 0.003, i, lab, va="center", fontsize=9)
ax.axvline(0.5, color=RED, ls="--", lw=1.6)
ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
ax.set_xlim(0.45, 0.57); ax.set_ylim(-0.6, len(models) - 0.4); ax.set_xlabel("test UAR")
ax.grid(axis="x", alpha=0.3)
save(fig, "ssl_uar")
print("charts written to", OUT)
