"""Architecture diagrams and flowcharts for the final deliverables (matplotlib; no result data involved).

    python final_deliverables/build/diagrams.py      -> final_deliverables/build/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, CORAL, AMBER, GREY = "#1E2761", "#028090", "#F96167", "#F2A600", "#5F6368"
LIGHT, ICE, MINT, ROSE, SAND, WHITE = "#F1F4FA", "#CADCFC", "#D5F0EE", "#FDE2E3", "#FCEFD0", "#FFFFFF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, txt, fc=LIGHT, ec=NAVY, tc=NAVY, fs=9.5, bold=False, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, color=GREY, lw=1.4, rad=0.0, label=None, fs=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.1, label, ha="center", va="bottom", fontsize=fs, color=color)


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
B = lambda b: (b[0] + b[2] / 2, b[1])


def title(ax, h, s):
    ax.text(0.2, h - 0.35, s, fontsize=12.5, fontweight="bold", color=NAVY)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overall():
    fig, ax = canvas(15, 8.4); title(ax, 8.4, "Proposed / implemented pipeline (per 5-s segment, except the whole-file FVTC-CNN study)")
    d = box(ax, 0.2, 5.6, 2.0, 1.5, "DAIC-WOZ\n189 interviews\nAVEC 2017 splits\n107 / 35 / 47", NAVY, NAVY, WHITE, 9.5, True)
    s = box(ax, 2.7, 5.6, 2.1, 1.5, "Segmentation\nrule E\n13 364 × 5.0 s\n(paper 13 386)")
    rep = box(ax, 5.3, 5.6, 2.3, 1.5, "6 representations\nspeech\nsine-F1, F2, F3\nsine-F1F2, F1F2F3", MINT, TEAL)
    arrow(ax, R(d), L(s)); arrow(ax, R(s), L(rep))
    f1 = box(ax, 8.2, 6.75, 2.6, 0.8, "GE2E d-vector (256)\nResemblyzer", ICE)
    f2 = box(ax, 8.2, 5.85, 2.6, 0.8, "FVTC-Formants\n9 × 101 (centred)", ICE)
    f3 = box(ax, 8.2, 4.95, 2.6, 0.8, "6 SSL / ASR models\nlayer-wise pooling", SAND, AMBER)
    for f in (f1, f2, f3):
        arrow(ax, R(rep), L(f))
    m1 = box(ax, 11.4, 6.75, 3.3, 0.8, "DNN 3×128 (Table 2)")
    m2 = box(ax, 11.4, 5.85, 3.3, 0.8, "Dilated CNN (Table 2)\nCombined net (Table 3)")
    m3 = box(ax, 11.4, 4.95, 3.3, 0.8, "LR · SVM · RF · MLP\nfusion · fine-tuning", SAND, AMBER)
    arrow(ax, R(f1), L(m1)); arrow(ax, R(f2), L(m2)); arrow(ax, R(f3), L(m3)); arrow(ax, R(f1), L(m2), rad=0.15)
    p1 = box(ax, 5.3, 3.3, 2.3, 1.1, "Speaker ID\nLR / DNN → EER\n(Table 1, Fig. 1)", ROSE, CORAL)
    p2 = box(ax, 8.2, 3.3, 2.6, 1.1, "ASR: Kaldi ASpIRE\n(Table 4) + Whisper\n→ WER", ROSE, CORAL)
    p3 = box(ax, 11.4, 3.3, 3.3, 1.1, "SSL speaker EER\nmatched / unmatched\n(new)", ROSE, CORAL)
    arrow(ax, B(rep), T(p1)); arrow(ax, (7.6, 5.9), T(p2), rad=0.1); arrow(ax, B(m3), T(p3))
    w1 = box(ax, 0.2, 3.3, 4.6, 1.1, "Huang FVTC-CNN validation: whole interview,\nFMT / SCF / MFCC / ΔMFCC, K²×(D+1), batch 107")
    arrow(ax, B(d), T(w1))
    box(ax, 0.2, 1.6, 14.5, 1.2,
        "Evaluation: train fits weights / scalers / PCA · dev (35 speakers) chooses epoch, lr, layer, classifier, fusion · "
        "test (47 speakers) once per final configuration\nMetrics: UAR (main), F1(D), F1(C), accuracy, AUC — segment and participant level; "
        "EER (speaker), WER (ASR)", NAVY, NAVY, WHITE, 9.5)
    box(ax, 0.2, 0.15, 14.5, 1.15,
        "Follow-up stages (new): Stage 1 Harvest voicing + tuned speaker ID · Stage 2 dev search lr × class weights (F1(D) selection) · "
        "Stage 2b re-selection by dev UAR\nStage 3 speaker-invariant training (per-speaker normalisation, adversarial speaker loss)",
        SAND, AMBER, NAVY, 9.5)
    save(fig, "pipeline_overall")


def sinewave():
    fig, ax = canvas(15, 4.7); title(ax, 4.7, "Sine-wave speech synthesis (Dumpala et al., Sec. 3) — as implemented (src/audio/)")
    x0 = box(ax, 0.2, 1.7, 1.7, 1.4, "Segment\n5.0 s, 16 kHz", NAVY, NAVY, WHITE, 10, True)
    st = box(ax, 2.4, 2.9, 2.3, 1.0, "STFT |X(t,f)|\n1024-pt, 50 / 12.5 ms")
    fo = box(ax, 2.4, 1.6, 2.3, 1.0, "Praat Burg LPC\nF1, F2, F3 per frame")
    vo = box(ax, 2.4, 0.3, 2.3, 1.0, "Voicing: pYIN (baseline)\nHarvest (Stage 1–2)", ROSE, CORAL)
    for b_ in (st, fo, vo):
        arrow(ax, R(x0), L(b_))
    am = box(ax, 5.3, 2.3, 2.3, 1.2, "Amplitude\nA_i(t) = |X(t, F_i(t))|", ICE)
    uv = box(ax, 5.3, 0.6, 2.3, 1.2, "Unvoiced frames:\nF_i(t) = 0", ICE)
    arrow(ax, R(st), L(am)); arrow(ax, R(fo), L(am)); arrow(ax, R(vo), L(uv)); arrow(ax, R(fo), L(uv))
    sy = box(ax, 8.2, 1.3, 2.7, 1.6, "Phase-continuous sinusoid\nper formant\ny_i[n] = A_i sin(φ_i + 2πF_i n / f_s)", MINT, TEAL, NAVY, 9)
    arrow(ax, R(am), L(sy)); arrow(ax, R(uv), L(sy))
    co = box(ax, 11.4, 1.3, 1.6, 1.6, "Sum\nF1 | F2 | F3\nF1F2 | F1F2F3", MINT, TEAL)
    lo = box(ax, 13.4, 1.3, 1.5, 1.6, "× loudness\ncontour\n(frame RMS\n→ [0, 1])", NAVY, NAVY, WHITE)
    arrow(ax, R(sy), L(co)); arrow(ax, R(co), L(lo))
    ax.text(8.2, 0.55, "Kept: timing, rhythm, loudness, formant movement.\nRemoved: F0 harmonics, voice quality, fine spectral detail.",
            fontsize=9, color=GREY)
    save(fig, "sinewave_synthesis")


def base_arch():
    fig, ax = canvas(14, 6.3); title(ax, 6.3, "Base paper (Dumpala et al. 2021): depression models on each 5-s segment")
    a = box(ax, 0.2, 3.5, 2.4, 1.1, "Segment (speech or\nsine-wave version)", NAVY, NAVY, WHITE, 10, True)
    ge = box(ax, 3.2, 4.3, 2.6, 1.0, "GE2E speaker encoder\n(frozen) → d-vector 256", ICE)
    fv = box(ax, 3.2, 2.7, 2.6, 1.0, "Praat F1–F3 → FVTC\n9 streams × 101 delays", ICE)
    arrow(ax, R(a), L(ge)); arrow(ax, R(a), L(fv))
    dn = box(ax, 6.4, 4.3, 2.9, 1.0, "DNN branch\n256 → 128 → 128 → 128 (ReLU)")
    cn = box(ax, 6.4, 2.7, 2.9, 1.0, "Dilated CNN branch (Huang)\n… → FC 32 → FC 32")
    arrow(ax, R(ge), L(dn)); arrow(ax, R(fv), L(cn))
    cc = box(ax, 9.9, 3.4, 1.7, 1.2, "Concatenate\n128 + 32 = 160", MINT, TEAL)
    sm = box(ax, 12.1, 3.4, 1.7, 1.2, "Softmax (2)\ndepressed /\ncontrol", NAVY, NAVY, WHITE, 9.5, True)
    arrow(ax, R(dn), L(cc)); arrow(ax, R(cn), L(cc)); arrow(ax, R(cc), L(sm))
    ax.text(6.4, 5.42, "Table 2 'Spk-Emb': DNN branch + softmax alone", fontsize=8.5, color=GREY)
    ax.text(6.4, 2.42, "Table 2 'FVTC-Formants': CNN branch + softmax alone", fontsize=8.5, color=GREY)
    ax.text(9.9, 3.12, "Table 3: combined network", fontsize=8.5, color=GREY)
    box(ax, 0.2, 0.3, 4.2, 1.5, "Privacy test 1 — speaker ID (Table 1)\nd-vector → LR / DNN 128-64-128\n25 train + 15 test segments per speaker → EER",
        ROSE, CORAL, NAVY, 9)
    box(ax, 4.8, 0.3, 4.2, 1.5, "Privacy test 2 — ASR (Table 4)\nKaldi ASpIRE chain model\n→ WER / Sub / Ins / Del", ROSE, CORAL, NAVY, 9)
    box(ax, 9.4, 0.3, 4.4, 1.5, "Claim: sine-F1F2F3 keeps most depression\ninformation (combined F1(D) 0.39 vs 0.42)\nwhile speaker EER ↑ and WER ≈ 98 %",
        SAND, AMBER, NAVY, 9)
    save(fig, "base_paper_architecture")


def fvtc_cnn():
    fig, ax = canvas(15, 5.5); title(ax, 5.5, "Supporting paper (Huang et al. 2020): FVTC matrix and dilated CNN")
    fx = box(ax, 0.2, 2.3, 2.0, 1.7, "K feature\ncontours\nx_1 … x_K\n(T frames)", NAVY, NAVY, WHITE, 9.5, True)
    eq = box(ax, 2.7, 2.3, 2.7, 1.7, "r^d_ij = Σ_t x_i[t] x_j[t+d]\n/ √(r^0_ii r^0_jj)\nd = 0 … D", ICE, NAVY, NAVY, 9.5)
    mx = box(ax, 5.9, 2.3, 1.7, 1.7, "FVTC\nK² × (D+1)\n(9 × 101 for\nformants)", MINT, TEAL)
    arrow(ax, R(fx), L(eq)); arrow(ax, R(eq), L(mx))
    br = []
    for dl, y in zip([1, 3, 7, 15], [4.0, 3.15, 2.3, 1.45]):
        b_ = box(ax, 8.1, y, 1.9, 0.7, f"Conv 15×1\ndilation {dl}, 32 f.", LIGHT, NAVY, NAVY, 8.5)
        arrow(ax, R(mx), L(b_)); br.append(b_)
    c1 = box(ax, 10.45, 2.3, 1.4, 1.7, "Concat 128\nBN\nLeakyReLU\nMaxPool 2", ICE, NAVY, NAVY, 8.5)
    for b_ in br:
        arrow(ax, R(b_), L(c1))
    c5 = box(ax, 12.2, 3.3, 1.3, 1.1, "Conv_5 3×1 s2\nBN · LReLU\nDropout", LIGHT, NAVY, NAVY, 8)
    c6 = box(ax, 12.2, 1.9, 1.3, 1.1, "Conv_6 3×1 s2\nvalid · BN\nLReLU", LIGHT, NAVY, NAVY, 8)
    fc = box(ax, 13.8, 2.3, 1.15, 1.7, "Flatten 384\nFC 32\nFC 32 (ℓ2)\nSoftmax 2", NAVY, NAVY, WHITE, 8.3, True)
    arrow(ax, R(c1), L(c5)); arrow(ax, B(c5), T(c6)); arrow(ax, R(c6), L(fc))
    ax.text(0.2, 0.45, "Four dilations = four VTC time scales (receptive fields 15 / 43 / 99 / 211 delays). DAIC-WOZ protocol in Huang: one matrix "
            "per interview, train → dev,\nAdam, batch 107, ≤ 200 epochs, early stopping on dev F1(D) (patience 50). The base paper applies the same CNN "
            "to one 9 × 101 matrix per 5-s segment.", fontsize=9, color=GREY)
    save(fig, "fvtc_cnn_architecture")


def ssl():
    fig, ax = canvas(15, 4.9); title(ax, 4.9, "Our extension: frozen self-supervised / ASR embeddings (implemented)")
    a = box(ax, 0.2, 1.9, 1.8, 1.3, "Segment\nspeech or\nsine-F1F2F3", NAVY, NAVY, WHITE, 9.5, True)
    m = box(ax, 2.5, 1.3, 2.7, 2.5, "Frozen model\nwav2vec 2.0 · HuBERT\nWavLM · XLS-R\nWhisper enc. · Parakeet enc.\n(+ GE2E reference)", SAND, AMBER)
    p = box(ax, 5.7, 1.9, 2.0, 1.3, "Every hidden layer\nmean (+ std) pool\nover time", ICE)
    lp = box(ax, 8.2, 1.9, 1.9, 1.3, "Layer probe\n(LR, dev UAR)\n→ 1 layer")
    cl = box(ax, 10.6, 2.6, 2.1, 1.1, "LR · SVM · RF · MLP\ngrids on dev")
    fu = box(ax, 10.6, 1.2, 2.1, 1.1, "Fusion\nfeature / decision")
    ev = box(ax, 13.2, 1.9, 1.7, 1.3, "Test once\nUAR, AUC\nseg. / part.", NAVY, NAVY, WHITE, 9.5)
    arrow(ax, R(a), L(m)); arrow(ax, R(m), L(p)); arrow(ax, R(p), L(lp)); arrow(ax, R(lp), L(cl)); arrow(ax, R(lp), L(fu))
    arrow(ax, R(cl), L(ev)); arrow(ax, R(fu), L(ev))
    ax.text(0.2, 0.5, "Side analyses: geometry (PCA / t-SNE / UMAP, cosine, CKA, silhouette), gender confound, WavLM end-to-end fine-tuning,\n"
            "speaker EER of every embedding on speech and sine-wave speech.", fontsize=9, color=GREY)
    save(fig, "ssl_pipeline")


def stage3():
    fig, ax = canvas(15, 5.9); title(ax, 5.9, "Stage 3 (implemented): speaker-invariant training — three arms on the same models")
    x = box(ax, 0.2, 2.5, 2.0, 1.3, "Inputs\nd-vector / FVTC\n(pYIN, rule E)", NAVY, NAVY, WHITE, 9.5, True)
    ps = box(ax, 2.7, 3.7, 2.7, 1.2, "psn arm: per-speaker\nz-score (each participant's\nown mean / std)", MINT, TEAL, NAVY, 9)
    bs = box(ax, 2.7, 1.5, 2.7, 1.0, "base / adv arms:\ninputs unchanged")
    arrow(ax, R(x), L(ps)); arrow(ax, R(x), L(bs))
    en = box(ax, 6.0, 2.4, 2.7, 1.5, "Encoder\nDNN (→128) · CNN (→32)\ncombined (→160)", ICE)
    arrow(ax, R(ps), L(en)); arrow(ax, R(bs), L(en))
    dh = box(ax, 9.3, 3.6, 2.3, 1.0, "Depression head\nsoftmax 2")
    gr = box(ax, 9.3, 1.4, 2.3, 1.1, "Gradient reversal\n× (−λ_t)  (adv arm)", ROSE, CORAL)
    sh = box(ax, 12.2, 1.4, 2.6, 1.1, "Speaker head\n128 → 106 speakers", ROSE, CORAL)
    arrow(ax, R(en), L(dh)); arrow(ax, R(en), L(gr)); arrow(ax, R(gr), L(sh))
    lo = box(ax, 12.2, 3.6, 2.6, 1.0, "L = CE_dep + CE_spk\nλ_t = λ · min(1, epoch/20)", SAND, AMBER, NAVY, 9)
    arrow(ax, R(dh), L(lo)); arrow(ax, T(sh), B(lo))
    ax.text(0.2, 0.4, "Protocol: class-weighted CE, Adam, lr {1e-4, 1e-5}, λ {0.3, 1.0}; checkpoint = best dev segment UAR at epoch ≥ 20; "
            "search seeds 42/43 (288 runs), seeds 42–46 of each selected config (270 final runs).\nDiagnostic: logistic-regression speaker probe on "
            "the frozen last hidden layer of every final model (35 dev speakers, chance 0.029).", fontsize=9, color=GREY)
    save(fig, "stage3_speaker_invariant")


def protocol():
    fig, ax = canvas(14, 4.3); title(ax, 4.3, "Leakage-free evaluation protocol (all studies)")
    tr = box(ax, 0.2, 1.6, 4.2, 1.9, "TRAIN — 107 speakers\n6845 segments\n\nfit weights, scalers, PCA,\nper-speaker statistics", MINT, TEAL)
    dv = box(ax, 4.9, 1.6, 4.2, 1.9, "DEV — 35 speakers (12 depressed)\n2780 segments\n\nchoose epoch, lr, layer, classifier,\nfusion weights, configuration", SAND, AMBER)
    te = box(ax, 9.6, 1.6, 4.2, 1.9, "TEST — 47 speakers (14 depressed)\n3739 segments\n\nevaluated once per final\nconfiguration; never for choices", ROSE, CORAL)
    arrow(ax, R(tr), L(dv), label="model"); arrow(ax, R(dv), L(te), label="frozen choice")
    ax.text(0.2, 0.55, "Speaker-disjoint official AVEC 2017 partitions · PHQ-8 ≥ 10 = depressed (test labels: full_test_split.csv) · chance UAR = 0.50 · "
            "all-control test accuracy 0.740 (segments) / 0.702 (participants)\nParticipant level = majority vote or mean probability over "
            "segments · 47 test speakers ⇒ about ±0.13 binomial uncertainty on participant accuracy", fontsize=8.8, color=GREY)
    save(fig, "evaluation_protocol")


def stages():
    fig, ax = canvas(15, 3.7); title(ax, 3.7, "Research workflow: from reproduction to diagnosis")
    items = [("Reproduce\nDumpala et al.", "Tables 1–4, Fig. 1", LIGHT, NAVY),
             ("Validate\nHuang et al.", "FVTC-CNN, whole files", LIGHT, NAVY),
             ("Extend:\nSSL + fusion", "6 models, 4 classifiers", SAND, AMBER),
             ("Privacy\nanalysis", "SSL EER, Whisper WER", ROSE, CORAL),
             ("Stages 1–2b\ncloser to paper", "Harvest, dev search", SAND, AMBER),
             ("Stage 3\nspeaker-invariant", "psn, adversarial", MINT, TEAL)]
    prev = None
    for i, (h, d, fc, ec) in enumerate(items):
        b_ = box(ax, 0.2 + i * 2.5, 1.0, 2.1, 1.8, f"{h}\n\n{d}", fc, ec, NAVY, 9)
        if prev:
            arrow(ax, R(prev), L(b_))
        prev = b_
    ax.text(0.2, 0.35, "Each stage was motivated by the failure analysis of the previous one; the test set was evaluated once per final "
            "configuration in every stage.", fontsize=9, color=GREY)
    save(fig, "research_workflow")


if __name__ == "__main__":
    for fn in (overall, sinewave, base_arch, fvtc_cnn, ssl, stage3, protocol, stages):
        fn()
    print("diagrams written to", OUT)
