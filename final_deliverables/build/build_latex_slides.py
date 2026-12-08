"""Generate the LaTeX Beamer final presentation in the style of the sample deck (4:3, Madrid + section navigation bar,
little text, TikZ flowcharts, small tables, take-away blocks). Study A (Komal Singh) is filled in and the effort behind
the results is made explicit; Study B (Isha Singh) slides are marked placeholders.

All Study A numbers are read from the result files (read only); paper numbers are typed from Dumpala et al. (SMM 2021).

    python final_deliverables/build/build_latex_slides.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/latex_presentation/{main.tex, README.txt}  and  final_deliverables/BTP_Final_Presentation_LaTeX.zip
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
HERE = Path(__file__).resolve().parent
OUTD = HERE.parent / "latex_presentation"
J = lambda p: json.load(open(p))

# ------------------------------------------------------------------ data (from result files)
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
XL = {"speech": "Speech", "sine_F1": "F1", "sine_F2": "F2", "sine_F3": "F3", "sine_F1F2": "F1F2", "sine_F1F2F3": "F1F2F3"}
LADDER = ["speech", "sine_F1F2F3", "sine_F1F2", "sine_F1", "sine_F3", "sine_F2"]       # most -> least speaker information
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
K3 = J(R / "stage3_speaker_invariant/key_facts.json")["arms"]
S3 = {(r["rep"], r["model"], r["arm"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))
      if r["level"] == "segment"}
probe = lambda a: float(np.mean([float(S3[(r, m, a)]["dev_speaker_probe_acc_mean"]) for r in REPS for m in ("dnn", "cnn", "combined")]))
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]
ft = J(R / "ssl/finetune/wavlm_s0.json")
P1 = {"speech": 1.29, "sine_F1": 15.57, "sine_F2": 21.02, "sine_F3": 24.76, "sine_F1F2": 12.42, "sine_F1F2F3": 8.05}
P2F1 = {("speech", "dnn"): .32, ("speech", "cnn"): .41, ("speech", "combined"): .42,
        ("sine_F1F2F3", "dnn"): .26, ("sine_F1F2F3", "cnn"): .38, ("sine_F1F2F3", "combined"): .39}
P4 = {"speech": 20.87, "sine_F1": 99.06, "sine_F1F2": 98.44, "sine_F1F2F3": 97.66}


def stage(sub):
    F = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); F[(d["pipeline"], d["rep"], d["model"])] = d
    u = [np.mean([x["test"]["segment"]["UAR"] for x in d["runs"]]) for d in F.values()]
    runs = [J(R / sub / "runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
            for (p, r, m), d in F.items() for x in d["runs"]]
    return min(u), max(u), sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in runs), len(runs)


s2, s2b = stage("stage2_depression"), stage("stage2_uar_selection")
MODELS = [("wav2vec2", "wav2vec2"), ("hubert", "HuBERT"), ("wavlm", "WavLM"), ("xlsr", "XLS-R"), ("whisper", "Whisper"),
          ("parakeet", "Parakeet"), ("ge2e", "GE2E")]
ssl = {}
for k, n in MODELS:
    cl = J(R / f"ssl/metrics/clf_{k}_speech.json")["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"])
    ssl[n] = cl[b]["summary"]["test_segment"]["UAR"]["mean"]
SHOWN = ["wav2vec2", "WavLM", "Whisper"]                       # three representative models shown on the slide
order = sorted(SHOWN, key=lambda n: ssl[n])                     # lowest first -> plotted bottom to top
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
f2 = lambda x: f"{x:.2f}"
ms = lambda r, m, k: mp[r][m]["segment"][k]["mean"]

dep_rows = "\n".join(
    f"    {lab} & {XL[r]} & {P2F1[(r, m)]:.2f} & {ms(r, m, 'F1_D'):.2f} & \\textbf{{{ms(r, m, 'UAR'):.2f}}}\\\\"
    for r in ("speech", "sine_F1F2F3") for m, lab in (("dnn", "Spk-Emb DNN"), ("cnn", "FVTC CNN"), ("combined", "Combined")))
wer_rows = "\n".join(f"    {XL[r] if r == 'speech' else 'sine-' + XL[r]} & {P4[r]:.1f} & {wer['kaldi_aspire'][r]['WER']:.1f} & "
                     f"{wer['whisper_small'][r]['WER']:.1f}\\\\" for r in ("speech", "sine_F1", "sine_F1F2", "sine_F1F2F3"))
V = {
    "NSEG": f"{seg['n_segments']:,}".replace(",", "\\,"), "NSEG_RAW": str(seg["n_segments"]),
    "L_PAPER": " ".join(f"({XL[r]},{P1[r]:.2f})" for r in LADDER),
    "L_OURS": " ".join(f"({XL[r]},{t1[r]['m_lr']:.2f})" for r in LADDER),
    "L_TUNED": " ".join(f"({XL[r]},{float(S1[(r, 'matched', 'LR')]['ht']):.2f})" for r in LADDER),
    "LADDER_X": ",".join(XL[r] for r in LADDER),
    "UNM": f"{min(t1[r]['u_lr'] for r in REPS[1:]):.0f}--{max(t1[r]['u_dnn'] for r in REPS[1:]):.0f}",
    "TUNED_F1F2F3": f"{float(S1[('sine_F1F2F3', 'matched', 'LR')]['ht']):.2f}",
    "DEP_ROWS": dep_rows, "UAR_MIN": f2(min(segU)), "UAR_MAX": f2(max(segU)),
    "WER_ROWS": wer_rows,
    "SSL_COORDS": " ".join(f"({ssl[n]:.3f},{n}) [{ssl[n]:.2f}]" for n in order), "SSL_Y": ",".join(order),
    "GE2E_UAR": f"{ssl['GE2E']:.2f}",
    "SSL_LO": order[0], "SSL_HI": order[-1],
    "WAVLM_SEG": f"{w['test_segment']['UAR']['mean']:.2f}", "WAVLM_PART": f"{w['test_participant']['UAR']['mean']:.2f}",
    "FT_UAR": f2(ft["test"]["segment"]["UAR"]),
    "S2": f"{s2[0]:.2f}--{s2[1]:.2f}", "S2_ALLD": f"{s2[2]}/{s2[3]}", "S2B": f"{s2b[0]:.2f}--{s2b[1]:.2f}", "S2B_ALLD": f"{s2b[2]}",
    "S3_BASE": f2(K3["base"]["segment_UAR"]["mean"]), "S3_PSN": f2(K3["psn"]["segment_UAR"]["mean"]), "S3_ADV": f2(K3["adv"]["segment_UAR"]["mean"]),
    "PR_BASE": f2(probe("base")), "PR_PSN": f2(probe("psn")),
    "WHISPER_SINE": f"{wer['whisper_small']['sine_F1F2F3']['WER']:.0f}",
}

TEX = r"""% =====================================================================================
%  BTP Final Presentation -- LaTeX Beamer (pdfLaTeX, Overleaf).  Style follows the sample deck.
%  Study A (Komal Singh): filled in.   Study B (Isha Singh): slides marked "STUDY B -- TO BE FILLED".
%  Study A numbers were generated from the project's verified result files.
% =====================================================================================
\documentclass[10pt,xcolor=table]{beamer}
\usetheme{Madrid}
\useoutertheme{miniframes}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.16}
\usetikzlibrary{positioning,arrows.meta,shapes.geometric}
\setbeamertemplate{navigation symbols}{}

% ---------- flowchart styles (blue rounded boxes, as in the sample) ----------
\tikzset{
  box/.style   ={rectangle, rounded corners=3pt, draw=blue!55!black, fill=blue!8, text width=#1, align=center,
                 font=\scriptsize, inner sep=3pt, minimum height=0.55cm},
  box/.default=2.6cm,
  dbox/.style  ={box=#1, fill=blue!55!black, text=white, font=\scriptsize\bfseries},
  dbox/.default=2.6cm,
  rbox/.style  ={box=#1, fill=red!10, draw=red!60!black},
  rbox/.default=2.6cm,
  gbox/.style  ={box=#1, fill=green!12, draw=green!45!black},
  gbox/.default=2.6cm,
  arr/.style   ={-{Stealth[length=2mm]}, thick, blue!55!black},
}
\newcommand{\studyA}{\textcolor{blue!60!black}{\textbf{Study A}}}
\newcommand{\studyB}{\textcolor{red!70!black}{\textbf{Study B}}}
\newcommand{\placeholderB}[1]{%
  \begin{center}\fcolorbox{red!60!black}{white}{\begin{minipage}{0.85\textwidth}\centering\vspace{1em}
  {\large\textcolor{red!70!black}{\textbf{STUDY B -- TO BE FILLED (Isha Singh)}}}\\[0.6em]
  \small #1\vspace{1em}\end{minipage}}\end{center}}
\newcommand{\effort}[1]{\begin{alertblock}{Our effort}\small #1\end{alertblock}}

\title[Speech, Identity and Depression]{Speech, Identity, and Depression: Exploring the Overlap Through Acoustic Representations}
\author[Komal Singh \& Isha Singh]{Komal Singh (2023UMA0217) -- Study A\\ Isha Singh (2023UMA0214) -- Study B}
\institute[IIT Jammu]{Department of Mathematics, Indian Institute of Technology Jammu\\[0.3em]
  \textbf{Supervised by:} Dr.\ Mrinmoy Bhattacharjee}
\date[BTP Final]{November 2026}

\begin{document}

% ===================================================================== 1. Title
\begin{frame}
  \titlepage
\end{frame}

% =====================================================================
\section{Introduction}
% ===================================================================== 2. Introduction
\begin{frame}{Speech Carries More Than Words}
  \begin{columns}[c]
  \begin{column}{0.5\textwidth}
  \begin{itemize}
    \item Depression changes how people speak: slower, flatter, less energy.
    \item A recorded interview could help to \textbf{screen} for depression.
    \item But the same recording reveals \textbf{who} is speaking and \textbf{what} is said.
  \end{itemize}
  \end{column}
  \begin{column}{0.48\textwidth}
  \centering
  \begin{tikzpicture}[node distance=0.35cm]
    \node[dbox=2.6cm] (s) {Interview speech};
    \node[box=2.6cm, below=of s] (who) {\textbf{Who} -- speaker identity};
    \node[box=2.6cm, below=0.2cm of who] (what) {\textbf{What} -- the words};
    \node[gbox=2.6cm, below=0.2cm of what] (how) {\textbf{How} -- depression cues};
    \draw[arr] (s) -- (who);
    \node[rbox=2.6cm, below=0.45cm of how] (q) {Can we keep \emph{how}\\ and hide \emph{who}?};
    \draw[arr] (how) -- (q);
  \end{tikzpicture}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 3. Motivation
\begin{frame}{Motivation}
  \centering
  \begin{tikzpicture}[node distance=0.5cm and 0.45cm]
    \node[box=2.4cm] (a) {Depression is common and often undiagnosed};
    \node[box=2.4cm, right=of a] (b) {Speech is cheap and remote to record};
    \node[rbox=2.4cm, right=of b] (c) {Recordings are private: the voice identifies the person};
    \node[rbox=2.4cm, below=of c] (d) {Models may learn \emph{who} instead of \emph{depression}};
    \node[dbox=5.2cm, below=0.9cm of a.south east, anchor=north] (g) {Goal: depression detection that works on\\ new speakers and protects identity};
    \draw[arr] (a) -- (b); \draw[arr] (b) -- (c); \draw[arr] (c) -- (d); \draw[arr] (d) -- (g);
  \end{tikzpicture}
  \vspace{0.6em}
  \begin{block}{Two complementary studies}
    \studyA: \emph{suppress} speaker identity (sine-wave speech, DAIC-WOZ).\quad
    \studyB: \emph{use} speaker embeddings for depression (E-DAIC).
  \end{block}
\end{frame}

% =====================================================================
\section{Base Paper \& Data}
% ===================================================================== 4. Base paper -- Study A
\begin{frame}{Base Paper (\studyA): Sine-Wave Speech}
  {\small Dumpala et al., \emph{Sine-wave speech and privacy-preserving depression detection}, SMM 2021}\\[0.4em]
  \centering
  \begin{tikzpicture}[node distance=0.4cm and 0.35cm]
    \node[dbox=1.4cm] (in) {Speech segment (5 s)};
    \node[box=2.0cm, right=of in] (sw) {Sine-wave speech\\ 1--3 tones follow F1, F2, F3};
    \node[box=1.8cm, above right=0.15cm and 0.35cm of sw] (dv) {Speaker embedding (GE2E, 256)};
    \node[box=1.8cm, below right=0.15cm and 0.35cm of sw] (fv) {FVTC-Formants\\ (9 $\times$ 101)};
    \node[box=1.3cm, right=of dv] (dnn) {DNN};
    \node[box=1.3cm, right=of fv] (cnn) {Dilated CNN};
    \node[dbox=1.5cm, right=4.4cm of sw] (out) {Combined $\rightarrow$ depressed / not};
    \draw[arr] (in) -- (sw); \draw[arr] (sw) |- (dv); \draw[arr] (sw) |- (fv);
    \draw[arr] (dv) -- (dnn); \draw[arr] (fv) -- (cnn); \draw[arr] (dnn) -| (out); \draw[arr] (cnn) -| (out);
  \end{tikzpicture}
  \vspace{0.5em}
  \begin{columns}[T]
  \begin{column}{0.48\textwidth}
  \begin{block}{Privacy tests}\small Speaker identification (EER) and Kaldi speech recognition (WER).\end{block}
  \end{column}
  \begin{column}{0.48\textwidth}
  \begin{block}{Claim}\small Sine-F1F2F3 keeps depression cues (F1(D) 0.39 vs 0.42) while hiding speaker and words.\end{block}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 5. Base paper -- Study B
\begin{frame}{Base Paper (\studyB)}
  \placeholderB{Base paper of Study B: idea, pipeline flowchart (speaker embeddings + acoustic features + temporal model) and claims.}
\end{frame}

% ===================================================================== 6. Dataset -- Study A
\begin{frame}{Dataset (\studyA): DAIC-WOZ}
  \begin{columns}[c]
  \begin{column}{0.42\textwidth}
  \small
  \begin{tabular}{@{}ll@{}}
    \toprule
    Interviews & 189 (virtual interviewer)\\
    Label & PHQ-8 $\geq$ 10 = depressed\\
    Split & 107 / 35 / 47 speakers\\
    Unit & 5-s segments\\
    Inputs & speech + 5 sine-wave versions\\
    \bottomrule
  \end{tabular}\\[0.6em]
  \effort{The paper's segmentation rule is not described, so we \textbf{built and compared six rules}; rule E is closest.}
  \end{column}
  \begin{column}{0.56\textwidth}
  \centering
  \begin{tikzpicture}
  \begin{axis}[xbar, width=\textwidth, height=5.2cm, bar width=7pt, xmin=8000, xmax=19000,
      symbolic y coords={F,E,D,C,B,A}, ytick={A,B,C,D,E,F}, xlabel={\scriptsize number of segments},
      tick label style={font=\scriptsize}, title={\small Six segmentation rules vs paper},
      nodes near coords, nodes near coords style={font=\tiny}, enlarge y limits=0.12]
    \addplot[fill=blue!25, draw=blue!55!black, bar shift=0pt] coordinates {(11908,A) (11597,B) (9756,C) (12240,D) (17510,F)};
    \addplot[fill=blue!60!black, bar shift=0pt] coordinates {(<<NSEG_RAW>>,E)};
    \draw[red, dashed, thick] (axis cs:13386,{F}) -- (axis cs:13386,{A}) node[above, font=\tiny, red] {paper 13\,386};
  \end{axis}
  \end{tikzpicture}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 7. Dataset -- Study B
\begin{frame}{Dataset (\studyB): E-DAIC}
  \placeholderB{E-DAIC: participants, split, segmentation and feature files.}
\end{frame}

% =====================================================================
\section{Literature}
% ===================================================================== 8-10. Literature -- Study A
\begin{frame}{Literature (\studyA): How the Field Developed}
  \centering
  \resizebox{\textwidth}{!}{%
  \begin{tikzpicture}
    % time axis
    \draw[-{Stealth[length=3mm]}, very thick, blue!55!black] (-0.3,0) -- (11.2,0);
    % 1981 (above)
    \fill[blue!55!black] (0.6,0) circle (3pt); \node[font=\scriptsize\bfseries] at (0.6,-0.3) {1981};
    \node[box=2.1cm, anchor=south] (e1) at (0.6,0.45) {Sine-wave speech: whistles that still carry speech [9]};
    \draw[blue!55!black] (0.6,0) -- (e1.south);
    % 2013 (below)
    \fill[blue!55!black] (2.5,0) circle (3pt); \node[font=\scriptsize\bfseries] at (2.5,0.3) {2013};
    \node[box=2.1cm, anchor=north] (e2) at (2.5,-0.45) {Depression makes mouth movements less coordinated [6]};
    \draw[blue!55!black] (2.5,0) -- (e2.north);
    % 2016 (above)
    \fill[blue!55!black] (4.4,0) circle (3pt); \node[font=\scriptsize\bfseries] at (4.4,-0.3) {2016};
    \node[box=2.1cm, anchor=south] (e3) at (4.4,0.45) {Deep learning on DAIC-WOZ interviews [7]};
    \draw[blue!55!black] (4.4,0) -- (e3.south);
    % 2020 (below)
    \fill[blue!55!black] (6.3,0) circle (3pt); \node[font=\scriptsize\bfseries] at (6.3,0.3) {2020};
    \node[box=2.1cm, anchor=north] (e4) at (6.3,-0.45) {FVTC + dilated CNN for depression [2]};
    \draw[blue!55!black] (6.3,0) -- (e4.north);
    % 2021 (above, base paper highlighted)
    \fill[red!70!black] (8.2,0) circle (3.5pt); \node[font=\scriptsize\bfseries, red!70!black] at (8.2,-0.3) {2021};
    \node[dbox=2.1cm, anchor=south] (e5) at (8.2,0.45) {\textbf{Our base paper:} sine-wave speech for depression [1]};
    \draw[red!70!black, thick] (8.2,0) -- (e5.south);
    % 2022-23 (below)
    \fill[blue!55!black] (10.1,0) circle (3pt); \node[font=\scriptsize\bfseries] at (10.1,0.3) {2022--23};
    \node[gbox=2.1cm, anchor=north] (e6) at (10.1,-0.45) {Big pretrained speech models: WavLM, Whisper [12], [13]};
    \draw[blue!55!black] (10.1,0) -- (e6.north);
  \end{tikzpicture}}
  \vspace{0.5em}
  \begin{block}{Take-away}
    Researchers moved from hand-made speech measurements to deep learning and big pretrained models --
    and our base paper added \textbf{privacy} to the story.
  \end{block}
\end{frame}

\begin{frame}{Literature (\studyA): Three Ideas We Build On}
  \begin{columns}[T]
  \begin{column}{0.32\textwidth}
  \begin{block}{1. Depression leaves marks in speech}
    \small
    \begin{itemize}
      \item flatter, slower voice [5]
      \item less coordinated mouth movements [6]
      \item measured with FVTC + CNN [2]
    \end{itemize}
  \end{block}
  \end{column}
  \begin{column}{0.32\textwidth}
  \begin{alertblock}{2. Speech reveals identity}
    \small
    \begin{itemize}
      \item the voice tells \emph{who} you are
      \item hiding it must survive a smart attacker [8]
      \item sine-wave speech hides it -- partly [9], [1]
    \end{itemize}
  \end{alertblock}
  \end{column}
  \begin{column}{0.32\textwidth}
  \begin{exampleblock}{3. Big models give strong features}
    \small
    \begin{itemize}
      \item learn from huge unlabelled audio
      \item wav2vec 2.0, WavLM, Whisper [11]--[13]
      \item reusable for new tasks like depression
    \end{itemize}
  \end{exampleblock}
  \end{column}
  \end{columns}
  \vspace{1em}
  \centering
  \begin{tikzpicture}
    \node[dbox=8.5cm] {Our question: can we detect depression from speech \emph{without} relying on who is speaking?};
  \end{tikzpicture}
\end{frame}

\begin{frame}{Literature (\studyA): What Was Missing, and What We Did}
  \centering
  \begin{tikzpicture}[node distance=0.28cm and 1.0cm]
    \node[font=\small\bfseries, red!70!black] (hg) {Gap in the literature};
    \node[font=\small\bfseries, green!45!black, right=3.2cm of hg] (ha) {Our answer};
    \node[rbox=4cm, below=0.3cm of hg] (g1) {Base paper gives no training details};
    \node[gbox=4cm, right=of g1] (a1) {Full reimplementation, every choice documented};
    \node[rbox=4cm, below=of g1] (g2) {Results chosen on small test sets};
    \node[gbox=4cm, right=of g2] (a2) {New speakers in test, used only once};
    \node[rbox=4cm, below=of g2] (g3) {Never checked if models just learn the \emph{speaker}};
    \node[gbox=4cm, right=of g3] (a3) {Investigation: speaker memorisation tested};
    \node[rbox=4cm, below=of g3] (g4) {No modern pretrained models};
    \node[gbox=4cm, right=of g4] (a4) {wav2vec 2.0, WavLM, Whisper compared};
    \node[rbox=4cm, below=of g4] (g5) {Weak privacy test (normal-speech attacker)};
    \node[gbox=4cm, right=of g5] (a5) {Stronger attacker + modern speech recogniser};
    \foreach \i in {1,...,5} \draw[arr] (g\i) -- (a\i);
  \end{tikzpicture}
\end{frame}

% ===================================================================== 11-13. Literature -- Study B
\begin{frame}{Literature (\studyB) -- 1/3}
  \placeholderB{Speaker embeddings for paralinguistics (GE2E, x-vectors, ECAPA-TDNN).}
\end{frame}
\begin{frame}{Literature (\studyB) -- 2/3}
  \placeholderB{Acoustic descriptors (OpenSMILE, COVAREP) and temporal models.}
\end{frame}
\begin{frame}{Literature (\studyB) -- 3/3}
  \placeholderB{Related work on E-DAIC and Study B research gap.}
\end{frame}

% =====================================================================
\section{Results (A)}
% ===================================================================== 14. Our effort
\begin{frame}{Our Effort: How the Results Were Obtained (\studyA)}
  \centering
  \begin{tikzpicture}[node distance=0.22cm]
    \node[font=\small\bfseries, blue!55!black] (h1) at (0,0) {Rebuilding the paper};
    \node[box=4.1cm, below=of h1] (a1) {Read paper, list missing details};
    \node[box=4.1cm, below=of a1] (a2) {6 segmentation rules $\rightarrow$ rule E (<<NSEG>> segments)};
    \node[box=4.1cm, below=of a2] (a3) {Sine-wave synthesis with pYIN \textbf{and} Harvest};
    \node[box=4.1cm, below=of a3] (a4) {Speaker embeddings + FVTC features};
    \node[box=4.1cm, below=of a4] (a5) {DNN, dilated CNN, combined network};
    \foreach \x/\y in {a1/a2,a2/a3,a3/a4,a4/a5} \draw[arr] (\x) -- (\y);
    \node[font=\small\bfseries, blue!55!black] (h2) at (5.6,0) {Making results trustworthy};
    \node[box=4.1cm, below=of h2] (b1) {Speaker-independent split; test used once};
    \node[box=4.1cm, below=of b1] (b2) {5 seeds + full training logs};
    \node[box=4.1cm, below=of b2] (b3) {UAR added (chance = 0.50)};
    \node[box=4.1cm, below=of b3] (b4) {Bugs found and fixed (EER, 25 ms offset, FVTC)};
    \node[box=4.1cm, below=of b4] (b5) {$\approx$2\,000 runs re-checked by scripts};
    \foreach \x/\y in {b1/b2,b2/b3,b3/b4,b4/b5} \draw[arr] (\x) -- (\y);
    \node[dbox=9.4cm, below=0.45cm of a5.south east, anchor=north west, xshift=-4.1cm] (r)
      {Result: privacy results reproduced; depression results at chance -- and explained};
    \draw[arr] (a5) -- (a5 |- r.north); \draw[arr] (b5) -- (b5 |- r.north);
  \end{tikzpicture}
\end{frame}

% ===================================================================== 15. Results A-1 speaker
\begin{frame}{Results (\studyA): Sine-Wave Speech Hides the Speaker}
  \begin{columns}[c]
  \begin{column}{0.6\textwidth}
  \begin{tikzpicture}
  \begin{axis}[width=\textwidth, height=5.4cm, symbolic x coords={<<LADDER_X>>}, xtick=data, ymin=0, ymax=40,
      ylabel={\scriptsize speaker EER (\%)}, xlabel={\scriptsize less speaker information $\rightarrow$},
      tick label style={font=\scriptsize}, legend style={font=\tiny, at={(0.02,0.98)}, anchor=north west}, grid=major]
    \addplot[blue!55!black, thick, mark=*] coordinates {<<L_PAPER>>};
    \addplot[red!70!black, thick, mark=square*] coordinates {<<L_OURS>>};
    \addplot[green!45!black, thick, mark=triangle*] coordinates {<<L_TUNED>>};
    \legend{Paper, Ours, Ours (tuned + Harvest)}
  \end{axis}
  \end{tikzpicture}
  \end{column}
  \begin{column}{0.38\textwidth}
  \begin{block}{Reproduced}\small
    Fewer formants $\rightarrow$ harder to identify. Attacker trained on normal speech: EER <<UNM>>\,\% ($\approx$ chance).
  \end{block}
  \effort{Second pipeline with Harvest + tuned classifiers: sine-F1F2F3 <<TUNED_F1F2F3>>\,\% vs paper 8.05\,\%.}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 16. Results A-2 depression
\begin{frame}{Results (\studyA): Depression Detection}
  \begin{columns}[c]
  \begin{column}{0.58\textwidth}
  \small
  \begin{tabular}{@{}llccc@{}}
    \toprule
    Model & Input & \multicolumn{1}{c}{Paper} & \multicolumn{2}{c}{Ours}\\
    \cmidrule(lr){3-3}\cmidrule(lr){4-5}
     & & F1(D) & F1(D) & UAR\\
    \midrule
<<DEP_ROWS>>
    \bottomrule
  \end{tabular}\\[0.3em]
  {\scriptsize UAR = average recall of both classes; 0.50 = guessing.}
  \end{column}
  \begin{column}{0.4\textwidth}
  \begin{block}{Not reproduced}\small
    All 18 models: UAR <<UAR_MIN>>--<<UAR_MAX>> $\approx$ chance. Speech is even the worst input.
  \end{block}
  \effort{We added UAR because ``everyone depressed'' already gives F1(D) 0.41.}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 17. Results A-3 privacy / ASR
\begin{frame}{Results (\studyA): Speech Recognition and Stronger Attackers}
  \begin{columns}[c]
  \begin{column}{0.5\textwidth}
  \small
  \begin{tabular}{@{}lccc@{}}
    \toprule
    WER (\%) & Paper & Ours & Whisper\\
    & (Kaldi) & (Kaldi) & (new)\\
    \midrule
<<WER_ROWS>>
    \bottomrule
  \end{tabular}
  \end{column}
  \begin{column}{0.48\textwidth}
  \centering
  \begin{tikzpicture}[node distance=0.3cm]
    \node[box=3.6cm] (k) {Kaldi (old ASR): $\approx$100\,\% errors on sine-wave};
    \node[rbox=3.6cm, below=of k] (wh) {Whisper (new ASR): <<WHISPER_SINE>>\,\% -- some words recovered};
    \node[rbox=3.6cm, below=of wh] (at) {Attacker trained on sine-wave speech: EER mostly 4.5--11\,\%};
    \node[dbox=3.6cm, below=of at] (c) {Privacy only against attackers who do not adapt};
    \draw[arr] (k) -- (wh); \draw[arr] (wh) -- (at); \draw[arr] (at) -- (c);
  \end{tikzpicture}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 18. Results A-4 SSL
\begin{frame}{Results (\studyA): Three Self-Supervised Models}
  \begin{columns}[c]
  \begin{column}{0.55\textwidth}
  \begin{tikzpicture}
  \begin{axis}[width=\textwidth, height=4.6cm, xmin=0.45, xmax=0.57,
      symbolic y coords={<<SSL_Y>>}, ytick=data,
      xlabel={\scriptsize test UAR}, tick label style={font=\scriptsize}, xmajorgrids, enlarge y limits=0.3,
      nodes near coords, nodes near coords style={font=\scriptsize, anchor=west, xshift=2pt},
      point meta=explicit symbolic]
    \addplot+[xcomb, very thick, blue!55!black, mark=*, mark size=3pt, mark options={fill=blue!55!black}]
      coordinates {<<SSL_COORDS>>};
    \draw[red, dashed, thick] (axis cs:0.5,{<<SSL_LO>>}) -- (axis cs:0.5,{<<SSL_HI>>});
  \end{axis}
  \end{tikzpicture}\\
  {\scriptsize red line = chance (0.50)}
  \end{column}
  \begin{column}{0.43\textwidth}
  \centering
  \begin{tikzpicture}[node distance=0.25cm]
    \node[box=3.3cm] (a) {Frozen model, each 5-s segment};
    \node[box=3.3cm, below=of a] (b) {Best layer chosen on dev};
    \node[box=3.3cm, below=of b] (c) {LR / SVM / RF / MLP};
    \node[gbox=3.3cm, below=of c] (d) {\textbf{WavLM best:} UAR <<WAVLM_SEG>> (segment), <<WAVLM_PART>> (person)};
    \draw[arr] (a) -- (b); \draw[arr] (b) -- (c); \draw[arr] (c) -- (d);
  \end{tikzpicture}\\[0.3em]
  {\scriptsize Paper's GE2E input: <<GE2E_UAR>>. Fine-tuning: <<FT_UAR>>; on sine-wave speech all $\approx$0.50.}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 19. Investigation
\begin{frame}{Investigation (\studyA): Why Is Depression Detection at Chance?}
  \centering
  \begin{tikzpicture}[node distance=0.3cm and 0.32cm]
    \node[dbox=2.1cm] (q) {Question: why chance level?};
    \node[box=2.1cm, right=of q] (s1) {\textbf{Stage 1}\\ paper's pitch tool (Harvest)};
    \node[box=2.1cm, right=of s1] (s2) {\textbf{Stage 2 / 2b}\\ tune lr + class weights};
    \node[box=2.1cm, right=of s2] (s3) {\textbf{Stage 3}\\ remove speaker information};
    \node[rbox=2.1cm, below=of s1] (r1) {no change};
    \node[rbox=2.1cm, below=of s2] (r2) {UAR <<S2>> / <<S2B>>; <<S2_ALLD>> runs say ``everyone depressed''};
    \node[rbox=2.1cm, below=of s3] (r3) {UAR <<S3_BASE>> / <<S3_PSN>> / <<S3_ADV>>};
    \draw[arr] (q) -- (s1); \draw[arr] (s1) -- (s2); \draw[arr] (s2) -- (s3);
    \draw[arr] (s1) -- (r1); \draw[arr] (s2) -- (r2); \draw[arr] (s3) -- (r3);
  \end{tikzpicture}\\[0.8em]
  \begin{columns}[T]
  \begin{column}{0.48\textwidth}
  \begin{block}{Speaker memorisation}\small
    About 64 same-label segments per training speaker: models learn the 107 voices (train accuracy 100\,\%).
  \end{block}
  \end{column}
  \begin{column}{0.48\textwidth}
  \begin{block}{Take-away}\small
    Speaker probe <<PR_BASE>> $\rightarrow$ <<PR_PSN>> (identity removed), yet UAR stays $\approx$0.50: no hidden depression signal.
  \end{block}
  \end{column}
  \end{columns}
\end{frame}

% ===================================================================== 20. Differences and why
\begin{frame}{Differences from the Paper and Why (\studyA)}
  \small
  \begin{tabular}{@{}p{3.1cm}p{6.6cm}@{}}
    \toprule
    \textbf{Difference} & \textbf{Why}\\
    \midrule
    Speaker encoder & authors' GE2E model not public $\rightarrow$ used Resemblyzer\\
    Training settings & optimiser, lr, epochs, model choice not reported\\
    Segment count & rule not described: <<NSEG>> vs 13\,386\\
    Pitch tool & pYIN first; Harvest added later (no change)\\
    Depression results & models learn speakers, not depression\\
    F1(D) only in paper & can be high for a useless model $\rightarrow$ we added UAR\\
    Paper's Table 2 & F1(C) 0.82 with accuracy 0.58 does not add up\\
    \bottomrule
  \end{tabular}
\end{frame}

% =====================================================================
\section{Study B}
% ===================================================================== 21. Results -- Study B
\begin{frame}{Results (\studyB)}
  \placeholderB{Study B results (tables / charts), investigation and differences.}
\end{frame}

% =====================================================================
\section{References}
% ===================================================================== 22. References
\begin{frame}{References}
  \setbeamertemplate{bibliography item}{\insertbiblabel}
  \setbeamerfont{bibliography item}{size=\tiny}
  \setbeamerfont{bibliography entry author}{size=\tiny}
  \setbeamerfont{bibliography entry title}{size=\tiny}
  \setbeamerfont{bibliography entry location}{size=\tiny}
  \setbeamerfont{bibliography entry note}{size=\tiny}
  \setbeamercolor{bibliography entry author}{fg=black}
  \setbeamercolor{bibliography entry title}{fg=black}
  \setbeamercolor{bibliography entry location}{fg=black}
  \tiny
  \begin{thebibliography}{99}
    \setlength{\itemsep}{0.5pt}
    \bibitem{dumpala} S.\,H. Dumpala, R. Uher, S. Matwin, M. Kiefte, and S. Oore, ``Sine-wave speech and privacy-preserving depression detection,'' in \emph{Proc.\ Workshop on Speech, Music and Mind (SMM)}, 2021, pp.~11--15.
    \bibitem{huang} Z. Huang, J. Epps, and D. Joachim, ``Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments,'' in \emph{Proc.\ IEEE ICASSP}, 2020, pp.~6549--6553.
    \bibitem{gratch} J. Gratch \emph{et al.}, ``The distress analysis interview corpus of human and computer interviews,'' in \emph{Proc.\ LREC}, 2014, pp.~3123--3128.
    \bibitem{wan} L. Wan, Q. Wang, A. Papir, and I.\,L. Moreno, ``Generalized end-to-end loss for speaker verification,'' in \emph{Proc.\ IEEE ICASSP}, 2018, pp.~4879--4883.
    \bibitem{cummins} N. Cummins, S. Scherer, J. Krajewski, S. Schnieder, J. Epps, and T.\,F. Quatieri, ``A review of depression and suicide risk assessment using speech analysis,'' \emph{Speech Communication}, vol.~71, pp.~10--49, 2015.
    \bibitem{williamson} J.\,R. Williamson \emph{et al.}, ``Vocal biomarkers of depression based on motor incoordination,'' in \emph{Proc.\ 3rd ACM Int.\ Workshop on Audio/Visual Emotion Challenge (AVEC)}, 2013.
    \bibitem{ma} X. Ma, H. Yang, Q. Chen, D. Huang, and Y. Wang, ``DepAudioNet: An efficient deep model for audio based depression classification,'' in \emph{Proc.\ 6th Int.\ Workshop on Audio/Visual Emotion Challenge (AVEC)}, 2016.
    \bibitem{tomashenko} N. Tomashenko \emph{et al.}, ``Introducing the VoicePrivacy initiative,'' in \emph{Proc.\ Interspeech}, 2020.
    \bibitem{remez} R.\,E. Remez, P.\,E. Rubin, D.\,B. Pisoni, and T.\,D. Carrell, ``Speech perception without traditional speech cues,'' \emph{Science}, vol.~212, no.~4497, pp.~947--949, 1981.
    \bibitem{ravi} V. Ravi, J. Wang, J. Flint, and A. Alwan, ``A step towards preserving speakers' identity while detecting depression via speaker disentanglement,'' in \emph{Proc.\ Interspeech}, 2022.
    \bibitem{wav2vec} A. Baevski, H. Zhou, A. Mohamed, and M. Auli, ``wav2vec 2.0: A framework for self-supervised learning of speech representations,'' in \emph{Proc.\ NeurIPS}, 2020.
    \bibitem{wavlm} S. Chen \emph{et al.}, ``WavLM: Large-scale self-supervised pre-training for full stack speech processing,'' \emph{IEEE J.\ Sel.\ Topics Signal Process.}, vol.~16, no.~6, pp.~1505--1518, 2022.
    \bibitem{whisper} A. Radford, J.\,W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, ``Robust speech recognition via large-scale weak supervision,'' in \emph{Proc.\ ICML}, 2023.
  \end{thebibliography}
  \vspace{0.3em}
  \textcolor{red!70!black}{Study B references: to be added.}
\end{frame}

% =====================================================================
\section{Future work}
% ===================================================================== 23. Future work (last)
\begin{frame}{Future Work}
  \begin{columns}[T]
  \begin{column}{0.5\textwidth}
  \centering
  {\small\bfseries \studyA}\\[0.3em]
  \begin{tikzpicture}[node distance=0.22cm]
    \node[box=4cm] (f1) {One pooled sample per person (no speaker shortcut)};
    \node[box=4cm, below=of f1] (f2) {Cross-validation over all 189 speakers};
    \node[box=4cm, below=of f2] (f3) {Larger E-DAIC corpus (link to Study B)};
    \node[box=4cm, below=of f3] (f4) {Attackers trained on sine-wave speech};
    \draw[arr] (f1) -- (f2); \draw[arr] (f2) -- (f3); \draw[arr] (f3) -- (f4);
  \end{tikzpicture}
  \end{column}
  \begin{column}{0.47\textwidth}
  \centering
  {\small\bfseries \studyB}\\[0.3em]
  \fcolorbox{red!60!black}{white}{\begin{minipage}{0.9\textwidth}\centering\vspace{4em}
  \textcolor{red!70!black}{To be filled by Isha Singh}\vspace{4em}\end{minipage}}
  \end{column}
  \end{columns}
\end{frame}

\end{document}
"""

for k, v in V.items():
    TEX = TEX.replace(f"<<{k}>>", v)
assert "<<" not in TEX, [l for l in TEX.splitlines() if "<<" in l]
bad = sorted({ch for ch in TEX if ord(ch) >= 128})
assert not bad, bad

if OUTD.exists():
    shutil.rmtree(OUTD)
OUTD.mkdir(parents=True)
(OUTD / "main.tex").write_text(TEX)
shutil.copy(HERE / "latex_README.txt", OUTD / "README.txt")
zp = HERE.parent / "BTP_Final_Presentation_LaTeX.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUTD.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUTD))
print("wrote", OUTD / "main.tex", "and", zp, "| frames:", TEX.count("\\begin{frame}"))
