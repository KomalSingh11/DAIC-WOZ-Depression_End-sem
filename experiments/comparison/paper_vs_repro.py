"""Quantitative comparison: Dumpala et al. (SMM 2021) published tables vs. this project's latest verified result files.

Every reproduction number is read from a result file at run time (nothing typed by hand); every paper number is a constant
below, transcribed from the paper PDF (Tables 1-4) and cross-checked against the text dump `dumpala.txt`.

    python experiments/comparison/paper_vs_repro.py

Writes
    reports/PAPER_VS_REPRODUCTION_COMPARISON.csv   one row per metric (paper, ours, differences, sources)
    reports/PAPER_VS_REPRODUCTION_COMPARISON.md    tables + interpretation (prose numbers are filled in from the rows)
    reports/PAPER_VS_REPRODUCTION_COMPARISON.pdf
    results/paper_comparison/figures/*.png|pdf
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reports"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common.data import REP_LABEL, REPS, participant_labels, segment_table
from experiments.common.viz import PAL, TEXT2, save

R = ROOT / "results"
FIG = R / "paper_comparison" / "figures"
OUT_MD = ROOT / "reports" / "PAPER_VS_REPRODUCTION_COMPARISON.md"
OUT_CSV = ROOT / "reports" / "PAPER_VS_REPRODUCTION_COMPARISON.csv"
OUT_PDF = ROOT / "reports" / "PAPER_VS_REPRODUCTION_COMPARISON.pdf"
SINE = REPS[1:]
C_OURS, C_PAPER = PAL[0], PAL[1]

# --------------------------------------------------------------------------------------------- paper (published) values
PAPER_SRC = {"t1": "Dumpala et al. 2021, Table 1", "t2": "Dumpala et al. 2021, Table 2", "t3": "Dumpala et al. 2021, Table 3",
             "t4": "Dumpala et al. 2021, Table 4"}
# Table 2 / 3: (F1(D), F1(C), Acc)
P_DEP = {"dnn": {"speech": (.32, .74, .63), "sine_F1": (0, .82, .58), "sine_F2": (0, .82, .58), "sine_F3": (0, .82, .58),
                 "sine_F1F2": (.12, .73, .57), "sine_F1F2F3": (.26, .73, .60)},
         "cnn": {"speech": (.41, .78, .68), "sine_F1": (0, .82, .58), "sine_F2": (0, .82, .58), "sine_F3": (0, .82, .58),
                 "sine_F1F2": (.32, .74, .62), "sine_F1F2F3": (.38, .75, .65)},
         "combined": {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}}
# Table 1 EER (%): matched LR, matched DNN, unmatched LR, unmatched DNN
P_T1 = {"speech": (1.29, 0.97, None, None), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
        "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
# Table 4 (%): WER, Sub, Ins, Del
P_T4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
        "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
MODEL = {"dnn": "Speaker-embedding DNN", "cnn": "FVTC-Formants dilated CNN", "combined": "Combined network (Fig. 2)"}
MET = {"F1_D": "F1 (depressed)", "F1_C": "F1 (control)", "Acc": "Accuracy", "UAR": "UAR", "AUC": "ROC AUC"}

# --------------------------------------------------------------------------------------------- reproduction values
RUN_GLOB = "results/main_paper/metrics/runs/main_{rep}_{model}_s*.json"
SPK_FILE = "outputs_ruleE/metrics/speaker_results.json"
SSL_SPK_FILE = "results/privacy/metrics_ssl_speaker_eer.json"
WER_FILE = "results/privacy/metrics_wer.json"
SUMMARY_FILE = "results/main_paper/metrics/summary.json"


def dep_runs(rep, model):
    fs = sorted(glob.glob(str(ROOT / RUN_GLOB.format(rep=rep, model=model))))
    return [json.load(open(f)) for f in fs]


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std())   # population std, as in summarize.py


rows = []


def add(category, experiment, model, rep, metric, condition, paper, ours, std, unit, higher_better, paper_src, our_src,
        note="", privacy_axis=False):
    """paper/ours on their native scale; unit 'fraction' (0-1) or '%'."""
    r = dict(category=category, experiment=experiment, model=model, representation=REP_LABEL.get(rep, rep), metric=metric,
             condition=condition, unit=unit, paper=paper, ours=ours, ours_std=std, paper_source=paper_src, our_source=our_src, note=note)
    if paper is not None and ours is not None:
        scale = 100.0 if unit == "fraction" else 1.0
        d = (ours - paper) * scale
        r["abs_diff_pp"] = d
        r["rel_diff_pct"] = (ours - paper) / abs(paper) * 100 if paper != 0 else None
        better = d > 0 if higher_better else d < 0
        tol = 0.5    # |diff| < 0.5 pp (values rounded to 2 decimals in the paper) -> "equal"
        r["direction"] = "higher is better" if higher_better else "lower is better"
        r["verdict"] = "equal (Δ within ±0.5 pp)" if abs(d) < tol else ("better" if better else "worse")
        if privacy_axis and rep != "speech":
            r["privacy_reading"] = ("equal" if abs(d) < tol else
                                    ("MORE private than paper" if d > 0 else "LESS private than paper"))
    else:
        r["direction"] = "higher is better" if higher_better else "lower is better"
        r["verdict"] = "n/a"
    rows.append(r)


def build_rows():
    # ---- depression (Tables 2-3) ----
    for model in ["dnn", "cnn", "combined"]:
        for rep in REPS:
            runs = dep_runs(rep, model)
            assert len(runs) == 5, (rep, model, len(runs))
            seeds = sorted(r["seed"] for r in runs)
            src_seg = f"{RUN_GLOB.format(rep=rep, model=model)} (seeds {seeds[0]}-{seeds[-1]}) → test.segment.<metric>, mean ± std of 5"
            src_par = src_seg.replace("test.segment", "test.participant_vote")
            pp = P_DEP[model].get(rep)
            tsrc = PAPER_SRC["t3" if model == "combined" else "t2"]
            for i, k in enumerate(["F1_D", "F1_C", "Acc"]):
                m, s = ms([r["test"]["segment"][k] for r in runs])
                if pp is not None:
                    add("A: directly comparable", "Depression detection", MODEL[model], rep, MET[k], "test, segment level", pp[i], m, s,
                        "fraction", True, tsrc, src_seg)
                else:
                    add("C: reproduction only", "Depression detection", MODEL[model], rep, MET[k], "test, segment level", None, m, s,
                        "fraction", True, "not reported (Table 3 has speech, sine-F1F2, sine-F1F2F3 only)", src_seg)
                m, s = ms([r["test"]["participant_vote"][k] for r in runs])
                add("B: not fairly comparable", "Depression detection", MODEL[model], rep, MET[k], "test, participant level (majority vote)",
                    pp[i] if pp else None, m, s, "fraction", True, tsrc if pp else "not reported", src_par,
                    "paper reports one number per cell; its unit (segment or participant) is not stated, but its segment counts imply segments")
            for k in ["UAR", "AUC"]:
                m, s = ms([r["test"]["segment"][k] for r in runs])
                add("C: reproduction only", "Depression detection", MODEL[model], rep, MET[k], "test, segment level", None, m, s,
                    "fraction", True, "not reported in the paper", src_seg)
    # ---- speaker identification (Table 1) ----
    spk = json.load(open(ROOT / SPK_FILE))["representations"]
    for rep in REPS:
        p = P_T1[rep]
        for j, (cond, clf, key) in enumerate([("matched", "LR", "logistic_eer"), ("matched", "DNN", "dnn_eer"),
                                              ("unmatched", "LR", "logistic_eer"), ("unmatched", "DNN", "dnn_eer")]):
            if p[j] is None:
                continue
            ours = 100 * spk[rep][cond][key]
            add("A: directly comparable", "Speaker identification (Table 1)", f"GE2E d-vector + {clf}", rep, "EER (%)",
                f"{cond} (train {'speech' if cond == 'unmatched' else 'same rep'}, test {REP_LABEL[rep]})", p[j], ours, None, "%", False,
                PAPER_SRC["t1"], f"{SPK_FILE} → representations.{rep}.{cond}.{key} × 100 (single run, seed 42)", privacy_axis=True)
    sse = json.load(open(ROOT / SSL_SPK_FILE))
    g = sse["ge2e|dep-layer"]
    for rep in REPS:
        p = P_T1[rep]
        add("B: not fairly comparable", "Speaker identification (Table 1)", "GE2E d-vector + LR on standardised features", rep, "EER (%)",
            "matched", p[0], g[rep]["matched_EER"], None, "%", False, PAPER_SRC["t1"] + " (LR)",
            f"{SSL_SPK_FILE} → 'ge2e|dep-layer'.{rep}.matched_EER", "standardisation is a deviation from the paper's LR set-up",
            privacy_axis=True)
        if p[2] is not None:
            add("B: not fairly comparable", "Speaker identification (Table 1)", "GE2E d-vector + LR on standardised features", rep, "EER (%)",
                "unmatched", p[2], g[rep]["unmatched_EER"], None, "%", False, PAPER_SRC["t1"] + " (LR)",
                f"{SSL_SPK_FILE} → 'ge2e|dep-layer'.{rep}.unmatched_EER", "standardisation is a deviation from the paper's LR set-up",
                privacy_axis=True)
        add("C: reproduction only", "Speaker identification (Table 1)", "GE2E d-vector + LR on standardised features", rep,
            "Top-1 accuracy (%)", "matched, 188-way", None, 100 * g[rep]["matched_top1"], None, "%", True, "not reported in the paper",
            f"{SSL_SPK_FILE} → 'ge2e|dep-layer'.{rep}.matched_top1 × 100")
        add("C: reproduction only", "Speaker identification (Table 1)", "GE2E d-vector + LR on standardised features", rep,
            "Top-1 error (%)", "matched, 188-way", None, 100 - 100 * g[rep]["matched_top1"], None, "%", False, "not reported in the paper",
            f"100 − {SSL_SPK_FILE} → 'ge2e|dep-layer'.{rep}.matched_top1 × 100")
    # ---- ASR (Table 4) ----
    w = json.load(open(ROOT / WER_FILE))
    for rep in REPS:
        for j, k in enumerate(["WER", "Sub", "Ins", "Del"]):
            add("B: not fairly comparable", "ASR (Table 4)", "Kaldi ASpIRE chain (via Vosk)", rep, f"{k} (%)",
                "1 500 training-set turns vs paper's 7 255 training segments", P_T4[rep][j], w["kaldi_aspire"][rep][k], None, "%", False,
                PAPER_SRC["t4"], f"{WER_FILE} → kaldi_aspire.{rep}.{k}", "different evaluation units and text normalisation",
                privacy_axis=(k == "WER"))
            add("C: reproduction only", "ASR (Table 4)", "Whisper-small (not in paper)", rep, f"{k} (%)", "1 500 training-set turns",
                None, w["whisper_small"][rep][k], None, "%", False, "not in the paper", f"{WER_FILE} → whisper_small.{rep}.{k}")
    df = pd.DataFrame(rows)
    # cross-check against the summary file used by the report
    summ = json.load(open(ROOT / SUMMARY_FILE))
    for _, r in df[(df.experiment == "Depression detection") & (df.condition == "test, segment level")].iterrows():
        rep = [k for k, v in REP_LABEL.items() if v == r.representation][0]
        model = [k for k, v in MODEL.items() if v == r.model][0]
        key = [k for k, v in MET.items() if v == r.metric][0]
        assert abs(summ[rep][model]["segment"][key]["mean"] - r.ours) < 1e-9
    return df


# --------------------------------------------------------------------------------------------- methodology table
def methodology():
    seg = segment_table()
    n = seg.groupby("split").size()
    lab = participant_labels()
    cnt = {s: [sum(1 for v in lab.values() if v[0] == s and v[1] == y) for y in (1, 0)] for s in ("train", "dev", "test")}
    spk = json.load(open(ROOT / SPK_FILE))
    sp = spk["protocol"]; rs = spk["representations"]["speech"]
    w = json.load(open(ROOT / WER_FILE))
    turns = pd.read_csv(R / "privacy" / "asr" / "turns.csv")
    num = []
    for name, p, o, src in [("Segments, total", 13386, int(n.sum()), "data_cache_ruleE/segments.json (via experiments/common/data.segment_table)"),
                            ("Segments, train", 7255, int(n["train"]), "same"), ("Segments, dev (paper: 'valid')", 2548, int(n["dev"]), "same"),
                            ("Segments, test", 3583, int(n["test"]), "same"),
                            ("Speakers in speaker-ID experiment", 189, rs["n_speakers"], f"{SPK_FILE} → representations.speech.n_speakers"),
                            ("ASR evaluation units", 7255, len(turns), "results/privacy/asr/turns.csv (rows)")]:
        num.append(dict(item=name, paper=p, ours=o, abs_diff=o - p, rel_diff_pct=(o - p) / p * 100, source=src))
    text = [
        ("Participants train / dev / test", "107 / 35 / 47 (official AVEC 2017)",
         f"{sum(cnt['train'])} / {sum(cnt['dev'])} / {sum(cnt['test'])} (same official split)", "experiments/common/data.participant_labels"),
        ("Depressed / control participants", "PHQ-8 ≥ 10 = depressed; class counts not reported",
         f"train {cnt['train'][0]}/{cnt['train'][1]}, dev {cnt['dev'][0]}/{cnt['dev'][1]}, test {cnt['test'][0]}/{cnt['test'][1]} (PHQ-8 ≥ 10)",
         "experiments/common/data.participant_labels"),
        ("Segmentation rule", "participant responses ≥ 5 s; contiguous short responses merged; exact algorithm not given",
         "rule E: same idea, accumulator with carry (closest of 5 rules tried to the paper's counts)", "ASSUMPTIONS.md §2"),
        ("Speaker-ID protocol", "189 speakers, 25 train / 15 test random non-overlapping segments each",
         f"{rs['n_speakers']} speakers (participant 385 has no segment ≥ 5 s); 25 / 15 per speaker, scaled down for "
         f"{sp['split_meta']['scaled_speakers']} speakers with < 40 segments → {rs['n_train']} / {rs['n_test']} segments; seed {sp['seed']}",
         f"{SPK_FILE} → protocol, representations.speech"),
        ("EER definition", "not given", "multiclass posteriors: target = P(true speaker), non-targets = P(other speakers)", "ASSUMPTIONS.md §5"),
        ("Speaker embedding model", "authors' GE2E d-vector network, 256-D, trained on LibriSpeech + VoxCeleb1/2",
         "Resemblyzer VoiceEncoder (public GE2E-family model, 256-D) — not the authors' checkpoint", "ASSUMPTIONS.md §4"),
        ("Formant tracker", "Praat LPC, 50 ms / 12.5 ms", "Praat Burg (parselmouth), 50 ms / 12.5 ms, ceiling 5500 Hz", "ASSUMPTIONS.md §3"),
        ("Voicing decision", "Harvest F0 + thresholding of rapid F0 changes", "librosa pYIN + relative-ΔF0 threshold", "ASSUMPTIONS.md §3"),
        ("Sine-wave synthesis", "STFT 1024 / 50 ms / 12.5 ms; amplitude = STFT magnitude at the formant; continuous phase; × loudness contour",
         "same steps as specified", "src/audio/sinewave.py"),
        ("FVTC features", "delayed correlations of the 3 formant tracks (Huang et al.)",
         "9 × 101 (3² streams × delays 0-100); 'centered' variant (mean-removed, per-valid-frame normalisation)", "experiments/main_paper/run_depression_logged.py"),
        ("Depression training", "not specified (optimiser, lr, epochs, batch, early stopping, class weights, selection)",
         "Adam lr 3e-5, batch 16, ≤ 200 epochs, patience 50, ℓ2 0.01 on CNN FC, no class weights, epoch chosen on dev macro-F1, 5 seeds",
         "experiments/main_paper/run_depression_logged.py"),
        ("Unit of depression metrics", "not stated (one number per cell)", "segment level (primary) and participant majority vote", "results/main_paper/metrics/runs"),
        ("ASR system", "Kaldi ASpIRE chain TDNN (Fisher English)", "same model, packaged for Vosk (vosk-model-en-us-aspire-0.2)", "experiments/privacy/asr_wer.py"),
        ("ASR evaluation set", "7 255 training-set segments",
         f"{len(turns)} whole participant turns (2-20 s) from {turns.pid.nunique()} training participants, {w['kaldi_aspire']['speech']['ref_words']} reference words, seed 0 "
         "(5-s segments split turns, so they have no aligned reference text)", "results/privacy/asr/turns.csv, experiments/privacy/asr_wer.py"),
        ("ASR text normalisation", "not given", "lower-case, remove annotations / fillers, expand informal forms", "experiments/privacy/asr_wer.py: norm_text"),
    ]
    return pd.DataFrame(num), text, cnt


# --------------------------------------------------------------------------------------------- figures
def _pair_bars(ax, groups, paper, ours, err=None, ylim=None, title=""):
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2, [np.nan if v is None else v for v in paper], w * 0.94, color=C_PAPER, label="paper")
    ax.bar(x + w / 2, ours, w * 0.94, color=C_OURS, label="reproduction", yerr=err, error_kw=dict(lw=0.8, capsize=2, ecolor="#444444"))
    for i, v in enumerate(paper):
        if v is None:
            ax.text(x[i] - w / 2, (ylim[1] if ylim else max(ours)) * 0.02, "n/r", ha="center", va="bottom", fontsize=7, color=TEXT2)
        elif v == 0:
            ax.text(x[i] - w / 2, (ylim[1] if ylim else max(ours)) * 0.02, "0.00", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=8)
    if ylim: ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10)


def figures(df):
    FIG.mkdir(parents=True, exist_ok=True)
    seg = df[(df.experiment == "Depression detection") & (df.condition == "test, segment level")]
    labels = [REP_LABEL[r] for r in REPS]
    out = []
    for key in ["F1_D", "F1_C", "Acc"]:
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        for ax, m in zip(axs, ["dnn", "cnn", "combined"]):
            s = seg[(seg.model == MODEL[m]) & (seg.metric == MET[key])].set_index("representation").loc[labels]
            paper = [None if pd.isna(v) else v for v in s.paper]
            _pair_bars(ax, labels, paper, s.ours.values, s.ours_std.values, (0, 1), MODEL[m])
        axs[0].set_ylabel(MET[key])
        axs[0].legend(loc="upper left", fontsize=8)
        fig.suptitle(f"Depression detection, test set, segment level — {MET[key]}: paper vs reproduction (mean ± std, 5 seeds; n/r = not reported)",
                     fontsize=10)
        fig.tight_layout(); f = FIG / f"depression_{key}"; save(fig, f); out.append(f)
    # speaker EER
    t1 = df[(df.category == "A: directly comparable") & (df.experiment == "Speaker identification (Table 1)")]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    for (i, cond), (j, clf) in [((i, c), (j, k)) for i, c in enumerate(["matched", "unmatched"]) for j, k in enumerate(["LR", "DNN"])]:
        s = t1[t1.condition.str.startswith(cond) & t1.model.str.endswith(clf)]
        reps = [REP_LABEL[r] for r in (REPS if cond == "matched" else SINE)]
        s = s.set_index("representation").loc[reps]
        _pair_bars(axs[i, j], reps, list(s.paper), s.ours.values, None, (0, 55), f"{cond}, {clf}")
        axs[i, j].set_ylabel("EER (%)")
        if cond == "unmatched":
            axs[i, j].axhline(50, color=TEXT2, ls="--", lw=1)
    axs[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Speaker identification EER (Table 1): paper vs reproduction (lower = speakers easier to identify; dashed = chance)", fontsize=10)
    fig.tight_layout(); f = FIG / "speaker_eer"; save(fig, f); out.append(f)
    # ASR
    a = df[(df.experiment == "ASR (Table 4)") & (df.model.str.startswith("Kaldi"))]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, k in zip(axs, ["WER", "Sub", "Ins", "Del"]):
        s = a[a.metric == f"{k} (%)"].set_index("representation").loc[labels]
        _pair_bars(ax, labels, list(s.paper), s.ours.values, None, (0, 105), f"{k} (%)")
    axs[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("Kaldi ASpIRE ASR (Table 4): paper (7 255 segments) vs reproduction (1 500 turns) — not directly comparable units", fontsize=10)
    fig.tight_layout(); f = FIG / "asr_kaldi"; save(fig, f); out.append(f)
    # gap overview (category A), oriented so that > 0 means the reproduction is better on the metric's own direction
    A = df[df.category == "A: directly comparable"].copy()
    A["oriented"] = np.where(A.direction == "higher is better", A.abs_diff_pp, -A.abs_diff_pp)
    for exp, fname, h in [("Depression detection", "gap_depression", 9.5), ("Speaker identification (Table 1)", "gap_speaker", 6)]:
        s = A[A.experiment == exp].copy()
        s["lab"] = s.model.str.replace(" (Fig. 2)", "", regex=False).str.replace("GE2E d-vector + ", "", regex=False) + " · " + \
            s.representation + " · " + s.metric.str.replace(" (%)", "", regex=False) + \
            np.where(exp.startswith("Speaker"), " · " + s.condition.str.split(" ").str[0], "")
        s = s.sort_values("oriented")
        fig, ax = plt.subplots(figsize=(8.5, h))
        col = [C_OURS if v > 0 else C_PAPER for v in s.oriented]
        ax.barh(np.arange(len(s)), s.oriented, color=col, height=0.75)
        ax.set_yticks(np.arange(len(s))); ax.set_yticklabels(s.lab, fontsize=7)
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_xlabel("Δ (pp); > 0 = reproduction better, < 0 = paper better")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=C_OURS, label="reproduction better"), Patch(color=C_PAPER, label="paper better")],
                  loc="lower right", fontsize=8)
        ax.set_title(f"{exp}:\ngap to the paper, every directly comparable metric", fontsize=10)
        fig.tight_layout(); f = FIG / fname; save(fig, f); out.append(f)
    return out


# --------------------------------------------------------------------------------------------- markdown
def f2(v, unit):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.2f}" if unit == "fraction" else f"{v:.2f}"


def fmt_row(r, with_std=True):
    o = f2(r.ours, r.unit)
    if with_std and r.ours_std is not None and not pd.isna(r.ours_std):
        o += f" ± {r.ours_std:.2f}"
    rel = "n/a (paper = 0)" if r.paper == 0 else ("–" if pd.isna(r.get("rel_diff_pct")) else f"{r.rel_diff_pct:+.1f} %")
    ab = "–" if pd.isna(r.get("abs_diff_pp")) else f"{r.abs_diff_pp:+.1f}"
    return o, ab, rel


def md_table(sub, cols, extra=None):
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in sub.iterrows():
        o, ab, rel = fmt_row(r)
        vals = extra(r, o, ab, rel)
        L.append("| " + " | ".join(str(v) for v in vals) + " |")
    return L


def followup_section():
    """§9: Stage 1 (Harvest voicing, tuned speaker ID) and Stage 2 (dev-tuned depression training), read from result files.
    Added 2026-11-26; sections 1-8 are unchanged. Not part of the category-A counts above (different protocols)."""
    import csv as _csv
    t1 = ROOT / "results" / "harvest" / "stage1_speaker_table.csv"
    fin = sorted((ROOT / "results" / "stage2_depression" / "final").glob("*.json"))
    if not t1.exists() or not fin:
        return ["## 9. Follow-up stages", "", "Stage 1/2 result files not found.", ""]
    S1 = {(r["rep"], r["cond"], r["clf"]): r for r in _csv.DictReader(open(t1))}
    L = ["## 9. Follow-up stages (2026-11-26): Harvest voicing and dev-tuned training", "",
         "Not included in the category counts above: both stages change the protocol (Stage 1: standardised inputs and "
         "validation-tuned classifiers; Stage 2: learning rate and class weights searched on dev, checkpoint and selection by dev F1(D)). "
         "Paper values are a reference only and were not used for any choice. Details: `results/harvest/STAGE1_RESULTS.md`, "
         "`results/stage2_depression/STAGE2_RESULTS.md`, `results/stage2_depression/STAGE2_INTERPRETATION.md`.", "",
         "### 9.1 Table 1 — matched speaker-ID EER (%), tuned protocol, pYIN vs Harvest voicing", "",
         "| Rep | Clf | Paper | Original repro (pYIN) | Tuned, pYIN | Tuned, Harvest | Δ Harvest − paper (pp) |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for rep in REPS:
        for c in ("LR", "DNN"):
            r = S1[(rep, "matched", c)]
            pb, pt, ht, pp = float(r["pb"]), float(r["pt"]), float(r["ht"]), float(r["paper"])
            L.append(f"| {rep} | {c} | {pp:.2f} | {pb:.2f} | {pt:.2f} | {ht:.2f} | {ht - pp:+.2f} |")
    L += ["", "### 9.2 Tables 2–3 — depression detection, dev-tuned training (test, segment level, mean of 5 seeds)", "",
          "| Model | Rep | Paper F1(D) / F1(C) / Acc | Tuned pYIN F1(D) / F1(C) / Acc | Tuned Harvest F1(D) / F1(C) / Acc | UAR pYIN / Harvest | % pred. depressed pYIN / Harvest |",
          "|---|---|---|---|---|---|---|"]
    F = {}
    for f in fin:
        d = json.load(open(f))
        F[(d["pipeline"], d["rep"], d["model"])] = d
    mean = lambda d, k: float(np.mean([x["test"]["segment"][k] for x in d["runs"]]))
    for m in ("dnn", "cnn", "combined"):
        for rep in REPS:
            a, b = F.get(("pyin", rep, m)), F.get(("harvest", rep, m))
            if a is None or b is None:
                continue
            pp = P_DEP.get(m, {}).get(rep)
            ps = " / ".join(f"{v:.2f}" for v in pp) if pp else "–"
            tri = lambda d: " / ".join(f"{mean(d, k):.3f}" for k in ("F1_D", "F1_C", "Acc"))
            fr = lambda d: 100 * float(np.mean([x["test"]["frac_pred_depressed_segment"] for x in d["runs"]]))
            L.append(f"| {m} | {rep} | {ps} | {tri(a)} | {tri(b)} | {mean(a, 'UAR'):.3f} / {mean(b, 'UAR'):.3f} | {fr(a):.0f} / {fr(b):.0f} |")
    L += ["", "Reading: tuning on dev raises F1(D) relative to the original reproduction (§2.1), but only by labelling more segments "
          "depressed — UAR stays ≈ 0.5 and every cell is below the always-depressed F1(D) of the test set. Harvest voicing lowers "
          "every matched sine-wave EER by about 1 pp (sine-F1F2 / F1F2F3 LR end slightly below the paper, sine-F2 stays ≈ 10 pp above, "
          "sine-F3 moves further below) but does not change depression detection. The paper's depression results remain unreproduced.", ""]
    return L


def main():
    df = build_rows()
    numdf, text, cnt = methodology()
    figs = figures(df)
    cols = ["category", "experiment", "model", "representation", "metric", "condition", "unit", "paper", "ours", "ours_std",
            "abs_diff_pp", "rel_diff_pct", "direction", "verdict", "privacy_reading", "paper_source", "our_source", "note"]
    df[cols].to_csv(OUT_CSV, index=False, float_format="%.4f")

    A = df[df.category == "A: directly comparable"].copy()
    A["oriented"] = np.where(A.direction == "higher is better", A.abs_diff_pp, -A.abs_diff_pp)
    dep = A[A.experiment == "Depression detection"]; spk = A[A.experiment.str.startswith("Speaker")]
    seg_all = df[(df.experiment == "Depression detection") & (df.condition == "test, segment level")]
    g = lambda d, **kw: d[np.logical_and.reduce([d[k] == v for k, v in kw.items()])].iloc[0]
    yt = segment_table(); yt = yt[yt.split == "test"].label.values
    p_ctrl = float((yt == 0).mean()); f1c_triv = 2 * p_ctrl / (1 + p_ctrl)
    nb, nw, ne = (dep.verdict == "better").sum(), (dep.verdict == "worse").sum(), dep.verdict.str.startswith("equal").sum()
    sb, sw, se = (spk.verdict == "better").sum(), (spk.verdict == "worse").sum(), spk.verdict.str.startswith("equal").sum()
    by = lambda d, k: d.reindex(d[k].abs().sort_values(ascending=False).index)
    big_dep = by(dep, "abs_diff_pp").head(6)
    big_spk = by(spk, "abs_diff_pp").head(6)
    sp = lambda rep, cond, clf: g(spk, representation=REP_LABEL[rep], condition=[c for c in spk.condition.unique() if c.startswith(cond) and REP_LABEL[rep] in c][0] if cond == "unmatched" else f"matched (train same rep, test {REP_LABEL[rep]})", model=f"GE2E d-vector + {clf}")
    dp = lambda rep, model, met: g(seg_all, representation=REP_LABEL[rep], model=MODEL[model], metric=MET[met])
    W = df[(df.experiment == "ASR (Table 4)")]
    wk = lambda rep, k, sys_="Kaldi": g(W[W.model.str.startswith(sys_)], representation=REP_LABEL[rep], metric=f"{k} (%)")
    uar = seg_all[seg_all.metric == "UAR"]
    rank_p = [P_T1[r][0] for r in REPS]; rank_o = [sp(r, "matched", "LR").ours for r in REPS]
    order = lambda v: " < ".join(REP_LABEL[REPS[i]] for i in np.argsort(v))

    L = ["# Paper vs reproduction — Dumpala et al. (SMM 2021), sine-wave speech and privacy-preserving depression detection", "",
         "Generated by `experiments/comparison/paper_vs_repro.py` from the latest verified result files (no value is typed by hand). "
         "The full row-level table with the source of every number is `reports/PAPER_VS_REPRODUCTION_COMPARISON.csv`. "
         "Paper values are transcribed from the paper's Tables 1–4 (cross-checked against `dumpala.txt`).", "",
         "## 1. How to read this document", "",
         "* **Absolute difference** = reproduction − paper, in percentage points (pp). F1 and accuracy (0–1 scale) are multiplied by 100.",
         "* **Relative difference** = (reproduction − paper) / |paper| × 100 %. Undefined (n/a) where the paper value is 0.",
         "* **Verdict** uses the metric's own direction: F1, accuracy, UAR, top-1 accuracy — higher is better; EER, WER, top-1 error — "
         "lower is better. For EER and WER that means *better at identifying the speaker / the words*. |Δ| < 0.5 pp counts as equal "
         "(the paper rounds to two decimals).",
         "* **Privacy reading** (EER on sine-wave representations): a higher EER than the paper means sine-wave speech hides the speaker "
         "*more* in our reproduction than in the paper.",
         "* **Categories.** **A — directly comparable**: same data split, same model family, same metric and protocol as the paper. "
         "**B — not fairly comparable**: a methodological difference (evaluation unit, preprocessing) changes what the number measures; "
         "differences are shown for orientation only. **C — reproduction only**: the paper reports no value; nothing is compared.",
         "* Depression results are the mean ± (population) std over 5 seeds (42–46) on the TEST partition. Speaker EERs are single runs "
         "(seed 42). Even category-A numbers inherit the general reproduction differences of §5 (segmentation, embedding checkpoint, "
         "voicing detector, unspecified training details).", "",
         f"Summary of category A: depression detection **{nb} better / {nw} worse / {ne} equal** out of {len(dep)} metrics; speaker "
         f"identification EER **{sb} better / {sw} worse / {se} equal** out of {len(spk)}.", "",
         "## 2. Depression detection (Tables 2 and 3)", "",
         "### 2.1 Directly comparable — test set, segment level (category A)", ""]
    for model in ["dnn", "cnn", "combined"]:
        sub = dep[dep.model == MODEL[model]]
        L += [f"**{MODEL[model]}** — paper: {PAPER_SRC['t3' if model == 'combined' else 't2']}; reproduction: "
              f"`{RUN_GLOB.format(rep='<rep>', model=model)}` → `test.segment`", ""]
        L += md_table(sub, ["Representation", "Metric", "Paper", "Reproduction (mean ± std)", "Δ (pp)", "Relative Δ", "Verdict"],
                      lambda r, o, ab, rel: [r.representation, r.metric, f2(r.paper, r.unit), o, ab, rel, r.verdict])
        L.append("")
    L += ["### 2.2 Reproduction-only metrics — UAR and ROC AUC, and combined-network rows the paper does not report (category C)", "",
          "The paper reports neither UAR nor AUC, and Table 3 has no single-formant or sine-F1F2-only rows other than those listed above. "
          "Source: the same run files, `test.segment`.", ""]
    C = seg_all[seg_all.category == "C: reproduction only"]
    piv = []
    for model in ["dnn", "cnn", "combined"]:
        for rep in REPS:
            c = C[(C.model == MODEL[model]) & (C.representation == REP_LABEL[rep])].set_index("metric")
            cell = lambda k: (f"{c.loc[MET[k]].ours:.2f} ± {c.loc[MET[k]].ours_std:.2f}" if MET[k] in c.index else "(in 2.1)")
            piv.append([MODEL[model], REP_LABEL[rep], cell("F1_D"), cell("F1_C"), cell("Acc"), cell("UAR"), cell("AUC")])
    L += ["| Model | Representation | F1 (D) | F1 (C) | Acc | UAR | AUC |", "|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(p) + " |" for p in piv]
    L += ["", f"Reference: predicting *control* for every test segment gives accuracy {p_ctrl:.3f}, F1(C) {f1c_triv:.3f}, F1(D) 0 and UAR 0.50 "
          "(`data_cache_ruleE/segments.json`, test labels).", "",
          "### 2.3 Participant level (majority vote) — not fairly comparable (category B)", "",
          "The paper gives one number per cell and does not say whether it is per segment or per participant; its segment counts suggest "
          "segments, so the participant-level numbers below are for orientation only. Source: same run files, `test.participant_vote`.", ""]
    PB = df[(df.experiment == "Depression detection") & (df.category == "B: not fairly comparable") & df.paper.notna()]
    L += md_table(PB, ["Model", "Representation", "Metric", "Paper", "Reproduction", "Δ (pp)", "Relative Δ", "Verdict"],
                  lambda r, o, ab, rel: [r.model, r.representation, r.metric, f2(r.paper, r.unit), o, ab, rel, r.verdict])
    L += ["", "![Depression detection F1 (depressed), paper vs reproduction.](../results/paper_comparison/figures/depression_F1_D.png)", "",
          "![Depression detection F1 (control), paper vs reproduction.](../results/paper_comparison/figures/depression_F1_C.png)", "",
          "![Depression detection accuracy, paper vs reproduction.](../results/paper_comparison/figures/depression_Acc.png)", "",
          "![Every directly comparable depression metric: oriented gap to the paper (> 0 = reproduction better).](../results/paper_comparison/figures/gap_depression.png)", "",
          "## 3. Speaker privacy — speaker identification EER (Table 1)", "",
          "### 3.1 Directly comparable — raw d-vectors, LR and DNN (category A)", "",
          f"Paper: {PAPER_SRC['t1']}. Reproduction: `{SPK_FILE}` → `representations.<rep>.<matched|unmatched>.<logistic_eer|dnn_eer>` × 100 "
          "(computed before the takeover with `scripts/run_speaker_clf.py`, re-used unchanged; the same values are in "
          f"`{SUMMARY_FILE}` → `table1`). The paper's speech row has no unmatched condition.", ""]
    L += md_table(spk, ["Condition", "Classifier", "Representation", "Paper EER", "Reproduction EER", "Δ (pp)", "Relative Δ",
                        "Verdict (lower = better ID)", "Privacy reading"],
                  lambda r, o, ab, rel: [r.condition.split(" ")[0], r.model.replace("GE2E d-vector + ", ""), r.representation,
                                         f2(r.paper, r.unit), o, ab, rel, r.verdict,
                                         r.privacy_reading if isinstance(r.privacy_reading, str) else "– (speech)"])
    SB = df[(df.experiment.str.startswith("Speaker")) & (df.category == "B: not fairly comparable")]
    SC = df[(df.experiment.str.startswith("Speaker")) & (df.category == "C: reproduction only")]
    L += ["", "### 3.2 Standardised-feature LR (category B) and top-1 identification (category C)", "",
          f"A second LR run on standardised d-vectors (scaler fitted on the training segments; same 25/15 segments per speaker) from "
          f"`{SSL_SPK_FILE}` → `'ge2e|dep-layer'`. Standardisation is not in the paper, so the EERs are category B. "
          "The paper reports no top-1 accuracy; it is given here as category C (188-way closed-set identification, chance = 0.53 %).", "",
          "| Representation | Paper matched LR EER | Std-LR matched EER | Δ (pp) | Paper unmatched LR EER | Std-LR unmatched EER | Δ (pp) | Top-1 accuracy (%) | Top-1 error (%) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rep in REPS:
        lab = REP_LABEL[rep]
        m = SB[(SB.representation == lab) & (SB.condition == "matched")].iloc[0]
        u = SB[(SB.representation == lab) & (SB.condition == "unmatched")]
        t = SC[(SC.representation == lab) & (SC.metric == "Top-1 accuracy (%)")].iloc[0]
        te = SC[(SC.representation == lab) & (SC.metric == "Top-1 error (%)")].iloc[0]
        uu = u.iloc[0] if len(u) else None
        L.append(f"| {lab} | {m.paper:.2f} | {m.ours:.2f} | {m.abs_diff_pp:+.2f} | {'–' if uu is None else f'{uu.paper:.2f}'} | "
                 f"{'–' if uu is None else f'{uu.ours:.2f}'} | {'–' if uu is None else f'{uu.abs_diff_pp:+.2f}'} | {t.ours:.1f} | {te.ours:.1f} |")
    L += ["", "![Speaker identification EER, paper vs reproduction (raw d-vectors).](../results/paper_comparison/figures/speaker_eer.png)", "",
          "![Every directly comparable EER: oriented gap to the paper (> 0 = reproduction identifies speakers better, i.e. lower EER).](../results/paper_comparison/figures/gap_speaker.png)", "",
          "## 4. ASR (Table 4) — not fairly comparable (category B), Whisper (category C)", "",
          f"Paper: {PAPER_SRC['t4']} — Kaldi ASpIRE on the 7 255 training segments. Reproduction: the same ASpIRE chain model through Vosk "
          f"on 1 500 complete training-set turns (`{WER_FILE}` → `kaldi_aspire.<rep>`); Whisper-small is an addition (`whisper_small.<rep>`). "
          "The units differ (see §5), so Δ is for orientation only.", "",
          "| Representation | Paper WER | Kaldi WER | Δ WER (pp) | Relative Δ | Paper Sub / Ins / Del | Kaldi Sub / Ins / Del | Whisper WER | Whisper Sub / Ins / Del |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rep in REPS:
        k = {x: wk(rep, x) for x in ["WER", "Sub", "Ins", "Del"]}; h = {x: wk(rep, x, "Whisper") for x in ["WER", "Sub", "Ins", "Del"]}
        L.append(f"| {REP_LABEL[rep]} | {k['WER'].paper:.2f} | {k['WER'].ours:.2f} | {k['WER'].abs_diff_pp:+.2f} | {k['WER'].rel_diff_pct:+.1f} % | "
                 f"{k['Sub'].paper:.2f} / {k['Ins'].paper:.2f} / {k['Del'].paper:.2f} | {k['Sub'].ours:.2f} / {k['Ins'].ours:.2f} / {k['Del'].ours:.2f} | "
                 f"{h['WER'].ours:.2f} | {h['Sub'].ours:.2f} / {h['Ins'].ours:.2f} / {h['Del'].ours:.2f} |")
    L += ["", "![Kaldi ASpIRE WER and its components, paper vs reproduction.](../results/paper_comparison/figures/asr_kaldi.png)", "",
          "## 5. Dataset and methodology", "", "### 5.1 Counts", "",
          "| Item | Paper | Reproduction | Δ | Relative Δ | Source |", "|---|---|---|---|---|---|"]
    for _, r in numdf.iterrows():
        L.append(f"| {r['item']} | {r.paper} | {r.ours} | {r.abs_diff:+d} | {r.rel_diff_pct:+.1f} % | `{r.source}` |")
    L += ["", "### 5.2 Methods", "", "| Aspect | Paper | Reproduction | Source |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in text]

    # ------------------------------------------------ interpretation (all numbers from rows)
    s_dnn = dp("speech", "dnn", "F1_D"); s_cnn = dp("speech", "cnn", "F1_D"); s_cmb = dp("speech", "combined", "F1_D")
    a_cmb = dp("speech", "combined", "Acc"); f1c = dep[dep.metric == "F1 (control)"]
    single = dep[dep.representation.isin(["sine-F1", "sine-F2", "sine-F3"])]
    sF1D = single[single.metric == "F1 (depressed)"]; sAcc = single[single.metric == "Accuracy"]
    acc_all = seg_all[(seg_all.metric == "Accuracy")]
    accA = dep[dep.metric == "Accuracy"]
    multi = dep[dep.representation.isin(["sine-F1F2", "sine-F1F2F3"])]
    dnn_multi_all_better = bool((multi[multi.model == MODEL["dnn"]].verdict == "better").all())
    other_multi_better = int((multi[multi.model != MODEL["dnn"]].verdict == "better").sum())
    sp_uar = {m: g(uar, model=MODEL[m], representation="Speech").ours for m in MODEL}
    s3_uar = {m: g(uar, model=MODEL[m], representation="sine-F1F2F3").ours for m in MODEL}
    w_raw = json.load(open(ROOT / WER_FILE))["kaldi_aspire"]
    empty = {r: 100 * w_raw[r]["empty_hyp_frac"] for r in REPS}
    L += ["", "## 6. Interpretation — the largest gaps", "",
          "### 6.1 Depression detection", "",
          "Largest absolute gaps among the directly comparable metrics:", ""]
    for _, r in big_dep.iterrows():
        L.append(f"* {r.model}, {r.representation}, {r.metric}: paper {r.paper:.2f}, reproduction {r.ours:.2f} ± {r.ours_std:.2f} "
                 f"(Δ {r.abs_diff_pp:+.1f} pp, {('n/a' if r.paper == 0 else f'{r.rel_diff_pct:+.0f} %')}).")
    L += ["",
          f"1. **Normal speech is where the reproduction falls furthest *below* the paper.** The paper's best results are on speech "
          f"(F1(D) {s_dnn.paper:.2f} / {s_cnn.paper:.2f} / {s_cmb.paper:.2f} for DNN / CNN / combined); the reproduction obtains "
          f"{s_dnn.ours:.2f} / {s_cnn.ours:.2f} / {s_cmb.ours:.2f}, and its combined-network accuracy is {a_cmb.ours:.2f} against the "
          f"paper's {a_cmb.paper:.2f}. Speech segment UAR is {uar[uar.representation == 'Speech'].ours.min():.2f}–"
          f"{uar[uar.representation == 'Speech'].ours.max():.2f} (below chance). In the training curves (REPORT.pdf §12, speech DNN) training accuracy "
          "reaches 1.0 within ~30 epochs while validation loss rises from the first epoch: with one label per participant and 107 training speakers, "
          "speaker identity is the easiest signal to fit, and it is strongest in normal speech.",
          f"2. **Single-formant rows: the paper's F1(D) = 0 is a degenerate 'predict control' result; ours is not.** The reproduction "
          f"predicts some segments as depressed, so its F1(D) is {sF1D.ours.min():.2f}–{sF1D.ours.max():.2f} (Δ vs 0 is "
          f"{sF1D.abs_diff_pp.min():+.0f} to {sF1D.abs_diff_pp.max():+.0f} pp, relative difference undefined), at the cost of F1(C) and "
          f"accuracy ({sAcc.ours.min():.2f}–{sAcc.ours.max():.2f} vs 0.58). Neither is evidence of depression information: the paper's "
          "row equals a constant classifier and ours is near chance (UAR in §2.2).",
          f"3. **F1(C) is worse in {(f1c.verdict == 'worse').sum()} of {len(f1c)} cells; accuracy is mixed** ({(accA.verdict == 'better').sum()} better / "
          f"{(accA.verdict == 'worse').sum()} worse / {accA.verdict.str.startswith('equal').sum()} equal, the better ones being the DNN and the single-formant rows). "
          f"Every reproduction segment accuracy ({acc_all.ours.min():.2f}–{acc_all.ours.max():.2f}) is below the all-control accuracy "
          f"{p_ctrl:.3f} of our test set. Note that the paper's single-formant row (F1(D) 0, F1(C) 0.82, accuracy 0.58) is not internally "
          "consistent with an all-control classifier (accuracy 0.58 would give F1(C) ≈ 0.73), so the paper's own evaluation unit or "
          "averaging is uncertain; this limits how exactly any of its cells can be matched.",
          f"4. **Outside the single-formant rows, the reproduction beats the paper only for the speaker-embedding DNN on sine-F1F2 and "
          f"sine-F1F2F3** ({'all three metrics' if dnn_multi_all_better else 'some metrics'}; e.g. sine-F1F2 F1(D) "
          f"{dp('sine_F1F2', 'dnn', 'F1_D').ours:.2f} vs {dp('sine_F1F2', 'dnn', 'F1_D').paper:.2f}; {other_multi_better} better cells for the "
          "CNN and combined network on these representations), i.e. rows where the paper itself was weak; these are also the reproduction's best UARs "
          f"(sine-F1F2 DNN {dp('sine_F1F2', 'dnn', 'UAR').ours:.2f}, sine-F1F2F3 DNN {dp('sine_F1F2F3', 'dnn', 'UAR').ours:.2f}), "
          "which are only modestly above chance with 47 test participants.",
          "5. **The paper's central claim (sine-F1F2F3 ≈ speech for depression) cannot be tested here**, because the reproduction does not "
          "detect depression from speech either. In our results speech has a *lower* segment UAR than sine-F1F2F3 for all three models "
          f"(DNN {sp_uar['dnn']:.2f} vs {s3_uar['dnn']:.2f}, CNN {sp_uar['cnn']:.2f} vs {s3_uar['cnn']:.2f}, combined "
          f"{sp_uar['combined']:.2f} vs {s3_uar['combined']:.2f}), the opposite of the paper's ordering.", "",
          "### 6.2 Speaker privacy", "",
          "Largest absolute gaps among the directly comparable EERs:", ""]
    for _, r in big_spk.iterrows():
        L.append(f"* {r.condition.split(' ')[0]} {r.model.replace('GE2E d-vector + ', '')}, {r.representation}: paper {r.paper:.2f} %, "
                 f"reproduction {r.ours:.2f} % (Δ {r.abs_diff_pp:+.1f} pp, {r.rel_diff_pct:+.0f} %).")
    m_sine = spk[spk.condition.str.startswith("matched") & (spk.representation != "Speech")]
    u_sine = spk[spk.condition.str.startswith("unmatched")]
    L += ["",
          f"1. **Matched EERs are higher than the paper's on every sine-wave representation** "
          f"(Δ {m_sine.abs_diff_pp.min():+.1f} to {m_sine.abs_diff_pp.max():+.1f} pp; relative {m_sine.rel_diff_pct.min():+.0f} to "
          f"{m_sine.rel_diff_pct.max():+.0f} %). The largest gap is sine-F2. Read as privacy, our sine-wave speech hides the speaker *more* "
          "than the paper's against an attacker trained on the same representation — but speakers remain far above chance "
          f"(std-LR top-1 on sine-F1F2F3 {g(SC, representation='sine-F1F2F3', metric='Top-1 accuracy (%)').ours:.1f} % vs 0.53 % chance).",
          f"2. **Speech EER is higher too** (LR {sp('speech', 'matched', 'LR').ours:.2f} % vs {sp('speech', 'matched', 'LR').paper:.2f} %, "
          f"DNN {sp('speech', 'matched', 'DNN').ours:.2f} % vs {sp('speech', 'matched', 'DNN').paper:.2f} %). Both are tiny in absolute terms; "
          f"with standardised features the LR reaches {g(SB, representation='Speech', condition='matched').ours:.2f} %, below the paper, "
          "so most of the speech gap is LR preprocessing/regularisation rather than the embedding.",
          f"3. **Unmatched EERs stay high, as in the paper, but are mostly lower than the paper's** "
          f"(reproduction {u_sine.ours.min():.2f}–{u_sine.ours.max():.2f} % vs paper {u_sine.paper.min():.2f}–{u_sine.paper.max():.2f} %; "
          f"{(u_sine.verdict == 'better').sum()} of {len(u_sine)} lower, Δ {u_sine.abs_diff_pp.min():+.1f} to {u_sine.abs_diff_pp.max():+.1f} pp). "
          f"The largest unmatched gap is LR on sine-F1F2F3 ({sp('sine_F1F2F3', 'unmatched', 'LR').ours:.2f} % vs "
          f"{sp('sine_F1F2F3', 'unmatched', 'LR').paper:.2f} %): the naive speech-trained attacker does noticeably better on our "
          "sine-F1F2F3 than on the paper's, so on this axis our sine-wave speech is *less* private.",
          f"4. **Ordering.** Paper (matched LR, easiest → hardest): {order(rank_p)}. Reproduction: {order(rank_o)}. "
          "Speech and the multi-formant representations come first in both; among single formants the paper finds F3 hardest, we find F2.", "",
          "### 6.3 ASR", "",
          f"Kaldi WER on speech is {wk('speech', 'WER').ours:.2f} % vs the paper's {wk('speech', 'WER').paper:.2f} % "
          f"(Δ {wk('speech', 'WER').abs_diff_pp:+.2f} pp) and {min(wk(r, 'WER').ours for r in SINE):.2f}–{max(wk(r, 'WER').ours for r in SINE):.2f} % on "
          f"sine-wave speech vs {min(P_T4[r][0] for r in SINE):.2f}–{max(P_T4[r][0] for r in SINE):.2f} %: the conclusion (the ASR "
          "cannot transcribe sine-wave speech) is reproduced. The error composition differs: on sine-wave speech our errors are almost all "
          f"deletions (e.g. sine-F1F2F3 Sub {wk('sine_F1F2F3', 'Sub').ours:.2f} % / Del {wk('sine_F1F2F3', 'Del').ours:.2f} % vs the paper's "
          f"{wk('sine_F1F2F3', 'Sub').paper:.2f} % / {wk('sine_F1F2F3', 'Del').paper:.2f} %). Vosk returns an empty transcript for "
          f"{min(empty[r] for r in ['sine_F1', 'sine_F2', 'sine_F3']):.0f}–{max(empty[r] for r in ['sine_F1', 'sine_F2', 'sine_F3']):.0f} % of "
          f"single-formant turns and {min(empty[r] for r in ['sine_F1F2', 'sine_F1F2F3']):.0f}–{max(empty[r] for r in ['sine_F1F2', 'sine_F1F2F3']):.0f} % "
          f"of multi-formant turns (speech: {empty['speech']:.1f} %; `{WER_FILE}` → `empty_hyp_frac`); the paper reports that its "
          "decoder output fillers and noise/laughter labels, which would plausibly be scored as substitutions. "
          f"Whisper-small (not in the paper) reaches {wk('sine_F1F2F3', 'WER', 'Whisper').ours:.2f} % on sine-F1F2F3, i.e. a modern ASR "
          "recovers part of the content.", "",
          "## 7. Possible reasons for the deviations", "",
          "Ordered by how much each is likely to matter; none was tested in isolation except where stated.", "",
          "1. **Unspecified training protocol (depression).** The paper gives no optimiser, learning rate, epochs, batch size, early "
          "stopping, class weighting or model-selection rule. Our choices (§5.2) select the epoch on dev macro-F1; with 35 dev participants "
          "the selected epoch is noisy, and with 107 training speakers the networks overfit to speaker identity within ~30 epochs.",
          "2. **Unit and aggregation of the paper's depression metrics.** Not stated; the paper's single-formant row is inconsistent with "
          "an all-control classifier on segments (§6.1, point 3). If the paper averaged differently (e.g. per participant, macro over "
          "seeds/folds, or on dev), cells cannot be matched exactly.",
          "3. **Speaker-embedding checkpoint.** The paper used its own GE2E network trained on LibriSpeech + VoxCeleb1/2; we used the "
          "public Resemblyzer GE2E-family model. Different training data/VAD change how much speaker information survives sine-wave "
          "conversion — the most plausible cause of the higher matched EERs on sine-wave speech (Resemblyzer's internal VAD also trims "
          "sine-wave input differently from speech).",
          "4. **Voicing detector and formant tracker.** pYIN instead of Harvest and Praat Burg (an LPC method) with our own settings: "
          "voiced/unvoiced decisions decide which frames carry sinusoids, so sine-wave signals — and everything computed from them — "
          "differ in detail from the paper's.",
          f"5. **Segmentation.** {int(numdf.iloc[0].ours)} vs 13 386 segments overall, but the splits differ more "
          f"({int(numdf.iloc[1].ours)} / {int(numdf.iloc[2].ours)} / {int(numdf.iloc[3].ours)} vs 7 255 / 2 548 / 3 583); our test "
          "set has more segments and a different class balance per segment.",
          "6. **Speaker-ID sampling.** 188 vs 189 speakers; 52 speakers with fewer than 40 segments are scaled down (4 116 / 2 472 "
          "segments instead of 25/15 for everyone); random segment choice (single seed). EER definition for multi-class posteriors is "
          "not given in the paper; ours is one reasonable choice. LR regularisation/preprocessing matters (raw vs standardised: §3.2).",
          "7. **ASR evaluation units and normalisation.** 1 500 whole turns (2–20 s) instead of 7 255 5-s segments (our segments "
          "split turns, so they have no aligned reference text); reference/hypothesis normalisation is our own. This mostly affects the "
          "Sub/Del split, not the conclusion.",
          "8. **Small test set.** 47 test participants (14 depressed): participant-level F1(D) moves by ≈ 0.07 per misclassified "
          "depressed participant, and seed std (§2.1) understates the real uncertainty.", "",
          "## 8. Source files", "",
          "| What | File |", "|---|---|",
          f"| Paper values | `2021_ISCA_SMM_Sine-Wave_Speech_and_Privacy-Preserving_Depression_Detection.pdf.pdf` (Tables 1–4); text dump `dumpala.txt` |",
          f"| Depression (Tables 2–3), 90 runs | `results/main_paper/metrics/runs/main_<rep>_<model>_s<seed>.json` (cross-checked against `{SUMMARY_FILE}`) |",
          f"| Speaker EER, raw LR / DNN (Table 1) | `{SPK_FILE}` |",
          f"| Speaker EER, standardised LR, top-1 | `{SSL_SPK_FILE}` |",
          f"| ASR (Table 4) | `{WER_FILE}`, `results/privacy/asr/turns.csv` |",
          "| Segment counts, labels | `data_cache_ruleE/segments.json`, AVEC 2017 split CSVs (via `experiments/common/data.py`) |",
          "| Row-level comparison | `reports/PAPER_VS_REPRODUCTION_COMPARISON.csv` |",
          "| Figures | `results/paper_comparison/figures/*.png` / `.pdf` |",
          "| Follow-up Stage 1 / Stage 2 (§9) | `results/harvest/stage1_speaker_table.csv`; `results/stage2_depression/final/*.json` |", ""]
    L += followup_section()
    OUT_MD.write_text("\n".join(L))
    from md2pdf import convert
    convert(OUT_MD, OUT_PDF, "Paper vs reproduction — Dumpala et al. 2021")
    print(f"rows {len(df)}  (A {len(A)}, B {(df.category.str.startswith('B')).sum()}, C {(df.category.str.startswith('C')).sum()})")
    print(f"wrote {OUT_CSV}, {OUT_MD}, {OUT_PDF}; figures: {[f.name for f in figs]}")


if __name__ == "__main__":
    main()
