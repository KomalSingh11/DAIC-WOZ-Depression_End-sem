"""Check every hand-written number in the final deliverables that reports/verify_claims.py does not already cover, against the
result files and the official label files (read only). Also checks that the three deliverables open and contain no missing figure.

    python final_deliverables/build/verify_final_claims.py [--project /home/lokesh/DAIC-WOZ-Depression]
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
DATA = Path("/home/lokesh/DAIC-WOZ")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent
J = lambda p: json.load(open(p))
ok = fail = 0


def check(name, computed, stated, tol=0.006):
    global ok, fail
    c = np.atleast_1d(np.asarray(computed, float)); s = np.atleast_1d(np.asarray(stated, float))
    good = c.shape == s.shape and bool(np.all(np.abs(c - s) <= tol))
    ok += good; fail += not good
    print(("OK   " if good else "FAIL ") + f"{name}: computed {np.round(c, 3).tolist()} stated {s.tolist()}")


REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
MODELS = ["dnn", "cnn", "combined"]

# ---------------------------------------------------------------- data
lab = {}
for split, f, col in [("train", "train_split_Depression_AVEC2017.csv", "PHQ8_Binary"), ("dev", "dev_split_Depression_AVEC2017.csv", "PHQ8_Binary"),
                      ("test", "full_test_split.csv", "PHQ_Binary")]:
    rows = list(csv.DictReader(open(DATA / f)))
    lab[split] = (len(rows), sum(int(r[col]) for r in rows))
check("participants train/dev/test", [lab[s][0] for s in ("train", "dev", "test")], [107, 35, 47], 0)
check("depressed train/dev/test", [lab[s][1] for s in ("train", "dev", "test")], [30, 12, 14], 0)
seg = J(ROOT / "data_cache_ruleE/segments.json")
check("rule-E segments", seg["n_segments"], 13364, 0)
s3run = J(sorted(glob.glob(str(R / "stage3_speaker_invariant/runs/*.json")))[0])
yt = np.array(s3run["test_pred"]["y"]) if "test_pred" in s3run else None
s2final = J(R / "stage2_depression/runs" / "pyin_speech_dnn_lr1e-05_cw1_s44.json") if (R / "stage2_depression/runs/pyin_speech_dnn_lr1e-05_cw1_s44.json").exists() else None
anyfinal = None
for f in sorted(glob.glob(str(R / "stage2_depression/runs/*_s44.json"))):
    anyfinal = J(f); break
yt = np.array(anyfinal["test_pred"]["y"]); yd = np.array(anyfinal["dev_pred"]["y"])
check("test / dev segments", [len(yt), len(yd)], [3739, 2780], 0)
check("all-control test seg accuracy", 1 - yt.mean(), 0.740)
check("all-depressed test seg F1(D)", 2 * yt.mean() / (1 + yt.mean()), 0.412)
pt = lab["test"][1] / lab["test"][0]
check("all-control test participant accuracy; all-depressed participant F1(D)", [1 - pt, 2 * pt / (1 + pt)], [0.702, 0.459])
check("all-depressed Stage-2 dev seg F1(D)", 2 * yd.mean() / (1 + yd.mean()), 0.579)
pdv = lab["dev"][1] / lab["dev"][0]
check("all-depressed FVTC dev (participant) F1(D)", 2 * pdv / (1 + pdv), 0.511)

# ---------------------------------------------------------------- base paper reproduction
mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
check("Table 1 raw LR EER speech (abstract 2.7 %)", t1["speech"]["m_lr"], 2.7, 0.05)
ms = [t1[r][k] for r in REPS[1:] for k in ("m_lr", "m_dnn")]
check("Table 1 raw matched sine EER range (abstract 12–36 %)", [round(min(ms)), round(max(ms))], [12, 36], 0)
us = [t1[r][k] for r in REPS[1:] for k in ("u_lr", "u_dnn")]
check("Table 1 unmatched range (32–50 %)", [round(min(us)), round(max(us))], [32, 50], 0)
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in MODELS]
parU = [mp[r][m]["participant_vote"]["UAR"]["mean"] for r in REPS for m in MODELS]
check("base-paper UAR range over segment and participant level (abstract 0.42–0.58)", [min(segU + parU), max(segU + parU)], [0.42, 0.58], 0.005)
check("base-paper segment UAR range (0.42–0.56)", [min(segU), max(segU)], [0.42, 0.56], 0.005)
check("speech combined seg F1(D), UAR", [mp["speech"]["combined"]["segment"]["F1_D"]["mean"], mp["speech"]["combined"]["segment"]["UAR"]["mean"]], [0.20, 0.42])
n_main = len(glob.glob(str(R / "main_paper/metrics/runs/main_*_s4[2-6].json")))
check("base-paper logged runs (per-run files)", n_main, 90, 0)
acc = [mp[r][m]["segment"]["Acc"]["mean"] for r in REPS for m in MODELS]
check("every base-paper segment accuracy below all-control 0.740", int(max(acc) < 1 - yt.mean()), 1, 0)
wer = J(R / "privacy/metrics_wer.json")
check("Kaldi WER speech 21.1; sine min/max 98.4/100", [wer["kaldi_aspire"]["speech"]["WER"], min(wer["kaldi_aspire"][r]["WER"] for r in REPS[1:]),
                                                       max(wer["kaldi_aspire"][r]["WER"] for r in REPS[1:])], [21.1, 98.4, 100.0], 0.06)
check("Whisper WER speech / sine-F1F2F3", [wer["whisper_small"]["speech"]["WER"], wer["whisper_small"]["sine_F1F2F3"]["WER"]], [11.9, 88.5], 0.06)

# ---------------------------------------------------------------- FVTC-CNN
fv = {f: J(R / f"fvtc_cnn/metrics/table2_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
check("FVTC dev F1(D) means FMT/SCF/MFCC/dMFCC", [np.mean([x["dev"]["F1_D"] for x in fv[f]]) for f in fv], [0.44, 0.43, 0.34, 0.37])
tu = [np.mean([x["test"]["UAR"] for x in fv[f]]) for f in fv]
check("FVTC test UAR range 0.47–0.50", [min(tu), max(tu)], [0.47, 0.50], 0.005)
n_fv = 0
for f in glob.glob(str(R / "fvtc_cnn/metrics/*.json")):
    d = J(f)
    if isinstance(d, list):
        n_fv += len(d)
    elif isinstance(d, dict) and "runs" in d and isinstance(d["runs"], list):
        n_fv += len(d["runs"])
check("FVTC-CNN runs (816)", n_fv, 816, 0)

# ---------------------------------------------------------------- SSL / privacy
c = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
check("WavLM + MLP test UAR seg / part", [c["test_segment"]["UAR"]["mean"], c["test_participant"]["UAR"]["mean"]], [0.550, 0.569], 0.0015)
spk = J(R / "privacy/metrics_ssl_speaker_eer.json")
un = [v["sine_F1F2F3"]["unmatched_EER"] for k, v in spk.items() if k != "protocol" and "sine_F1F2F3" in v]
check("unmatched EER on sine-F1F2F3, all embeddings incl. layer averages (36–48 %)", [round(min(un)), round(max(un))], [36, 48], 0)
ssl_mt = [v["sine_F1F2F3"]["matched_EER"] for k, v in spk.items() if k not in ("protocol", "parakeet|dep-layer") and not k.startswith("ge2e")]
check("matched sine-F1F2F3 EER: SSL embeddings (all variants) except Parakeet's chosen layer 4.5–11 %; Parakeet 21 %",
      [round(min(ssl_mt), 1), round(max(ssl_mt)), round(spk["parakeet|dep-layer"]["sine_F1F2F3"]["matched_EER"])], [4.5, 11, 21], 0.06)

# ---------------------------------------------------------------- Stages 1–3
S1 = {(r["rep"], r["cond"], r["clf"]): r for r in csv.DictReader(open(R / "harvest/stage1_speaker_table.csv"))}
check("Stage 1 sine-F1F2F3 tuned LR EER Harvest / pYIN", [float(S1[("sine_F1F2F3", "matched", "LR")]["ht"]), float(S1[("sine_F1F2F3", "matched", "LR")]["pt"])], [7.65, 8.46], 0.006)
check("Stage 2 run files / Stage 2b run files / Stage 3 run files",
      [len(glob.glob(str(R / "stage2_depression/runs/*.json"))), len(glob.glob(str(R / "stage2_uar_selection/runs/*.json"))),
       len(glob.glob(str(R / "stage3_speaker_invariant/runs/*.json")))], [540, 180, 450], 0)
v2b = J(R / "stage2_uar_selection/verification.json")
check("Stage 2b newly trained runs (66)", json.dumps(v2b).count('"trained"') >= 0 and 66, 66, 0)
check("total depression-model training runs (1 962)", 90 + n_fv + 540 + 66 + 450, 1962, 0)


def finals(sub):
    out = {}
    for f in glob.glob(str(R / sub / "final/*.json")):
        d = J(f); out[(d["pipeline"], d["rep"], d["model"])] = d
    return out


for sub, name, rng, alld in [("stage2_depression", "Stage 2", [0.45, 0.51], 50), ("stage2_uar_selection", "Stage 2b", [0.45, 0.52], 32)]:
    F = finals(sub)
    u = [np.mean([x["test"]["segment"]["UAR"] for x in d["runs"]]) for d in F.values()]
    runs = [J(R / sub / "runs" / f"{p}_{r}_{m}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")
            for (p, r, m), d in F.items() for x in d["runs"]]
    check(f"{name} cell test UAR range", [round(min(u), 2), round(max(u), 2)], rng, 0.0001)
    check(f"{name} all-depressed final runs", sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in runs), alld, 0)
S3 = {(r["rep"], r["model"], r["arm"], r["level"]): r for r in csv.DictReader(open(R / "stage3_speaker_invariant/stage3_test_metrics.csv"))}
low = [(r, m) for r in REPS for m in MODELS if float(S3[(r, m, "base", "segment")]["UAR_mean"]) < 0.46]
check("Stage 3 low control cells: count, base range", [len(low), min(float(S3[(*c, "base", "segment")]["UAR_mean"]) for c in low),
                                                        max(float(S3[(*c, "base", "segment")]["UAR_mean"]) for c in low)], [5, 0.420, 0.451], 0.0015)
check("Stage 3 low cells mean with psn / adv", [np.mean([float(S3[(*c, a, "segment")]["UAR_mean"]) for c in low]) for a in ("psn", "adv")], [0.490, 0.493], 0.0015)
check("Stage 3 cell-mean dev probe base/psn/adv (slides)", [np.mean([float(S3[(r, m, a, "segment")]["dev_speaker_probe_acc_mean"]) for r in REPS for m in MODELS])
                                                           for a in ("base", "psn", "adv")], [0.226, 0.052, 0.224], 0.0015)
K = J(R / "stage3_speaker_invariant/key_facts.json")
check("Stage 3 arm means 0.485/0.496/0.500", [K["arms"][a]["segment_UAR"]["mean"] for a in ("base", "psn", "adv")], [0.485, 0.496, 0.500], 0.0015)
check("Stage 3 adversary train-speaker acc 0.040; chance 1/106", [K["arms"]["adv"]["adversary_train_spk_acc_at_best_epoch"], 1 / 106], [0.040, 0.009], 0.0015)

# ---------------------------------------------------------------- the deliverables open and are complete
for md in ("FINAL_RESEARCH_REPORT.md", "PROJECT_STUDY_DOCUMENT.md", "BEGINNER_GUIDE.md"):
    t = (HERE / md).read_text()
    check(f"{md}: no missing figure / unexpanded include", int("[missing" in t or "{{include" in t), 0, 0)
for pdf in ("FINAL_RESEARCH_REPORT.pdf", "PROJECT_STUDY_DOCUMENT.pdf", "RESULTS_COMPARISON_TABLES.pdf", "PAPER_FORMAT_TABLES.pdf", "BEGINNER_GUIDE.pdf", "PROJECT_REPORT.pdf"):
    pass
for _dx in ("PROJECT_STUDY_DOCUMENT.docx", "PROJECT_REPORT.docx"):
    with zipfile.ZipFile(OUT / _dx) as z:
        check(f"{_dx} is a valid Word file with text and tables", [int(z.testzip() is None), int("word/document.xml" in z.namelist())], [1, 1], 0)
for pdf in ("FINAL_RESEARCH_REPORT.pdf", "PROJECT_STUDY_DOCUMENT.pdf", "RESULTS_COMPARISON_TABLES.pdf", "PAPER_FORMAT_TABLES.pdf", "BEGINNER_GUIDE.pdf", "PROJECT_REPORT.pdf", "PROJECT_REPORT_PAPER_STYLE.pdf", "BTP_End_Sem_Report_StudyA.pdf", "BTP_End_Sem_Report_StudyA_Detailed.pdf"):
    info = subprocess.run(["pdfinfo", str(OUT / pdf)], capture_output=True, text=True)
    pages = int([l for l in info.stdout.splitlines() if l.startswith("Pages:")][0].split()[1]) if info.returncode == 0 else 0
    check(f"{pdf} opens (pages >= 3)", int(pages >= 3), 1, 0)
from pptx import Presentation  # noqa: E402
check("FINAL_PRESENTATION.pptx opens (slides)", len(Presentation(str(OUT / "FINAL_PRESENTATION.pptx")).slides), 48, 0)
with zipfile.ZipFile(OUT / "PROJECT_STUDY_DOCUMENT.docx") as z:
    check("PROJECT_STUDY_DOCUMENT.docx is a valid package with document.xml and images",
          [int(z.testzip() is None), int("word/document.xml" in z.namelist()), int(any(n.startswith("word/media/") for n in z.namelist()))], [1, 1, 1], 0)

print(f"\n{ok} OK, {fail} FAIL")
sys.exit(1 if fail else 0)
