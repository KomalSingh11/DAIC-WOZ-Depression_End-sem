"""Check every number that is written by hand in the report narrative / slides against the result files.
(Tables in the report are generated from the result files and need no check.)

    python reports/verify_claims.py
"""
import glob
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
J = lambda p: json.load(open(R / p))
mp = J("main_paper/metrics/summary.json")
wer = J("privacy/metrics_wer.json")
spk = J("privacy/metrics_ssl_speaker_eer.json")
gen = J("ssl/metrics/gender_check.json")
fus = J("fusion/metrics/fusion_results.json")
ft = J("ssl/finetune/wavlm_s0.json")
ea = J("ssl/metrics/embedding_analysis.json")["models"]
SSL = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
clf = {m: J(f"ssl/metrics/clf_{m}_speech.json") for m in SSL + ["ge2e"]}
clfs = {m: J(f"ssl/metrics/clf_{m}_sine_F1F2F3.json") for m in SSL + ["ge2e"]}
fv = {f: J(f"fvtc_cnn/metrics/table2_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
fvu = {f: J(f"fvtc_cnn/metrics/table2_selUAR_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
grid = {f: J(f"fvtc_cnn/metrics/grid_{f}.json") for f in ["fmt", "scf", "mfcc", "dmfcc"]}
T = lambda d, c, lvl, k="UAR": d["classifiers"][c]["summary"][lvl][k]["mean"]
best = lambda d: max(d["classifiers"], key=lambda c: d["classifiers"][c]["summary"]["dev_segment"]["UAR"]["mean"])
reps = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
seg = lambda r, m, k: mp[r][m]["segment"][k]["mean"]
part = lambda r, m, k: mp[r][m]["participant_vote"][k]["mean"]
rng = lambda v: (round(min(v), 3), round(max(v), 3))
ok = fail = 0


def check(name, computed, stated, tol=0.006):
    global ok, fail
    c = np.atleast_1d(np.asarray(computed, float)); s = np.atleast_1d(np.asarray(stated, float))
    good = c.shape == s.shape and np.all(np.abs(c - s) <= tol)
    ok += good; fail += not good
    print(("OK   " if good else "FAIL ") + f"{name}: computed {np.round(c, 3).tolist()} stated {s.tolist()}")


# main paper
check("speech combined seg F1(D), Acc", [seg("speech", "combined", "F1_D"), seg("speech", "combined", "Acc")], [0.20, 0.51])
check("speech UAR range (3 models, seg)", rng([seg("speech", m, "UAR") for m in ["dnn", "cnn", "combined"]]), [0.42, 0.48])
check("speech AUC range", rng([seg("speech", m, "AUC") for m in ["dnn", "cnn", "combined"]]), [0.38, 0.46])
check("single-formant seg F1(D) range", rng([seg(r, m, "F1_D") for r in ["sine_F1", "sine_F2", "sine_F3"] for m in ["dnn", "cnn", "combined"]]), [0.21, 0.29])
check("sine-F1F2 DNN seg/part UAR", [seg("sine_F1F2", "dnn", "UAR"), part("sine_F1F2", "dnn", "UAR")], [0.56, 0.58])
check("sine-F1F2F3 DNN seg/part UAR", [seg("sine_F1F2F3", "dnn", "UAR"), part("sine_F1F2F3", "dnn", "UAR")], [0.54, 0.57])
check("sine-F1F2F3 DNN seg F1(D)", seg("sine_F1F2F3", "dnn", "F1_D"), 0.30)
check("all main-paper seg UAR range", rng([seg(r, m, "UAR") for r in reps for m in ["dnn", "cnn", "combined"]]), [0.42, 0.56])
t1 = mp["table1"]
check("Table 1 raw LR speech / F1F2F3 (%)", [t1["speech"]["m_lr"], t1["sine_F1F2F3"]["m_lr"]], [2.72, 15.13], 0.01)
check("Table 1 unmatched range (%)", rng([t1[r][k] for r in reps[1:] for k in ("u_lr", "u_dnn")]), [31.6, 50.1], 0.06)
check("GE2E std-LR EER speech/F1F2F3/F1 (%)", [spk["ge2e|dep-layer"][r]["matched_EER"] for r in ["speech", "sine_F1F2F3", "sine_F1"]], [0.58, 9.48, 21.04], 0.01)
# WER
check("Kaldi WER speech", wer["kaldi_aspire"]["speech"]["WER"], 21.09, 0.01)
check("Kaldi WER sine range", rng([wer["kaldi_aspire"][r]["WER"] for r in reps[1:]]), [98.35, 100.0], 0.01)
check("Whisper WER speech / F1F2F3", [wer["whisper_small"]["speech"]["WER"], wer["whisper_small"]["sine_F1F2F3"]["WER"]], [11.93, 88.48], 0.01)
# FVTC
m = lambda d, f, part, k: float(np.mean([r[part][k] for r in d[f]]))
check("FVTC dev F1(D) mean (fmt,scf,mfcc,dmfcc)", [m(fv, f, "dev", "F1_D") for f in fv], [0.44, 0.43, 0.34, 0.37])
check("FVTC dev UAR range", rng([m(fv, f, "dev", "UAR") for f in fv]), [0.50, 0.53])
check("FVTC test UAR range", rng([m(fv, f, "test", "UAR") for f in fv]), [0.47, 0.50])
check("FVTC UAR-selected test UAR range", rng([m(fvu, f, "test", "UAR") for f in fvu]), [0.48, 0.50])
check("FVTC UAR-selected test AUC range", rng([m(fvu, f, "test", "AUC") for f in fvu]), [0.44, 0.49])
b = {f: max(grid[f], key=lambda r: (r["dev"]["F1_D"], r["dev"]["Acc"])) for f in grid}
check("grid best dev F1(D) range", rng([b[f]["dev"]["F1_D"] for f in b]), [0.52, 0.63], 0.01)
check("grid SCF best dev F1(D)/Acc/test F1(D)", [b["scf"]["dev"]["F1_D"], b["scf"]["dev"]["Acc"], b["scf"]["test"]["F1_D"]], [0.632, 0.80, 0.214])
check("FVTC run count", sum(len(J(Path(p).relative_to(R))) for p in glob.glob(str(R / "fvtc_cnn/metrics/*.json"))), 816, 0)
# SSL
check("WavLM MLP seg UAR/AUC, part UAR/F1D", [T(clf["wavlm"], "MLP", "test_segment"), T(clf["wavlm"], "MLP", "test_segment", "AUC"),
                                            T(clf["wavlm"], "MLP", "test_participant"), T(clf["wavlm"], "MLP", "test_participant", "F1_D")], [0.550, 0.554, 0.569, 0.389], 0.002)
check("dev-selected test seg UAR (wavlm, whisper, hubert, xlsr, parakeet, wav2vec2)",
      [T(clf[x], best(clf[x]), "test_segment") for x in ["wavlm", "whisper", "hubert", "xlsr", "parakeet", "wav2vec2"]],
      [0.543, 0.536, 0.532, 0.516, 0.509, 0.485], 0.002)
check("GE2E test seg UAR range (4 classifiers)", rng([T(clf["ge2e"], c, "test_segment") for c in clf["ge2e"]["classifiers"]]), [0.428, 0.467], 0.002)
check("selected layers", [clf[x]["best_layer"] for x in SSL], [12, 10, 10, 23, 10, 22], 0)
la = [a["dev_UAR"] for x in SSL for a in clf[x]["aggregation"] if a["layer_avg"]]
check("all-layer-average dev UAR range", rng(la), [0.40, 0.46], 0.006)
check("fine-tuned WavLM test seg UAR", ft["test"]["segment"]["UAR"], 0.44)
check("SSL sine-F1F2F3 dev-selected test seg UAR range", rng([T(clfs[x], best(clfs[x]), "test_segment") for x in SSL + ["ge2e"]]), [0.47, 0.50])
check("Whisper MLP sine-F1F2F3 seg/part, LR seg", [T(clfs["whisper"], "MLP", "test_segment"), T(clfs["whisper"], "MLP", "test_participant"),
                                                  T(clfs["whisper"], "LR", "test_segment")], [0.556, 0.610, 0.488], 0.002)
# fusion
pw = [v["test_segment"]["UAR"] for v in fus["pairwise"].values()] + [v["summary"]["test_segment"]["UAR"]["mean"] for v in fus["all"].values()]
check("feature-level fusion test UAR range", rng(pw), [0.47, 0.536])
dk = ["mean_all", "weighted_devUAR", "mean_top3_dev", "majority_vote"]
check("decision-level seg UAR range, max part UAR", [min(fus["decision"][k]["test_segment"]["UAR"] for k in dk), max(fus["decision"][k]["test_segment"]["UAR"] for k in dk),
                                                     max(fus["decision"][k]["test_participant"]["UAR"] for k in dk)], [0.52, 0.53, 0.59])
# gender
check("gender probe range (SSL+GE2E)", rng([gen[x]["gender_probe_test_acc"] for x in SSL + ["ge2e"]]), [0.81, 0.99])
check("men UAR range (pooled)", rng([gen[x]["pooled"]["test_UAR_gender1"] for x in SSL + ["ge2e"]]), [0.41, 0.46])
# privacy EER
dep = lambda x, r, k="matched_EER": spk[f"{x}|dep-layer"].get(r, {}).get(k)
ssl_keys = [k for k in spk if k != "protocol" and not k.startswith("ge2e")]
f3 = [v["sine_F1F2F3"]["matched_EER"] for k, v in spk.items() if k in ssl_keys and not k.startswith("parakeet|dep")]
check("SSL sine-F1F2F3 matched EER range (excl. Parakeet sel. layer)", rng(f3), [4.5, 11.0], 0.05)
check("SSL sine-F1F2F3 top-1 range (excl. Parakeet sel. layer)", rng([spk[k]["sine_F1F2F3"]["matched_top1"] * 100 for k in ssl_keys if not k.startswith("parakeet|dep")]), [40, 71], 0.6)
check("Parakeet sel. layer: speech EER, F1F2F3 EER/top1", [dep("parakeet", "speech"), dep("parakeet", "sine_F1F2F3"), 100 * dep("parakeet", "sine_F1F2F3", "matched_top1")], [12.1, 21.0, 17], 0.6)
check("other models speech EER range (dep layer)", rng([dep(x, "speech") for x in ["ge2e"] + SSL[:-1]]), [0.6, 2.9], 0.05)
um = [v[r]["unmatched_EER"] for k, v in spk.items() if k != "protocol" for r in reps[1:] if r in v]
check("unmatched EER range, all sine", rng(um), [36, 51], 0.7)
check("unmatched EER range, sine-F1F2F3", rng([v["sine_F1F2F3"]["unmatched_EER"] for k, v in spk.items() if k != "protocol"]), [36, 48], 0.4)
check("sine-F1F2 matched EER range (excl. Parakeet sel.)", rng([v["sine_F1F2"]["matched_EER"] for k, v in spk.items() if k != "protocol" and k != "parakeet|dep-layer"]), [7, 15], 0.3)
# embedding analysis
check("SSL anisotropy range", rng([ea[x]["anisotropy_raw_cos"] for x in SSL]), [0.74, 0.99])
check("SSL PCA-90 dims range", rng([ea[x]["pca_dims_90pct"] for x in SSL]), [51, 293], 0)
check("same-speaker cosine range", rng([ea[x]["segment_cos_intra_speaker"] for x in ea]), [0.085, 0.594], 0.006)
# ---------------- Stage 1 (Harvest voicing, tuned speaker ID) — results/harvest/metrics/speaker_id.json
import csv as _csv  # noqa: E402
s1 = {(r["rep"], r["cond"], r["clf"]): r for r in _csv.DictReader(open(R / "harvest" / "stage1_speaker_table.csv"))} \
    if (R / "harvest" / "stage1_speaker_table.csv").exists() else None
if s1 is not None:
    def s1v(rep, cond, clf, col):
        return float(str(s1[(rep, cond, clf)][col]).split()[0])
    sine = reps[1:]
    d_base = np.mean([s1v(r, "matched", c, "hb") - s1v(r, "matched", c, "pb") for r in sine for c in ["LR", "DNN"]])
    d_tun = np.mean([s1v(r, "matched", c, "ht") - s1v(r, "matched", c, "pt") for r in sine for c in ["LR", "DNN"]])
    check("Stage 1: mean matched EER Harvest - pYIN (baseline, tuned), pp", [d_base, d_tun], [-1.00, -0.89], 0.01)
    check("Stage 1: sine-F1F2F3 matched LR EER pYIN/Harvest tuned", [s1v("sine_F1F2F3", "matched", "LR", "pt"),
                                                                     s1v("sine_F1F2F3", "matched", "LR", "ht")], [8.46, 7.65], 0.006)
else:
    print("FAIL Stage 1 table results/harvest/stage1_speaker_table.csv missing"); fail += 1

# ---------------- Stage 2 (dev-set search, pYIN vs Harvest) — results/stage2_depression/{final,runs}
S2 = R / "stage2_depression"
s2f = [json.load(open(f)) for f in sorted(glob.glob(str(S2 / "final" / "*.json")))]
check("Stage 2: number of final cells", len(s2f), 36, 0)
check("Stage 2: selected with class weights / with lr 1e-5", [sum(f["selected"]["class_weights"] for f in s2f),
                                                            sum(f["selected"]["lr"] == 1e-5 for f in s2f)], [36, 32], 0)
check("Stage 2: selected dev F1-D range", rng([f["selected"]["dev_F1_D"] for f in s2f]), [0.507, 0.550], 0.0015)
_d = json.load(open(S2 / "runs" / f"pyin_speech_cnn_lr1e-05_cw1_s42.json"))["dev_pred"]
_prev = float(np.mean(_d["y"]))
check("Stage 2: dev depressed-segment share, always-D dev F1-D", [_prev, 2 * _prev / (1 + _prev)], [0.407, 0.579], 0.0015)
_runs = []
for f in s2f:
    sel = f["selected"]
    for x in f["runs"]:
        nm = f"{f['pipeline']}_{f['rep']}_{f['model']}_lr{sel['lr']:g}_cw{int(sel['class_weights'])}_s{x['seed']}"
        _runs.append(json.load(open(S2 / "runs" / f"{nm}.json")))
check("Stage 2: final runs, best epoch 1, all test segments depressed",
      [len(_runs), sum(r["best_epoch"] == 1 for r in _runs), sum(r["test"]["frac_pred_depressed_segment"] >= 0.999 for r in _runs),
       sum(r["best_epoch"] == 1 and r["test"]["frac_pred_depressed_segment"] >= 0.999 for r in _runs)], [180, 87, 50, 49], 0)
_nd = [r["test"]["segment"]["UAR"] for r in _runs if r["test"]["frac_pred_depressed_segment"] < 0.95]
check("Stage 2: non-degenerate runs n, mean UAR, range", [len(_nd), np.mean(_nd), min(_nd), max(_nd)], [123, 0.487, 0.416, 0.535], 0.0015)
cellm = lambda lv, k: {(f["pipeline"], f["rep"], f["model"]): np.mean([x["test"][lv][k] for x in f["runs"]]) for f in s2f}
su, sf = cellm("segment", "UAR"), cellm("segment", "F1_D")
pu, pf = cellm("participant_vote", "UAR"), cellm("participant_vote", "F1_D")
check("Stage 2: test seg UAR range, cells > 0.5", [*rng(list(su.values())), sum(v > 0.5 for v in su.values())], [0.449, 0.512, 16], 0.0015)
check("Stage 2: test seg F1-D range", rng(list(sf.values())), [0.324, 0.396], 0.0015)
check("Stage 2: test part UAR range, part F1-D range", [*rng(list(pu.values())), *rng(list(pf.values()))], [0.444, 0.529, 0.332, 0.447], 0.0015)
_ty = np.array(_runs[0]["test_pred"]["y"]); _tp = np.unique(_runs[0]["test_pred"]["pid"])
_typ = np.array([_ty[np.array(_runs[0]["test_pred"]["pid"]) == q][0] for q in _tp])
_aD = lambda y: 2 * y.mean() / (1 + y.mean())
check("Stage 2: always-depressed test F1-D seg / part", [_aD(_ty), _aD(_typ)], [0.412, 0.459], 0.0015)
check("Stage 2: every cell below always-D F1-D (seg, part)", [sum(v < _aD(_ty) for v in sf.values()), sum(v < _aD(_typ) for v in pf.values())], [36, 36], 0)
_dv = np.array(_d["y"]); _dp = np.array(_d["pid"])
check("Stage 2: dev / test depressed participants", [sum(_dv[_dp == q][0] for q in np.unique(_dp)), int(_typ.sum())], [12, 14], 0)
dH = lambda d: np.mean([d[("harvest", r, m)] - d[("pyin", r, m)] for r in reps for m in ["dnn", "cnn", "combined"]])
check("Stage 2: Harvest - pYIN mean seg UAR, seg F1-D, part UAR", [dH(su), dH(sf), dH(pu)], [-0.001, -0.002, 0.001], 0.0015)
_sp = [[x["test"]["segment"][k] for x in f["runs"] for k in ("F1_D", "UAR")] for f in s2f if f["rep"] == "speech" and f["model"] == "dnn"]
check("Stage 2: speech DNN identical across pipelines (max abs diff)", np.max(np.abs(np.subtract(*_sp))), 0.0, 0)
bl = lambda r, m, k: seg(r, m, k)
check("Stage 2 vs baseline: DNN speech F1-D/UAR, DNN sine_F1F2 F1-D/UAR (baseline)",
      [bl("speech", "dnn", "F1_D"), bl("speech", "dnn", "UAR"), bl("sine_F1F2", "dnn", "F1_D"), bl("sine_F1F2", "dnn", "UAR")],
      [0.178, 0.428, 0.327, 0.559], 0.0015)
check("Stage 2 vs baseline: same cells, pYIN-tuned", [sf[("pyin", "speech", "dnn")], su[("pyin", "speech", "dnn")],
                                                     sf[("pyin", "sine_F1F2", "dnn")], su[("pyin", "sine_F1F2", "dnn")]],
      [0.365, 0.484, 0.391, 0.510], 0.0015)
for vf in ["verification_search_pyin.json", "verification_search_harvest.json", "verification_final_pyin_harvest.json"]:
    v = json.load(open(S2 / vf))
    check(f"Stage 2: {vf} passed with 0 errors", [int(v["passed"]), v["n_errors"]], [1, 0], 0)

# ---------------- Stage 2b (re-selection by dev UAR) — results/stage2_uar_selection
S2B = R / "stage2_uar_selection"
b_f = {(d["pipeline"], d["rep"], d["model"]): d for d in (json.load(open(x)) for x in sorted(glob.glob(str(S2B / "final" / "*.json"))))}
b_runs = []
for (p_, r_, m_), d in b_f.items():
    for x in d["runs"]:
        b_runs.append(json.load(open(S2B / "runs" / f"{p_}_{r_}_{m_}_lr{d['selected']['lr']:g}_cw{int(d['selected']['class_weights'])}_s{x['seed']}.json")))
s2_sel = {(f["pipeline"], f["rep"], f["model"]): (f["selected"]["lr"], f["selected"]["class_weights"]) for f in s2f}
check("Stage 2b: cells, changed cells, final runs", [len(b_f), sum((d["selected"]["lr"], d["selected"]["class_weights"]) != s2_sel[k] for k, d in b_f.items()),
                                                     len(b_runs)], [36, 22, 180], 0)
_src = [x["source"].split()[0] for x in b_runs]
check("Stage 2b: copied / test-evaluated / trained", [_src.count("copied"), _src.count("search"), _src.count("trained")], [70, 44, 66], 0)
check("Stage 2b: selected dev UAR range", rng([d["selected"]["dev_UAR"] for d in b_f.values()]), [0.483, 0.530], 0.0015)
check("Stage 2b: all-depressed runs, epoch-1 runs", [sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in b_runs),
                                                     sum(x["best_epoch"] == 1 for x in b_runs)], [32, 47], 0)
bm = lambda lv, k: {c: np.mean([x["test"][lv][k] for x in d["runs"]]) for c, d in b_f.items()}
bsu, bpu, bsf, bpf = bm("segment", "UAR"), bm("participant_vote", "UAR"), bm("segment", "F1_D"), bm("participant_vote", "F1_D")
check("Stage 2b: test seg UAR range, cells > 0.5", [*rng(list(bsu.values())), sum(v > 0.5 for v in bsu.values())], [0.449, 0.522, 14], 0.0015)
check("Stage 2b: test part UAR range", rng(list(bpu.values())), [0.366, 0.536], 0.0015)
check("Stage 2b: best cell seg UAR (pyin sine_F1F2 combined)", [bsu[("pyin", "sine_F1F2", "combined")], float(max(bsu.values()))], [0.522, 0.522], 0.0015)
check("Stage 2b - Stage 2: mean seg UAR, part UAR, seg F1-D, part F1-D",
      [np.mean([bsu[c] - su[c] for c in bsu]), np.mean([bpu[c] - pu[c] for c in bpu]),
       np.mean([bsf[c] - sf[c] for c in bsf]), np.mean([bpf[c] - pf[c] for c in bpf])], [0.000, -0.003, -0.032, -0.066], 0.0015)
_bnd = [x["test"]["segment"]["UAR"] for x in b_runs if x["test"]["frac_pred_depressed_segment"] < 0.95]
check("Stage 2b: non-degenerate runs n, mean seg UAR", [len(_bnd), np.mean(_bnd)], [146, 0.489], 0.0015)
check("Stage 2b: Harvest - pYIN mean seg UAR", np.mean([bsu[("harvest", r, m)] - bsu[("pyin", r, m)] for r in reps for m in ["dnn", "cnn", "combined"]]), -0.002, 0.0015)
_c = list(b_f)
check("Stage 2b: corr(selected dev UAR, test seg UAR)", np.corrcoef([b_f[c]["selected"]["dev_UAR"] for c in _c], [bsu[c] for c in _c])[0, 1], 0.55, 0.006)
check("Stage 2b: verification passed, 0 errors", [int(json.load(open(S2B / "verification.json"))["passed"]), json.load(open(S2B / "verification.json"))["n_errors"]], [1, 0], 0)

# ---------------- Stage 3 (speaker-invariant training) — results/stage3_speaker_invariant
from scipy.stats import wilcoxon
S3 = R / "stage3_speaker_invariant"
s3f = {(d["rep"], d["model"], d["arm"]): d for d in (json.load(open(x)) for x in sorted(glob.glob(str(S3 / "final" / "*.json"))))}
s3c = sorted({(r_, m_) for r_, m_, _ in s3f})
s3r = {a: [x for (r_, m_, aa), d in s3f.items() if aa == a for x in d["runs"]] for a in ("base", "psn", "adv")}
check("Stage 3: cells x arms, final runs per arm", [len(s3c), len(s3f), *[len(v) for v in s3r.values()]], [18, 54, 90, 90, 90], 0)
_v3 = json.load(open(S3 / "verification.json"))
check("Stage 3: verification passed, runs, search, final, new, errors",
      [int(_v3["passed"]), _v3["runs_checked"], _v3["expected_search"], _v3["final_runs"], _v3["final_new"], _v3["n_errors"]],
      [1, 450, 288, 270, 162, 0], 0)
check("Stage 3: search run files on disk", len(glob.glob(str(S3 / "runs" / "*.json"))), 450, 0)
cm3 = lambda a, lv, k: {c: float(np.mean([x["test"][lv][k] for x in s3f[(*c, a)]["runs"]])) for c in s3c}
su3 = {a: cm3(a, "segment", "UAR") for a in s3r}
pu3 = {a: cm3(a, "participant_vote", "UAR") for a in s3r}
pf3 = {a: cm3(a, "participant_vote", "F1_D") for a in s3r}
check("Stage 3: mean seg UAR base/psn/adv", [np.mean(list(su3[a].values())) for a in s3r], [0.485, 0.496, 0.500], 0.0015)
check("Stage 3: seg UAR ranges base/psn/adv", [*rng(list(su3["base"].values())), *rng(list(su3["psn"].values())), *rng(list(su3["adv"].values()))],
      [0.420, 0.542, 0.482, 0.515, 0.449, 0.537], 0.0015)
check("Stage 3: cells > 0.5 (seg) base/psn/adv", [sum(v > 0.5 for v in su3[a].values()) for a in s3r], [7, 5, 10], 0)
check("Stage 3: mean part UAR base/psn/adv", [np.mean(list(pu3[a].values())) for a in s3r], [0.483, 0.506, 0.497], 0.0015)
for a, st in (("psn", [0.011, 8, 0.55]), ("adv", [0.014, 11, 0.15])):
    _d = [su3[a][c] - su3["base"][c] for c in s3c]
    check(f"Stage 3: {a} - base seg UAR: mean delta, cells better, Wilcoxon p", [np.mean(_d), sum(x > 0 for x in _d), wilcoxon(_d).pvalue], st, 0.006)
check("Stage 3: mean part F1-D base/psn, Wilcoxon p psn-base", [np.mean(list(pf3["base"].values())), np.mean(list(pf3["psn"].values())),
      wilcoxon([pf3["psn"][c] - pf3["base"][c] for c in s3c]).pvalue], [0.248, 0.123, 0.0001], 0.0015)
check("Stage 3: all-depressed / all-control runs base, psn, adv",
      [sum(x["test"]["frac_pred_depressed_segment"] >= 0.999 for x in s3r[a]) for a in s3r] +
      [sum(x["test"]["frac_pred_depressed_segment"] <= 0.001 for x in s3r[a]) for a in s3r], [0, 0, 1, 0, 0, 1], 0)
check("Stage 3: min best epoch (>= 20), mean best epoch base/psn/adv",
      [min(x["best_epoch"] for a in s3r for x in s3r[a]), *[np.mean([x["best_epoch"] for x in s3r[a]]) for a in s3r]], [20, 55.3, 46.9, 54.8], 0.06)
check("Stage 3: best cells base dnn sine_F1F2, adv combined sine_F1F2",
      [su3["base"][("sine_F1F2", "dnn")], su3["adv"][("sine_F1F2", "combined")], max(su3["base"].values()), max(su3["adv"].values())],
      [0.542, 0.537, 0.542, 0.537], 0.0015)
check("Stage 3: selected dev UAR range adv, psn", [*rng([s3f[(*c, "adv")]["selected"]["dev_UAR"] for c in s3c]),
                                                  *rng([s3f[(*c, "psn")]["selected"]["dev_UAR"] for c in s3c])], [0.500, 0.554, 0.490, 0.518], 0.0015)
pr3 = {a: {c: float(np.mean([x["dev_speaker_probe"]["acc"] for x in s3f[(*c, a)]["runs"]])) for c in s3c} for a in s3r}
check("Stage 3: mean dev probe base/psn/adv (all runs)", [np.mean([x["dev_speaker_probe"]["acc"] for x in s3r[a]]) for a in s3r], [0.226, 0.052, 0.224], 0.0015)
check("Stage 3: probe dnn speech base/psn/adv", [pr3[a][("speech", "dnn")] for a in s3r], [0.484, 0.061, 0.839], 0.0015)
check("Stage 3: cells with adv probe > base probe; cells with psn probe < base", [sum(pr3["adv"][c] > pr3["base"][c] for c in s3c),
                                                                                 sum(pr3["psn"][c] < pr3["base"][c] for c in s3c)], [5, 17], 0)
_ap = [(x["dev_speaker_probe"]["acc"], x["test"]["segment"]["UAR"]) for a in s3r for x in s3r[a]]
check("Stage 3: corr(probe, test seg UAR) over 270 runs", [len(_ap), np.corrcoef(*zip(*_ap))[0, 1]], [270, -0.18], 0.006)
_ip = json.load(open(S3 / "input_probe.json"))
check("Stage 3: input probe speech d-vector raw/psn; mean d-vector raw/psn; mean FVTC raw/psn",
      [_ip["speech|raw"]["dvector"], _ip["speech|psn"]["dvector"], np.mean([_ip[f"{r}|raw"]["dvector"] for r in reps]),
       np.mean([_ip[f"{r}|psn"]["dvector"] for r in reps]), np.mean([_ip[f"{r}|raw"]["fvtc"] for r in reps]),
       np.mean([_ip[f"{r}|psn"]["fvtc"] for r in reps])], [0.994, 0.070, 0.489, 0.111, 0.121, 0.002], 0.0015)
_adv_acc = [json.load(open(S3 / "runs" / f"pyin_{d['rep']}_{d['model']}_adv_lr{d['selected']['lr']:g}_lam{d['selected']['adv_lambda']:g}_s{x['seed']}.json"))
            for d in (s3f[(*c, "adv")] for c in s3c) for x in d["runs"]]
check("Stage 3: adversary train speaker acc at checkpoint (mean of 90)", np.mean([x["history"][x["best_epoch"] - 1]["train_spk_acc_running"] for x in _adv_acc]), 0.040, 0.0015)
check("Stage 3: Stage 2b pYIN reference mean seg UAR", np.mean([bsu[("pyin", r_, m_)] for r_ in reps for m_ in ["dnn", "cnn", "combined"]]), 0.492, 0.0015)

_low = [c for c in s3c if su3["base"][c] < 0.46]
check("Stage 3: control cells < 0.46; mean delta psn / adv in the other cells",
      [len(_low), *[np.mean([su3[a][c] - su3["base"][c] for c in s3c if c not in _low]) for a in ("psn", "adv")]], [5, -0.006, -0.002], 0.0015)
check("Stage 3: share of the summed psn / adv gain from the 5 low cells >= 1",
      [int(sum(su3[a][c] - su3["base"][c] for c in _low) >= sum(su3[a][c] - su3["base"][c] for c in s3c)) for a in ("psn", "adv")], [1, 1], 0)

print(f"\n{ok} OK, {fail} FAIL")
