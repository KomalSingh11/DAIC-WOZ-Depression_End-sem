"""Tables and figures for the SSL comparison, fine-tuning and fusion (speech).

    python experiments/ssl/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.common.data import RESULTS, segment_table
from experiments.common.viz import PAL, TEXT2, grouped_bars, loss_comparison, plt, roc_pr, save, training_curves

OUT = RESULTS / "ssl"
FIG = OUT / "figures"
MODELS = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet", "ge2e"]
NAMES = {"ge2e": "GE2E d-vector (ref.)", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLSR",
         "whisper": "Whisper", "parakeet": "Parakeet"}
CLFS = ["LR", "SVM", "RF", "MLP"]


def f(s, k):
    v = s.get(k)
    return f"{v['mean']:.3f}" + (f"±{v['std']:.3f}" if v["n"] > 1 and v["std"] > 0 else "") if v else "–"


def load(m, rep="speech"):
    p = OUT / "metrics" / f"clf_{m}_{rep}.json"
    return json.load(open(p)) if p.exists() else None


def main():
    L = ["# SSL embeddings — depression detection on DAIC-WOZ (speech)", "",
         "All numbers on the TEST partition unless marked dev; layer, pooling, normalisation and hyperparameters chosen on dev. "
         "RF and MLP: mean ± std over 5 seeds. Participant level = mean segment probability ≥ 0.5.", ""]
    meta = json.load(open(OUT / "embeddings" / "extraction_meta.json"))
    R = {m: load(m) for m in MODELS}
    R = {m: r for m, r in R.items() if r}
    # selection summary
    L += ["## Representation selected on dev", "", "| Model | checkpoint | hidden states × dim | selected layer | pooling | normalisation | feature dim | dev UAR (probe) |",
          "|---|---|---|---|---|---|---|---|"]
    for m, r in R.items():
        s = r["selected"]
        ck = meta.get(m, {}).get("checkpoint", "Resemblyzer VoiceEncoder")
        L.append(f"| {NAMES[m]} | {ck} | {r['n_layers']} × {r['dim']} | {s['features']} | {s['pooling']} | {s['norm']} | {s['dim']} | {s['dev_UAR']:.3f} |")
    # consolidated table (user's format)
    for lvl, title in [("test_segment", "segment level"), ("test_participant", "participant level")]:
        L += ["", f"## Consolidated comparison — TEST, {title}", "",
              "| Model | Embedding dim | Classifier | Accuracy | Precision (D) | Recall (D) | F1 (Depression) | UAR | AUC | dev UAR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in R.items():
            for c in CLFS:
                if c not in r["classifiers"]:
                    continue
                s = r["classifiers"][c]["summary"][lvl]; d = r["classifiers"][c]["summary"]["dev_segment"]
                L.append(f"| {NAMES[m]} | {r['selected']['dim']} | {c} ({r['classifiers'][c]['best_hp']}) | {f(s,'Acc')} | {f(s,'Prec_D')} | "
                         f"{f(s,'Rec_D')} | {f(s,'F1_D')} | {f(s,'UAR')} | {f(s,'AUC')} | {d['UAR']['mean']:.3f} |")
        fz = RESULTS / "fusion" / "metrics" / "fusion_results.json"
        if fz.exists():
            F = json.load(open(fz))
            best_all = max(F["all"].items(), key=lambda kv: kv[1]["summary"]["dev_segment"]["UAR"]["mean"])
            s = best_all[1]["summary"][lvl]
            L.append(f"| Fused embeddings (all 6, feature-level, best on dev: {best_all[0].replace('|', ' / ')}) | {best_all[1]['dim']} | "
                     f"{best_all[0].split('|')[0]} | {f(s,'Acc')} | {f(s,'Prec_D')} | {f(s,'Rec_D')} | {f(s,'F1_D')} | {f(s,'UAR')} | {f(s,'AUC')} | "
                     f"{best_all[1]['summary']['dev_segment']['UAR']['mean']:.3f} |")
            dk = max([k for k in F["decision"] if "test_segment" in F["decision"][k]],
                     key=lambda k: F["decision"][k]["dev_segment"]["UAR"])
            s = F["decision"][dk][lvl]
            g = lambda k: f"{s[k]:.3f}" if k in s else "–"
            L.append(f"| Fused embeddings (decision-level, best on dev: {dk}) | – | per-model best | {g('Acc')} | {g('Prec_D')} | {g('Rec_D')} | "
                     f"{g('F1_D')} | {g('UAR')} | {g('AUC')} | {F['decision'][dk]['dev_segment']['UAR']:.3f} |")
    # trivial references
    df = segment_table(); yt = df.label.values[df.split.values == "test"]
    L += ["", f"Reference (TEST): all-control accuracy = {(yt == 0).mean():.3f} (segments), UAR = 0.500; "
              f"all-depressed F1(D) = {2*yt.mean()/(1+yt.mean()):.3f}.", ""]

    # figures ---------------------------------------------------------------
    # layer-wise probe
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, m in enumerate([m for m in R if m != "ge2e"]):
        p = R[m]["layer_probe"]; n = len(p)
        ax.plot(np.arange(n) / (n - 1), [x["dev_UAR"] for x in p], marker="o", ms=3, color=PAL[i], label=NAMES[m])
    ax.axhline(0.5, color=TEXT2, ls=":", lw=1)
    ax.set_xlabel("relative layer depth (0 = front end, 1 = last layer)"); ax.set_ylabel("dev UAR (logistic probe)")
    ax.set_title("Layer-wise depression probe (dev, segment level)"); ax.legend(fontsize=8, ncol=2)
    save(fig, FIG / "layer_probe")
    # classifier bars (UAR and F1D), segment & participant
    ms = list(R)
    for lvl, nm in [("test_segment", "segment"), ("test_participant", "participant")]:
        for k, lab in [("UAR", "UAR"), ("F1_D", "F1 (depressed)")]:
            ser = {c: [R[m]["classifiers"][c]["summary"][lvl][k]["mean"] if c in R[m]["classifiers"] else np.nan for m in ms] for c in CLFS}
            err = {c: [R[m]["classifiers"][c]["summary"][lvl][k]["std"] if c in R[m]["classifiers"] else 0 for m in ms] for c in CLFS}
            grouped_bars([NAMES[m] for m in ms], ser, FIG / f"bars_{k}_{nm}", f"Depression detection on TEST ({nm} level): {lab}", lab,
                         errors=err, ref=0.5 if k == "UAR" else None, ref_label="chance", ylim=(0, 0.8), figsize=(12, 4.2))
    # ROC/PR: best-dev classifier per model
    preds = {}
    yte = df.label.values[df.split.values == "test"]
    for m in ms:
        c = max(R[m]["classifiers"], key=lambda c: R[m]["classifiers"][c]["summary"]["dev_segment"]["UAR"]["mean"])
        p = np.load(OUT / "preds" / f"{m}_speech.npz")[f"{c}_test"]
        preds[f"{NAMES[m]} ({c})"] = (yte, p)
    roc_pr(preds, FIG / "roc_pr_best_per_model", "TEST segments: classifier chosen on dev for each embedding")
    # MLP curves
    for m in ms:
        h = OUT / "logs" / f"mlp_history_{m}_speech.json"
        if h.exists():
            H = json.load(open(h))
            training_curves(H, FIG / "curves" / f"mlp_{m}", f"MLP on {NAMES[m]} embeddings (depression, dev = validation)")
            loss_comparison(H, FIG / "curves" / f"loss_mlp_{m}", f"MLP on {NAMES[m]}: train vs validation loss")
    # validation (hyperparameter) curves for classical models
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c in zip(axes, ["LR", "SVM", "RF"]):
        for i, m in enumerate(ms):
            g = R[m]["classifiers"].get(c, {}).get("grid")
            if g:
                ax.plot(range(len(g)), [x["dev"]["UAR"] for x in g], marker="o", ms=4, color=PAL[i], label=NAMES[m])
                ax.set_xticks(range(len(g)), [x["hp"] for x in g], rotation=30, fontsize=7)
        ax.axhline(0.5, color=TEXT2, ls=":", lw=1)
        ax.set_title(f"{c}: dev UAR across the hyperparameter grid"); ax.set_ylabel("dev UAR")
        ax.set_xlabel({"LR": "C", "SVM": "C", "RF": "(max depth, max features)"}[c])
    axes[0].legend(fontsize=7)
    save(fig, FIG / "validation_curves_classical")
    # compute cost
    mm = [m for m in ms if m in meta]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    a.bar([NAMES[m] for m in mm], [meta[m]["seconds_speech"] / 60 for m in mm], color=PAL[0])
    a.set_ylabel("minutes for 13 364 segments (18.6 h audio)"); a.set_title("Embedding extraction time (RTX 4060, shared)")
    b.bar([NAMES[m] for m in mm], [meta[m]["peak_gpu_GB"] for m in mm], color=PAL[1])
    b.set_ylabel("peak GPU memory (GB)"); b.set_title("Peak GPU memory during extraction")
    for ax in (a, b):
        ax.tick_params(axis="x", rotation=30); ax.grid(axis="x", visible=False)
    save(fig, FIG / "compute_cost")
    L += ["## Compute cost of frozen extraction", "", "| Model | params (M) | minutes (13 364 × 5 s) | peak GPU (GB) | note |", "|---|---|---|---|---|"]
    for m in mm:
        L.append(f"| {NAMES[m]} | {meta[m]['params_M']} | {meta[m]['seconds_speech']/60:.1f} | {meta[m]['peak_gpu_GB']} | {meta[m]['pooling']} |")
    L.append("Timings were measured while other jobs shared the CPU/GPU; they are indicative only.")
    # aggregation table
    L += ["", "## Aggregation / normalisation comparison (dev UAR, logistic probe at the selected layer)", "",
          "| Model | " + " | ".join(["layer mean z", "layer mean l2+z", "layer mean+std z", "layer mean+std l2+z",
                                       "avg mean z", "avg mean l2+z", "avg mean+std z", "avg mean+std l2+z"]) + " |", "|---|" + "---|" * 8]
    for m, r in R.items():
        d = {(x["layer_avg"], x["pooling"], x["norm"]): x["dev_UAR"] for x in r["aggregation"]}
        keys = [(la, p, n) for la in (False, True) for p in ("mean", "mean+std") for n in ("z", "l2+z")]
        L.append(f"| {NAMES[m]} | " + " | ".join(f"{d[k]:.3f}" if k in d else "–" for k in keys) + " |")
    # fine-tuning
    ft = sorted((OUT / "finetune").glob("*.json"))
    if ft:
        L += ["", "## Fine-tuning (separate experiment)", "", "| Model | seed | best epoch | dev macro-F1 | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) | minutes | peak GPU GB |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in ft:
            r = json.load(open(p))
            t, q = r["test"]["segment"], r["test"]["participant"]
            L.append(f"| {r['model']} | {r['seed']} | {r['best_epoch']} | {r['best_val']:.3f} | {t['UAR']:.3f} | {t['F1_D']:.3f} | {t['AUC']:.3f} | "
                     f"{q['UAR']:.3f} | {q['F1_D']:.3f} | {r['seconds']/60:.0f} | {r['peak_gpu_GB']:.1f} |")
            training_curves([r], FIG / "curves" / f"finetune_{p.stem}", f"Fine-tuning {r['checkpoint']} (seed {r['seed']}), depression")
            fig, ax = plt.subplots(figsize=(7, 3.5))
            sl = np.array(r["step_loss"]); w = 50
            ax.plot(sl, color=PAL[0], alpha=0.25, lw=0.6, label="per step")
            ax.plot(np.arange(w - 1, len(sl)), np.convolve(sl, np.ones(w) / w, "valid"), color=PAL[0], label=f"moving average ({w})")
            ax.set_yscale("log"); ax.set_xlabel("optimisation step"); ax.set_ylabel("class-weighted cross-entropy")
            ax.set_title(f"Fine-tuning {r['model']}: per-step training loss"); ax.legend(fontsize=8)
            save(fig, FIG / "curves" / f"finetune_steps_{p.stem}")
    # gender
    g = OUT / "metrics" / "gender_check.json"
    if g.exists():
        G = json.load(open(g))
        L += ["", "## Gender confound", "",
              f"Depression rate by gender (0 = female, 1 = male): train {G['gender_rates']['train']}, dev {G['gender_rates']['dev']}, test {G['gender_rates']['test']}.",
              f"Gender-only baseline (balanced LR on gender): test segment UAR {G['gender_only_baseline']['test_segment']['UAR']:.3f}.", "",
              "| Model | gender probe acc (test) | pooled z: UAR | UAR women | UAR men | per-gender z: UAR | UAR women | UAR men |", "|---|---|---|---|---|---|---|---|"]
        gm = [m for m in MODELS if m in G]
        for m in gm:
            x = G[m]
            L.append(f"| {NAMES[m]} | {x['gender_probe_test_acc']:.3f} | {x['pooled']['test_UAR']:.3f} | {x['pooled']['test_UAR_gender0']:.3f} | "
                     f"{x['pooled']['test_UAR_gender1']:.3f} | {x['per_gender_norm']['test_UAR']:.3f} | {x['per_gender_norm']['test_UAR_gender0']:.3f} | "
                     f"{x['per_gender_norm']['test_UAR_gender1']:.3f} |")
        grouped_bars([NAMES[m] for m in gm], {"women": [G[m]["pooled"]["test_UAR_gender0"] for m in gm],
                                              "men": [G[m]["pooled"]["test_UAR_gender1"] for m in gm]},
                     FIG / "gender_uar", "TEST UAR by gender (logistic regression, pooled normalisation)", "UAR", ref=0.5,
                     ref_label="chance", ylim=(0, 0.8))
    # fusion
    fz = RESULTS / "fusion" / "metrics" / "fusion_results.json"
    if fz.exists():
        F = json.load(open(fz))
        L += ["", "# Fusion", "", "## Single models (LR on PCA-64) vs pairwise concatenation (LR) — TEST segment UAR", ""]
        ssl = ["wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
        M = np.full((6, 6), np.nan)
        for i, a in enumerate(ssl):
            M[i, i] = F["single_LR"][f"{a}|pca64"]["test_segment"]["UAR"]
            for j, b in enumerate(ssl):
                k = f"{a}+{b}|pca64"
                if k in F["pairwise"]:
                    M[i, j] = M[j, i] = F["pairwise"][k]["test_segment"]["UAR"]
        L += ["| | " + " | ".join(NAMES[s] for s in ssl) + " |", "|---|" + "---|" * 6]
        for i, a in enumerate(ssl):
            L.append(f"| {NAMES[a]} | " + " | ".join(f"{M[i,j]:.3f}" for j in range(6)) + " |")
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(M, cmap="RdBu_r", vmin=0.4, vmax=0.6); ax.grid(False)
        ax.set_xticks(range(6), [NAMES[s] for s in ssl], rotation=40, ha="right"); ax.set_yticks(range(6), [NAMES[s] for s in ssl])
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, label="TEST segment UAR (0.5 = chance)")
        ax.set_title("Pairwise feature fusion (diagonal = single model), PCA-64 + LR")
        save(fig, FIG.parent.parent / "fusion" / "figures" / "pairwise_uar")
        L += ["", "## All-model fusion and decision-level fusion", "", "| Method | dim | dev UAR | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in F["all"].items():
            s = v["summary"]
            L.append(f"| feature-level {k.replace('|', ' / ')} | {v['dim']} | {s['dev_segment']['UAR']['mean']:.3f} | {f(s['test_segment'],'UAR')} | {f(s['test_segment'],'F1_D')} | "
                     f"{f(s['test_segment'],'AUC')} | {f(s['test_participant'],'UAR')} | {f(s['test_participant'],'F1_D')} |")
        for k, v in F["decision"].items():
            if "test_segment" not in v:
                continue
            t, q = v["test_segment"], v["test_participant"]
            L.append(f"| decision-level {k}{' ' + str(v.get('models', '')) if v.get('models') else ''} | – | {v['dev_segment']['UAR']:.3f} | {t['UAR']:.3f} | {t['F1_D']:.3f} | "
                     f"{t.get('AUC', float('nan')):.3f} | {q['UAR']:.3f} | {q['F1_D']:.3f} |")
        # individual vs fused chart
        names, vals = [], []
        for m in ssl:
            c = max(R[m]["classifiers"], key=lambda c: R[m]["classifiers"][c]["summary"]["dev_segment"]["UAR"]["mean"])
            names.append(f"{NAMES[m]}\n({c})"); vals.append(R[m]["classifiers"][c]["summary"]["test_segment"]["UAR"]["mean"])
        for k in ["LR|pca64", "SVM|raw", "MLP|raw"]:
            if k in F["all"]:
                names.append(f"all-6 concat\n{k}"); vals.append(F["all"][k]["summary"]["test_segment"]["UAR"]["mean"])
        for k in ["mean_all", "weighted_devUAR", "mean_top3_dev"]:
            names.append(f"decision\n{k}"); vals.append(F["decision"][k]["test_segment"]["UAR"])
        fig, ax = plt.subplots(figsize=(13, 4.2))
        ax.bar(range(len(vals)), vals, color=[PAL[0]] * 6 + [PAL[1]] * (len(vals) - 6))
        ax.axhline(0.5, color=TEXT2, ls=":", lw=1, label="chance")
        ax.set_xticks(range(len(vals)), names, fontsize=7); ax.set_ylim(0.4, 0.6); ax.set_ylabel("TEST segment UAR")
        ax.set_title("Individual embeddings (classifier chosen on dev, blue) vs fused representations (orange)")
        ax.grid(axis="x", visible=False); ax.legend()
        save(fig, FIG.parent.parent / "fusion" / "figures" / "individual_vs_fused")
    (OUT / "metrics" / "tables.md").write_text("\n".join(L))
    print("\n".join(L))
    # embedding-analysis table (from analyze_embeddings.py)
    ea = OUT / "metrics" / "embedding_analysis.json"
    if ea.exists():
        d = json.load(open(ea))
        T = ["| Embedding | layer | dim | raw mean ± std | mean raw cosine (anisotropy) | PCA dims 90 % / 99 % | same-speaker cos | "
             "diff-speaker cos | silhouette speaker | silhouette label | dep–dep / ctl–ctl / dep–ctl cos (participant means) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, s in d["models"].items():
            T.append(f"| {s['name']} | {s['layer']} | {s['dim']} | {s['raw_mean']:.3f} ± {s['raw_std']:.3f} | {s['anisotropy_raw_cos']:.3f} | "
                     f"{s['pca_dims_90pct']} / {s['pca_dims_99pct']} | {s['segment_cos_intra_speaker']:.3f} | {s['segment_cos_inter_speaker']:.3f} | "
                     f"{s['silhouette_speaker_segments']:.3f} | {s['silhouette_label_participants']:.3f} | {s['participant_cos_dep_dep']:.3f} / "
                     f"{s['participant_cos_ctl_ctl']:.3f} / {s['participant_cos_dep_ctl']:.3f} |")
        T += ["", "Speakers used for the speaker statistics: " + ", ".join(map(str, d["speakers_used"])) +
              " (4 depressed, 4 control, training partition). Cosine values are computed after train-set standardisation."]
        (OUT / "metrics" / "embedding_table.md").write_text("\n".join(T))


if __name__ == "__main__":
    main()
