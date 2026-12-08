"""Comparative analysis of the embedding spaces (speech): dimensionality, distributions, cosine similarity,
intra/inter-class and intra/inter-speaker similarity, PCA / t-SNE / UMAP, separability, cross-model CKA.

Every model is analysed at the layer selected on dev by experiments/ssl/classify.py (raw mean-pooled vectors,
standardised with training-set statistics where stated). Resemblyzer GE2E d-vectors (main paper) are included.

    python experiments/ssl/analyze_embeddings.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import kurtosis
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, normalize

from experiments.common.data import RESULTS, segment_table
from experiments.common.viz import PAL, TEXT2, plt, save
from experiments.ssl.classify import load_emb

MODELS = ["ge2e", "wav2vec2", "hubert", "wavlm", "xlsr", "whisper", "parakeet"]
NAMES = {"ge2e": "GE2E d-vector", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM", "xlsr": "XLSR",
         "whisper": "Whisper", "parakeet": "Parakeet"}
OUT = RESULTS / "ssl"
FIG = OUT / "figures" / "embedding_analysis"


def best_layer(model, rep="speech"):
    if model == "ge2e":
        return 0
    return json.load(open(OUT / "metrics" / f"clf_{model}_{rep}.json"))["best_layer"]


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def cos_stats(Z, groups):
    """Mean cosine similarity within the same group vs between groups (Z rows L2-normalised)."""
    C = Z @ Z.T
    same = groups[:, None] == groups[None, :]
    iu = np.triu_indices(len(Z), 1)
    s, c = same[iu], C[iu]
    return float(c[s].mean()), float(c[~s].mean())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = segment_table()
    tr = df.split.values == "train"
    y, pid = df.label.values, df.pid.values
    rng = np.random.default_rng(0)
    # speaker subset for speaker-similarity / speaker-coloured plots: 8 training speakers, 4 dep + 4 ctrl
    tr_p = df[tr].groupby("pid").label.first()
    spk8 = list(rng.choice(tr_p[tr_p == 1].index, 4, replace=False)) + list(rng.choice(tr_p[tr_p == 0].index, 4, replace=False))
    seg_sub = rng.choice(np.flatnonzero(df.split.values != "test"), 3000, replace=False)
    summary, reps = {}, {}
    for m in MODELS:
        try:
            M, _ = load_emb(m, "speech")
        except FileNotFoundError:
            print("missing", m); continue
        l = best_layer(m)
        X = M[:, l].astype(np.float32)
        reps[m] = X
        Z = StandardScaler().fit(X[tr]).transform(X)
        # participant means (all splits) for class structure
        up = np.unique(pid)
        P = np.stack([Z[pid == p].mean(0) for p in up]); Py = np.array([y[pid == p][0] for p in up])
        Pn = normalize(P)
        intra_c, inter_c = cos_stats(Pn, Py)
        dep = Pn[Py == 1]; ctl = Pn[Py == 0]
        # segment-level speaker similarity (8 speakers)
        ms = np.isin(pid, spk8)
        Zs = normalize(Z[ms]); intra_s, inter_s = cos_stats(Zs, pid[ms])
        raw_n = normalize(X[rng.choice(len(X), 2000, replace=False)])
        aniso = float((raw_n @ raw_n.T)[np.triu_indices(2000, 1)].mean())
        pca = PCA().fit(Z[tr])
        ev = np.cumsum(pca.explained_variance_ratio_)
        lda = LinearDiscriminantAnalysis().fit(P[np.isin(up, df[tr].pid.unique())], Py[np.isin(up, df[tr].pid.unique())])
        summary[m] = {
            "name": NAMES[m], "dim": int(X.shape[1]), "layer": int(l),
            "raw_mean": float(X.mean()), "raw_std": float(X.std()), "raw_kurtosis_mean": float(np.nanmean(kurtosis(X[tr], axis=0))),   # nan for constant dims (GE2E)
            "n_constant_dims": int((X[tr].std(0) < 1e-8).sum()),
            "anisotropy_raw_cos": aniso,
            "pca_dims_90pct": int(np.searchsorted(ev, 0.90) + 1), "pca_dims_99pct": int(np.searchsorted(ev, 0.99) + 1),
            "participant_cos_dep_dep": float((dep @ dep.T)[np.triu_indices(len(dep), 1)].mean()),
            "participant_cos_ctl_ctl": float((ctl @ ctl.T)[np.triu_indices(len(ctl), 1)].mean()),
            "participant_cos_dep_ctl": float((dep @ ctl.T).mean()),
            "participant_cos_intra_class": intra_c, "participant_cos_inter_class": inter_c,
            "segment_cos_intra_speaker": intra_s, "segment_cos_inter_speaker": inter_s,
            "silhouette_label_participants": float(silhouette_score(P, Py, metric="cosine")),
            "silhouette_speaker_segments": float(silhouette_score(Z[ms], pid[ms], metric="cosine")),
            "lda_train_participant_acc": float(lda.score(P[np.isin(up, df[tr].pid.unique())], Py[np.isin(up, df[tr].pid.unique())])),
        }
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary[m].items()}, flush=True)

        # ---- figures: PCA / t-SNE / UMAP of participant means coloured by label, segments coloured by speaker
        import umap
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        emb2 = {"PCA": PCA(2).fit(Z[tr]).transform, }
        Pp = PCA(2).fit(P).transform(P)
        Pt = TSNE(2, perplexity=20, random_state=0, init="pca").fit_transform(P)
        Pu = umap.UMAP(n_neighbors=15, random_state=0).fit_transform(P)
        Sz = Z[ms]
        Sp = PCA(2).fit(Sz).transform(Sz)
        St = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(Sz)
        Su = umap.UMAP(n_neighbors=15, random_state=0).fit_transform(Sz)
        for ax, E2, t in zip(axes[0], [Pp, Pt, Pu], ["PCA", "t-SNE", "UMAP"]):
            for c, lab, nm in [(PAL[0], 0, "control"), (PAL[1], 1, "depressed")]:
                ax.scatter(E2[Py == lab, 0], E2[Py == lab, 1], s=16, c=c, label=nm, edgecolors="white", linewidths=0.5)
            ax.set_title(f"{t}: participant means (n={len(P)})"); ax.legend(fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        sp_ids = pid[ms]
        mk = ["o", "o", "o", "o", "^", "^", "^", "^"]
        for ax, E2, t in zip(axes[1], [Sp, St, Su], ["PCA", "t-SNE", "UMAP"]):
            for k, s in enumerate(spk8):
                mm = sp_ids == s
                ax.scatter(E2[mm, 0], E2[mm, 1], s=7, c=PAL[k], marker=mk[k],
                           label=f"{s} ({'D' if tr_p[s] else 'C'})")
            ax.set_title(f"{t}: segments of 8 speakers"); ax.set_xticks([]); ax.set_yticks([])
        axes[1, 0].legend(fontsize=7, ncol=2, markerscale=1.5)
        fig.suptitle(f"{NAMES[m]} (layer {l}, {X.shape[1]}-D): depression (top) and speaker (bottom) structure")
        save(fig, FIG / f"projections_{m}")

        # distribution figure
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
        a1.hist(X[tr].ravel()[rng.choice(X[tr].size, 200000, replace=False)], bins=120, color=PAL[0])
        a1.set_title(f"{NAMES[m]}: distribution of raw embedding values"); a1.set_xlabel("value"); a1.set_ylabel("count")
        a2.plot(np.arange(1, len(ev) + 1), ev, color=PAL[0]); a2.axhline(0.9, color=TEXT2, ls=":", lw=1)
        a2.set_xscale("log"); a2.set_title("PCA cumulative explained variance (train)")
        a2.set_xlabel("number of components"); a2.set_ylabel("explained variance")
        save(fig, FIG / f"distribution_{m}")

    # cross-model CKA on a common subset of segments
    ks = list(reps)
    C = np.array([[linear_cka(reps[a][seg_sub], reps[b][seg_sub]) for b in ks] for a in ks])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(ks)), [NAMES[k] for k in ks], rotation=40, ha="right"); ax.set_yticks(range(len(ks)), [NAMES[k] for k in ks])
    for i in range(len(ks)):
        for j in range(len(ks)):
            ax.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[i, j] > .6 else "#191919")
    fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title("Linear CKA between embedding spaces (3000 segments)")
    save(fig, FIG / "cka_matrix")

    # similarity summary figure
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(ks)); w = 0.2
    for i, (k, lab) in enumerate([("segment_cos_intra_speaker", "same speaker"), ("segment_cos_inter_speaker", "different speaker"),
                                  ("participant_cos_intra_class", "same class (participant means)"),
                                  ("participant_cos_inter_class", "different class (participant means)")]):
        ax.bar(x + (i - 1.5) * w, [summary[m][k] for m in ks], w * .92, color=PAL[i], label=lab)
    ax.set_xticks(x, [NAMES[k] for k in ks]); ax.set_ylabel("mean cosine similarity (train-standardised)")
    ax.set_title("Speaker vs depression structure in each embedding space"); ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, FIG / "cosine_similarity_summary")
    json.dump({"models": summary, "cka": {"models": ks, "matrix": C.tolist()}, "speakers_used": [int(s) for s in spk8]},
              open(OUT / "metrics" / "embedding_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
