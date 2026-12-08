"""STEP 9 - read-only: how much usable variation does the FVTC input actually carry?

Why: the FVTC dilated CNN did not move away from the class prior (train loss stays at
the prior entropy, test predictions collapse to one class). Before touching the model
we check the INPUT: (a) is the between-segment variation of the FVTC values tiny
(BatchNorm eps and a 3e-5 learning rate would then suppress it), (b) is it mostly
speaker identity, (c) is there any depression-related shift at all.

Nothing is modified. Only cached features are read (no dataset access, no re-extraction).
Test-set participants are NOT used (train + dev only).

Two FVTC variants are compared, both computed from the formants already stored in the cache:
  A  "as saved"  : Huang Eq. (1) applied to the zero-filled formant tracks (what you use now)
  B  "centered"  : same, but the mean of each formant (over voiced frames) is removed first
                   (a diagnostic alternative, NOT adopted unless the numbers justify it)

Usage:
    python scripts/diagnose_fvtc.py --config config.yaml --rep speech
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

PAIRS = [(i, j) for i in range(3) for j in range(3)]


def centered_fvtc(formants: np.ndarray, max_delay: int) -> np.ndarray:
    """Variant B: Eq. (1) after removing each formant's mean over voiced frames."""
    f = np.asarray(formants[:, :3], dtype=np.float64).copy()
    T = len(f)
    for c in range(3):
        v = f[:, c] > 0
        if v.sum() >= 2:
            f[v, c] -= f[v, c].mean()
        f[~v, c] = 0.0
    e = np.sqrt((f ** 2).sum(axis=0))
    out = np.zeros((9, max_delay + 1), dtype=np.float32)
    for k, (i, j) in enumerate(PAIRS):
        den = e[i] * e[j]
        if den < 1e-8:
            continue
        for d in range(min(max_delay + 1, T)):
            out[k, d] = np.dot(f[: T - d, i], f[d:, j]) / den
    return out


def load(cfg, rep, splits, max_segments):
    feat_dir = Path(cfg["cache_dir"]) / "features"
    items = [it for it in json.load(open(feat_dir / f"index_{rep}.json"))["items"] if it["split"] in splits]
    if max_segments:
        rng = np.random.default_rng(0)
        items = [items[i] for i in sorted(rng.choice(len(items), min(max_segments, len(items)), replace=False))]
    E, F, FM, pid, lab = [], [], [], [], []
    for it in items:
        d = np.load(it["path"])
        E.append(d["embedding"])
        F.append(d["fvtc"])
        FM.append(d["formants"])
        pid.append(int(d["participant_id"][0]))
        lab.append(int(d["label"][0]))
    return np.stack(E), np.stack(F), FM, np.array(pid), np.array(lab)


def analyse(name, X, pid, lab):
    """X: (N, ...) features. Prints dispersion, speaker share and label-effect statistics."""
    N = X.shape[0]
    Z = X.reshape(N, -1).astype(np.float64)
    seg_std = Z.std(axis=0)
    print(f"\n--- {name}   ({N} segments, {Z.shape[1]} elements)")
    print(f"value range: min={Z.min():.4f} mean={Z.mean():.4f} max={Z.max():.4f}")
    print(f"across-segment std per element: median={np.median(seg_std):.5f}  "
          f"5th pct={np.percentile(seg_std, 5):.5f}  95th pct={np.percentile(seg_std, 95):.5f}")
    print(f"elements with across-segment std < 3e-3: {100 * (seg_std < 3e-3).mean():.1f}%")

    # share of variance that is between participants (speaker/session identity)
    tot = Z.var(axis=0) + 1e-12
    within = np.zeros(Z.shape[1])
    for p in np.unique(pid):
        m = pid == p
        within += Z[m].var(axis=0) * m.sum()
    within /= N
    between_share = np.clip(1 - within / tot, 0, 1)
    print(f"variance share that is BETWEEN participants: mean={between_share.mean():.2f} "
          f"(1.0 = element identifies the speaker)")

    # participant-level depression effect (train+dev participants only)
    ups = np.unique(pid)
    P = np.stack([Z[pid == p].mean(axis=0) for p in ups])
    y = np.array([lab[pid == p][0] for p in ups])
    a, b = P[y == 1], P[y == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-18)
    print(f"depression effect on participant means ({len(a)} depressed vs {len(b)} control): "
          f"elements with |t|>2: {100 * (np.abs(t) > 2).mean():.1f}%  (chance level ~5%),  max|t|={np.abs(t).max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--rep", default="speech")
    ap.add_argument("--max-segments", type=int, default=0, help="random subsample for a quick run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    D = int(cfg["fvtc"]["max_delay"])
    E, F, FM, pid, lab = load(cfg, args.rep, {"train", "dev"}, args.max_segments)
    print(f"representation={args.rep}; train+dev segments={len(E)}; participants={len(np.unique(pid))}")

    analyse("A. FVTC as saved (uncentered, zero-filled)", F, pid, lab)

    print("\n... computing variant B from the cached formants ...", flush=True)
    FB = np.stack([centered_fvtc(f, D) for f in FM])
    analyse("B. FVTC centered (diagnostic alternative)", FB, pid, lab)

    analyse("C. speaker embedding (for comparison)", E, pid, lab)

    print("\nstream (i,j) delay profile, variant A, mean +- across-segment std")
    for k, (i, j) in enumerate(PAIRS[:2] + PAIRS[4:5]):
        kk = PAIRS.index((i, j))
        row = " ".join(f"d{d}:{F[:, kk, d].mean():.3f}+-{F[:, kk, d].std():.3f}" for d in (0, 5, 25, 50, 100))
        print(f"  F{i + 1}xF{j + 1}: {row}")


if __name__ == "__main__":
    main()
