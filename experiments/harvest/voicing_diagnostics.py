"""Stage 1 diagnostics — what did switching the voicing detector change?

On a fixed random sample of segments (seed 0): voiced-frame fraction with pYIN (original pipeline, recomputed) and with
Harvest (stored by make_segment_audio_harvest.py), the voiced fraction pYIN would give if it were aligned to the
formant frames (isolates the alignment fix), and the similarity of the two sine-F1F2F3 waveforms / d-vectors.

    python experiments/harvest/voicing_diagnostics.py --n 400 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import warnings
warnings.filterwarnings("ignore")
import numpy as np

from experiments.common.data import REPS, cut_segment, load_cached_features, load_participant_audio, load_segments, load_rep_audio
from experiments.harvest.make_segment_audio_harvest import STORE


def one(args):
    i, s = args
    from src.audio.formants import estimate_f0_and_voicing, estimate_formants_praat
    clip = cut_segment(load_participant_audio(int(s["participant_id"])), s)
    n = len(estimate_formants_praat(clip))
    f0, v = estimate_f0_and_voicing(clip)                       # pYIN, centred at i*hop
    v_orig = v[:n]                                                # as used by the original pipeline
    v_aligned = v[2:2 + n] if len(v) >= n + 2 else v[2:]          # pYIN shifted onto formant-frame centres
    hv = float(np.load(STORE / "voicing" / f"{s['participant_id']}.npz")[f"seg_{s['segment_id']}"])
    return i, float(v_orig.mean()), float(v_aligned.mean()), hv, float((v_orig[:len(v_aligned)] != v_aligned).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    segs = load_segments()
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(segs), a.n, replace=False).tolist())
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        rows = p.map(one, [(i, segs[i]) for i in pick])
    r = np.array([x[1:] for x in rows])
    out = {"n_segments": a.n, "seed": 0,
           "voiced_fraction_pyin_as_used": float(r[:, 0].mean()), "voiced_fraction_pyin_aligned": float(r[:, 1].mean()),
           "voiced_fraction_harvest": float(r[:, 2].mean()),
           "frames_whose_pyin_decision_changes_with_alignment": float(r[:, 3].mean()),
           "corr_voiced_fraction_pyin_vs_harvest": float(np.corrcoef(r[:, 0], r[:, 2])[0, 1])}
    # waveform / embedding similarity, sine-F1F2F3 and the other sine versions (same sample)
    E = {}
    for rep in REPS[1:]:
        hp = np.load(ROOT / "results" / "harvest" / "embeddings" / f"harvest_{rep}.npz")["E"][pick]
        pp = load_cached_features(rep)["embedding"][pick]
        cos = (hp * pp).sum(1) / (np.linalg.norm(hp, axis=1) * np.linalg.norm(pp, axis=1) + 1e-9)
        E[rep] = {"dvector_cosine_pyin_vs_harvest_mean": float(cos.mean()), "p10": float(np.percentile(cos, 10))}
    wc = []
    for i in pick[:150]:
        s = segs[i]; pid, sid = int(s["participant_id"]), int(s["segment_id"])
        a_ = load_rep_audio(pid, "sine_F1F2F3")[sid]
        b_ = np.load(STORE / "sine_F1F2F3" / f"{pid}.npz")[f"seg_{sid}"].astype(np.float32)
        wc.append(float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 0 and b_.std() > 0 else np.nan)
    out["embedding_similarity"] = E
    out["sine_F1F2F3_waveform_correlation_mean_150"] = float(np.nanmean(wc))
    (ROOT / "results" / "harvest" / "metrics").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "results" / "harvest" / "metrics" / "voicing_diagnostics.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
