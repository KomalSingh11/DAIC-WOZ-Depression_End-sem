"""Stage 2a — re-estimate formant tracks with HARVEST voicing on every representation (input of the FVTC CNN).

Mirrors scripts/extract_features.py (`prepare_formant_tracks(wave, ...)` on the representation's own waveform, formants
zeroed in unvoiced frames) with voicing="harvest". Waveforms:
  speech -> cut from the original 16 kHz audio (float32), exactly as the original pipeline;
  sine_* -> data_cache_ruleE_audio_harvest/<rep>/<pid>.npz (Stage 1, stored as float16).
The pYIN formants used by the baselines are the cached ones (data_cache_ruleE/features/*, untouched).

--check N: on N random segments, recompute *pYIN* formants from the float16 pYIN audio store and compare with the cached
pYIN formants (computed from float32 waves) -> quantifies the float16 storage effect.

Output: results/stage2_depression/formants_harvest/<rep>/<pid>.npz  key seg_<id> -> (T,3) float32
    python experiments/stage2/make_formants_harvest.py --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import warnings
warnings.filterwarnings("ignore")
import numpy as np

from experiments.common.data import FEAT_DIR, REPS, SR, cut_segment, load_participant_audio, load_rep_audio, load_segments
from experiments.harvest.make_segment_audio_harvest import STORE as H_STORE

OUT = ROOT / "results" / "stage2_depression" / "formants_harvest"


def process(pid: int):
    from src.audio.formants import prepare_formant_tracks
    outs = {r: OUT / r / f"{pid}.npz" for r in REPS}
    if all(p.exists() for p in outs.values()):
        return pid, 0, 0.0
    t0 = time.time()
    segs = [s for s in load_segments() if int(s["participant_id"]) == pid]
    audio = load_participant_audio(pid)
    for rep in REPS:
        if outs[rep].exists():
            continue
        store = {}
        hs = None if rep == "speech" else np.load(H_STORE / rep / f"{pid}.npz")
        for s in segs:
            k = f"seg_{s['segment_id']}"
            if rep == "speech":
                wave = cut_segment(audio, s)
                if len(wave) < int(0.5 * SR):
                    continue
            else:
                if k not in hs.files:
                    continue
                wave = hs[k].astype(np.float32)
            tr = prepare_formant_tracks(wave, SR, 50.0, 12.5, 1024, 3, voicing="harvest")
            store[k] = tr["formants"].astype(np.float32)
        outs[rep].parent.mkdir(parents=True, exist_ok=True)
        tmp = outs[rep].with_suffix(".tmp.npz")
        np.savez(tmp, **store)
        tmp.rename(outs[rep])
    return pid, len(segs), time.time() - t0


def check_one(s):
    from src.audio.formants import prepare_formant_tracks
    pid, sid = int(s["participant_id"]), int(s["segment_id"])
    out = {}
    for rep in REPS[1:]:
        wave = load_rep_audio(pid, rep)[sid]
        f16 = prepare_formant_tracks(wave, SR, 50.0, 12.5, 1024, 3)["formants"]
        ref = np.load(FEAT_DIR / f"{pid}_{sid}_{rep}.npz")["formants"]
        n = min(len(f16), len(ref))
        a, b = f16[:n], ref[:n]
        both = (a[:, 0] > 0) & (b[:, 0] > 0)
        out[rep] = (float(((a[:, 0] > 0) != (b[:, 0] > 0)).mean()),
                    float(np.median(np.abs(a[both] - b[both]))) if both.any() else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--check", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(voicing="harvest", frame_ms=50.0, hop_ms=12.5, n_fft=1024, n_formants=3,
                   speech_source="original audio (float32)", sine_source=str(H_STORE.relative_to(ROOT)) + " (float16)"),
              open(OUT / "config.json", "w"), indent=1)
    from multiprocessing import Pool
    segs = load_segments()
    t0 = time.time()
    with Pool(a.workers) as pool:
        if a.check:
            rng = np.random.default_rng(0)
            pick = [segs[i] for i in sorted(rng.choice(len(segs), a.check, replace=False))]
            res = pool.map(check_one, pick)
            chk = {rep: dict(voicing_disagreement=float(np.mean([r[rep][0] for r in res])),
                             median_abs_formant_diff_hz=float(np.mean([r[rep][1] for r in res]))) for rep in REPS[1:]}
            json.dump(dict(n=a.check, seed=0, per_rep=chk), open(OUT / "float16_check.json", "w"), indent=1)
            print("float16 check", json.dumps(chk), flush=True)
        pids = sorted({int(s["participant_id"]) for s in segs})
        for i, (pid, n, dt) in enumerate(pool.imap_unordered(process, pids), 1):
            print(f"[{i}/{len(pids)}] pid {pid}: {n} segs x 6 reps in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)", flush=True)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
