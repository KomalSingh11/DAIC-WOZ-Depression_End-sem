"""Regenerate the waveform of every rule-E segment for all six representations.

The original extraction (scripts/extract_features.py) never saved the sine-wave audio. The SSL and ASR
experiments need it, so it is regenerated here with exactly the same functions
(src.audio.sinewave.make_representation, same frame/hop/n_fft), which are deterministic.
Formant/voicing tracks are estimated once per segment and shared by the five sine-wave variants
(the original code also builds every sine variant from the tracks of the original clip).

Output: data_cache_ruleE_audio/<rep>/<pid>.npz, key 'seg_<segment_id>' -> float16 waveform (16 kHz).

    python experiments/common/make_segment_audio.py --workers 24
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.common.data import AUDIO_STORE, REPS, SR, cut_segment, load_participant_audio, load_segments


def process_participant(pid: int) -> tuple:
    from src.audio.formants import prepare_formant_tracks
    from src.audio.sinewave import make_representation

    outs = {r: AUDIO_STORE / r / f"{pid}.npz" for r in REPS}
    if all(p.exists() for p in outs.values()):
        return pid, 0, 0.0
    t0 = time.time()
    audio = load_participant_audio(pid)
    segs = [s for s in load_segments() if int(s["participant_id"]) == pid]
    store = {r: {} for r in REPS}
    for s in segs:
        clip = cut_segment(audio, s)
        if len(clip) < int(0.5 * SR):
            continue
        tracks = prepare_formant_tracks(clip, SR, 50.0, 12.5, 1024, 3)
        for r in REPS:
            wave, _ = make_representation(clip, SR, r, 50.0, 12.5, 1024, 3, tracks=tracks)
            store[r][f"seg_{s['segment_id']}"] = np.asarray(wave, dtype=np.float16)
    for r in REPS:
        outs[r].parent.mkdir(parents=True, exist_ok=True)
        tmp = outs[r].with_suffix(".tmp.npz")
        np.savez(tmp, **store[r])
        tmp.rename(outs[r])
    return pid, len(segs), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--pids", type=int, nargs="*", default=None)
    args = ap.parse_args()
    pids = args.pids or sorted({int(s["participant_id"]) for s in load_segments()})
    from multiprocessing import Pool
    t0 = time.time()
    done = 0
    with Pool(args.workers) as pool:
        for pid, n, dt in pool.imap_unordered(process_participant, pids):
            done += 1
            print(f"[{done}/{len(pids)}] pid {pid}: {n} segments in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)", flush=True)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
