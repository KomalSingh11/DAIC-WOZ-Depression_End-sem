"""Stage 1a — regenerate the five sine-wave versions of every rule-E segment with HARVEST voicing (paper Sec. 3).

Identical to experiments/common/make_segment_audio.py except `prepare_formant_tracks(..., voicing="harvest")`
(src/audio/formants.py: estimate_f0_and_voicing_harvest). Everything else (Praat Burg formants, 1024-pt STFT,
50 ms / 12.5 ms, amplitudes, continuous-phase synthesis, loudness contour) is unchanged.

Output (new folder; the pYIN store data_cache_ruleE_audio/ is not touched):
    data_cache_ruleE_audio_harvest/<sine rep>/<pid>.npz   key 'seg_<segment_id>' -> float16 waveform (16 kHz)
    data_cache_ruleE_audio_harvest/voicing/<pid>.npz      per segment: voiced fraction (harvest)
Speech is not duplicated: it does not depend on the voicing detector (use data_cache_ruleE_audio/speech).

    python experiments/harvest/make_segment_audio_harvest.py --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import warnings
warnings.filterwarnings("ignore")
import numpy as np

from experiments.common.data import REPS, SR, cut_segment, load_participant_audio, load_segments

STORE = ROOT / "data_cache_ruleE_audio_harvest"
SINE = REPS[1:]
CFG = dict(sr=SR, frame_ms=50.0, hop_ms=12.5, n_fft=1024, n_formants=3, voicing="harvest",
           harvest=dict(f0_floor=65.41, f0_ceil=2093.0, f0_change_threshold=0.5, alignment="formant frame centres"))


def process_participant(pid: int) -> tuple:
    from src.audio.formants import prepare_formant_tracks
    from src.audio.sinewave import make_representation

    outs = {r: STORE / r / f"{pid}.npz" for r in SINE + ["voicing"]}
    if all(p.exists() for p in outs.values()):
        return pid, 0, 0.0
    t0 = time.time()
    audio = load_participant_audio(pid)
    segs = [s for s in load_segments() if int(s["participant_id"]) == pid]
    store = {r: {} for r in SINE + ["voicing"]}
    for s in segs:
        clip = cut_segment(audio, s)
        if len(clip) < int(0.5 * SR):
            continue
        tracks = prepare_formant_tracks(clip, SR, 50.0, 12.5, 1024, 3, voicing="harvest")
        for r in SINE:
            wave, _ = make_representation(clip, SR, r, 50.0, 12.5, 1024, 3, tracks=tracks)
            store[r][f"seg_{s['segment_id']}"] = np.asarray(wave, dtype=np.float16)
        store["voicing"][f"seg_{s['segment_id']}"] = np.float32(tracks["voiced"].mean())
    for r, p in outs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **store[r])
        tmp.rename(p)
    return pid, len(segs), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--pids", type=int, nargs="*", default=None)
    args = ap.parse_args()
    STORE.mkdir(exist_ok=True)
    json.dump(CFG, open(STORE / "config.json", "w"), indent=1)
    pids = args.pids or sorted({int(s["participant_id"]) for s in load_segments()})
    from multiprocessing import Pool
    t0 = time.time()
    done = 0
    with Pool(args.workers) as pool:
        for pid, n, dt in pool.imap_unordered(process_participant, pids):
            done += 1
            print(f"[{done}/{len(pids)}] pid {pid}: {n} segments in {dt:.0f}s (elapsed {time.time()-t0:.0f}s)", flush=True)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
