"""Frame-level features of every DAIC-WOZ participant for the FVTC-CNN study (Huang et al., ICASSP 2020, Sec. 4.1).

Huang: 3 formants (FMT), 13 spectral centroid frequencies (SCF), 16 MFCCs, 16 delta-MFCCs; transcription-based VAD on
DAIC-WOZ; one correlation matrix per audio file. The paper does not state the frame rate or the exact SCF definition.
ASSUMPTIONS (documented in experiments/fvtc_cnn/README.md):
  * 25 ms Hamming window, 10 ms hop (frame rate used by the VTC literature) for every feature set.
  * FMT: Praat Burg formants (5 poles, 5500 Hz ceiling, 25 ms window, 10 ms step); undefined values are
    linearly interpolated inside the participant speech (VTC uses continuous formant tracks).
  * SCF: 13 sub-band spectral centroids, sub-bands equally spaced on the mel scale over 0-8 kHz.
  * MFCC: 16 coefficients c0..c15 (librosa, 40 mel bands). dMFCC: librosa delta (width 9) of those 16.
  * VAD: features are computed on the whole recording and only frames inside 'Participant' transcript turns are kept.

Output: results/fvtc_cnn/frames/<pid>.npz with fmt (T,3) scf (T,13) mfcc (T,16) dmfcc (T,16) and seg_id (T,) = index
of the transcript turn each frame comes from.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from experiments.common.data import CACHE, RESULTS, SR, load_participant_audio, participant_labels

HOP, WIN = 160, 400
OUT = RESULTS / "fvtc_cnn" / "frames"


def participant_frames(pid: int) -> np.ndarray:
    tr = pd.read_csv(CACHE / "transcripts" / f"{pid}_TRANSCRIPT.csv", sep="\t")
    tr.columns = [c.lower().strip() for c in tr.columns]
    tr = tr[tr["speaker"].astype(str).str.strip() == "Participant"]
    return tr[["start_time", "stop_time"]].to_numpy(float)


def formants_praat(audio, n_frames):
    import parselmouth
    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=SR)
    fm = snd.to_formant_burg(time_step=HOP / SR, max_number_of_formants=5, maximum_formant=5500.0,
                             window_length=WIN / SR, pre_emphasis_from=50.0)
    t = (np.arange(n_frames) * HOP + WIN / 2) / SR
    out = np.full((n_frames, 3), np.nan)
    for k in range(3):
        out[:, k] = [fm.get_value_at_time(k + 1, ti) for ti in t]
    return out


def scf(S_pow, n_bands=13):
    import librosa
    freqs = librosa.fft_frequencies(sr=SR, n_fft=512)
    edges = librosa.mel_to_hz(np.linspace(librosa.hz_to_mel(0), librosa.hz_to_mel(SR / 2), n_bands + 1))
    out = np.zeros((S_pow.shape[1], n_bands))
    for b in range(n_bands):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1] if b < n_bands - 1 else freqs <= edges[b + 1])
        P = S_pow[m]
        out[:, b] = (freqs[m][:, None] * P).sum(0) / (P.sum(0) + 1e-12)
    return out


def process(pid: int):
    import librosa
    f = OUT / f"{pid}.npz"
    if f.exists():
        return pid, 0, 0.0
    t0 = time.time()
    y = load_participant_audio(pid)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=HOP, win_length=WIN, window="hamming", center=False)) ** 2
    n = S.shape[1]
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=40)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=16).T
    dmfcc = librosa.feature.delta(mfcc.T, width=9).T
    sc = scf(S)
    fmt = formants_praat(y, n)
    # transcript VAD
    keep = np.zeros(n, dtype=bool)
    segid = np.full(n, -1)
    tc = (np.arange(n) * HOP + WIN / 2) / SR
    for i, (a, b) in enumerate(participant_frames(pid)):
        m = (tc >= a) & (tc < b)
        keep |= m
        segid[m] = i
    fmt = fmt[keep]
    for k in range(3):  # interpolate undefined formants inside speech
        v = np.isfinite(fmt[:, k]) & (fmt[:, k] > 0)
        if v.sum() >= 2:
            fmt[:, k] = np.interp(np.arange(len(fmt)), np.flatnonzero(v), fmt[v, k])
        else:
            fmt[:, k] = 0.0
    np.savez(f, fmt=fmt.astype(np.float32), scf=sc[keep].astype(np.float32), mfcc=mfcc[keep].astype(np.float32),
             dmfcc=dmfcc[keep].astype(np.float32), seg_id=segid[keep])
    return pid, int(keep.sum()), time.time() - t0


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pids", type=int, nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pids = a.pids or sorted(participant_labels())
    with Pool(a.workers) as p:
        for i, (pid, n, dt) in enumerate(p.imap_unordered(process, pids), 1):
            print(f"[{i}/{len(pids)}] {pid}: {n} speech frames ({n/100:.0f} s) in {dt:.0f}s", flush=True)
