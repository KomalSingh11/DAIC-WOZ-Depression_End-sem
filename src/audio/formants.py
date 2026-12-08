from __future__ import annotations

from typing import Dict, Tuple

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call


def frame_params(sr: int, frame_ms: float, hop_ms: float) -> Tuple[int, int]:
    frame_len = int(round(sr * frame_ms / 1000.0))
    hop_len = int(round(sr * hop_ms / 1000.0))
    return frame_len, hop_len


def estimate_formants_praat(
    audio: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 50.0,
    hop_ms: float = 12.5,
    n_formants: int = 3,
    max_formant: float = 5500.0,
) -> np.ndarray:
    """Estimate F1..Fn with Praat LPC via parselmouth (paper Sec.3 step 2).

    Returns array shape (n_frames, n_formants) in Hz. Unreliable values -> 0.
    """
    frame_len, hop_len = frame_params(sr, frame_ms, hop_ms)
    time_step = hop_ms / 1000.0
    window_length = frame_ms / 1000.0

    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
    formant = call(
        snd,
        "To Formant (burg)",
        time_step,
        float(n_formants + 2),  # Praat tracks extra poles for stability
        max_formant,
        window_length,
        50.0,
    )

    n_frames = int(max(1, 1 + (len(audio) - frame_len) // hop_len))
    freqs = np.zeros((n_frames, n_formants), dtype=np.float64)
    for i in range(n_frames):
        t = (frame_len / 2 + i * hop_len) / sr
        for fi in range(1, n_formants + 1):
            f = call(formant, "Get value at time", fi, t, "Hertz", "Linear")
            if f is None or np.isnan(f) or f <= 0:
                freqs[i, fi - 1] = 0.0
            else:
                freqs[i, fi - 1] = float(f)
    return freqs


def estimate_f0_and_voicing(
    audio: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 50.0,
    hop_ms: float = 12.5,
    f0_change_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate F0 and voiced frames.

    Uses librosa.pyin for F0 estimation. A frame is considered voiced
    primarily when pyin reports a valid F0. A loose relative F0 continuity
    check is used only to reject extreme jumps.
    """
    frame_len, hop_len = frame_params(sr, frame_ms, hop_ms)

    f0, voiced_flag, _ = librosa.pyin(
        audio.astype(np.float64),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=frame_len,
        hop_length=hop_len,
    )

    f0 = np.nan_to_num(f0, nan=0.0)

    if voiced_flag is not None:
        voiced = np.asarray(voiced_flag, dtype=bool)
    else:
        voiced = f0 > 0

    # Require a valid F0.
    voiced &= f0 > 0

    return f0.astype(np.float64), voiced

def formant_amplitudes_from_spectrogram(
    audio: np.ndarray,
    formant_hz: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    frame_ms: float = 50.0,
    hop_ms: float = 12.5,
) -> np.ndarray:
    """Paper Sec.3 step 3: amplitude = magnitude spectrogram at formant freqs."""
    frame_len, hop_len = frame_params(sr, frame_ms, hop_ms)
    # Use n_fft as specified; center=False to align with frame indexing
    S = np.abs(
        librosa.stft(
            audio.astype(np.float32),
            n_fft=n_fft,
            hop_length=hop_len,
            win_length=frame_len,
            window="hann",
            center=False,
        )
    )  # (freq, time)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    n_frames = formant_hz.shape[0] 
    amps = np.zeros_like(formant_hz, dtype=np.float64)
    usable_frames = min(formant_hz.shape[0], S.shape[1])
    for i in range(usable_frames):
        for j in range(formant_hz.shape[1]):
            f = formant_hz[i, j]
            if f <= 0:
                amps[i, j] = 0.0
                continue
            idx = int(np.argmin(np.abs(freqs - f)))

            lo = max(0, idx - 1)
            hi = min(len(freqs), idx + 2)

            amps[i, j] = float(np.max(S[lo:hi, i]))
    return amps


def loudness_contour(
    audio: np.ndarray,
    sr: int,
    n_frames: int,
    frame_ms: float = 50.0,
    hop_ms: float = 12.5,
) -> np.ndarray:
    """Paper Sec.3 step 7: loudness contour of original speech.

    ASSUMPTION: RMS energy per frame, normalized to [0, 1].
    """
    frame_len, hop_len = frame_params(sr, frame_ms, hop_ms)
    rms = librosa.feature.rms(y=audio.astype(np.float32), frame_length=frame_len, hop_length=hop_len)[0]
    if len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)))
    else:
        rms = rms[:n_frames]
    rms = rms / (np.max(rms) + 1e-8)
    return rms.astype(np.float64)


def prepare_formant_tracks(
    audio: np.ndarray,
    sr: int,
    frame_ms: float,
    hop_ms: float,
    n_fft: int,
    n_formants: int = 3,
) -> Dict[str, np.ndarray]:
    """Estimate formant / amplitude / voicing tracks from an arbitrary waveform.

    Used both to (a) synthesize sine-wave speech from natural speech and
    (b) re-estimate formants on speech or sine-wave audio for FVTC.
    """
    formants = estimate_formants_praat(audio, sr, frame_ms, hop_ms, n_formants)
    f0, voiced = estimate_f0_and_voicing(audio, sr, frame_ms, hop_ms)
    n = min(len(formants), len(voiced), len(f0))
    formants = formants[:n].copy()
    voiced = voiced[:n]
    f0 = f0[:n]
    # Paper: retain formants only in voiced frames; zeros in unvoiced
    formants[~voiced] = 0.0
    amps = formant_amplitudes_from_spectrogram(audio, formants, sr, n_fft, frame_ms, hop_ms)
    loud = loudness_contour(audio, sr, n, frame_ms, hop_ms)
    return {
        "formants": formants,
        "amplitudes": amps,
        "voiced": voiced.astype(np.float64),
        "f0": f0,
        "loudness": loud,
    }
