from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .formants import frame_params, prepare_formant_tracks


def _synthesize_sine_from_track(
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    sr: int,
    hop_len: int,
) -> np.ndarray:
    """Generate a continuous-phase sine whose frame frequency/amp follow tracks.

    Paper: phase corrected for frame-to-frame formant continuity.
    """
    n_frames = len(freqs_hz)
    n_samples = n_frames * hop_len
    out = np.zeros(n_samples, dtype=np.float64)
    phase = 0.0
    for i in range(n_frames):
        f = float(freqs_hz[i])
        a = float(amps[i])
        if f <= 0 or a <= 0:
            # keep phase; emit silence for unvoiced / missing
            phase = 0.0
            continue
        t = np.arange(hop_len, dtype=np.float64) / sr
        # instantaneous frequency within frame held constant
        frame = a * np.sin(2.0 * np.pi * f * t + phase)
        out[i * hop_len : (i + 1) * hop_len] += frame
        phase = (phase + 2.0 * np.pi * f * hop_len / sr) % (2.0 * np.pi)
    return out


def synthesize_sine_waves(
    formants: np.ndarray,
    amplitudes: np.ndarray,
    loudness: np.ndarray,
    sr: int,
    hop_ms: float,
    which: Sequence[int],
) -> np.ndarray:
    """Synthesize sum of selected formant sine waves, then apply loudness contour.

    which: 0-based formant indices, e.g. [0] -> sine-F1, [0,1,2] -> sine-F1F2F3
    """
    hop_len = int(round(sr * hop_ms / 1000.0))
    n_frames = formants.shape[0]
    wave = np.zeros(n_frames * hop_len, dtype=np.float64)
    for j in which:
        wave += _synthesize_sine_from_track(formants[:, j], amplitudes[:, j], sr, hop_len)

    # Expand loudness per-frame to samples and multiply (paper step 7)
    loud_s = np.repeat(loudness[:n_frames], hop_len)
    if len(loud_s) < len(wave):
        loud_s = np.pad(loud_s, (0, len(wave) - len(loud_s)))
    else:
        loud_s = loud_s[: len(wave)]
    wave = wave * loud_s
    peak = np.max(np.abs(wave)) + 1e-8
    wave = (wave / peak).astype(np.float32)
    return wave


REP_TO_INDICES = {
    "sine_F1": (0,),
    "sine_F2": (1,),
    "sine_F3": (2,),
    "sine_F1F2": (0, 1),
    "sine_F1F2F3": (0, 1, 2),
}


def make_representation(
    audio: np.ndarray,
    sr: int,
    representation: str,
    frame_ms: float = 50.0,
    hop_ms: float = 12.5,
    n_fft: int = 1024,
    n_formants: int = 3,
    tracks: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Return representation waveform plus *synthesis-source* formant tracks.

    `tracks` are always estimated from the original `audio` clip (needed to
    build sine-wave speech). For FVTC, callers must re-estimate formants on
    the returned waveform via `prepare_formant_tracks(wave, ...)`.
    """
    if tracks is None:
        tracks = prepare_formant_tracks(audio, sr, frame_ms, hop_ms, n_fft, n_formants)
    if representation == "speech":
        return audio.astype(np.float32), tracks
    if representation not in REP_TO_INDICES:
        raise ValueError(f"Unknown representation: {representation}")
    wave = synthesize_sine_waves(
        tracks["formants"],
        tracks["amplitudes"],
        tracks["loudness"],
        sr,
        hop_ms,
        REP_TO_INDICES[representation],
    )
    # Match length to original audio for embedding extractors
    if len(wave) < len(audio):
        wave = np.pad(wave, (0, len(audio) - len(wave)))
    else:
        wave = wave[: len(audio)]
    return wave.astype(np.float32), tracks
