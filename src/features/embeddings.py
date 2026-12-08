from __future__ import annotations

from typing import Optional

import numpy as np


_encoder = None


def get_encoder():
    """Lazy-load Resemblyzer VoiceEncoder (GE2E d-vector, 256-D).

    Paper uses GE2E pretrained on LibriSpeech + VoxCeleb1/2.
    ASSUMPTION: Resemblyzer's public GE2E checkpoint is a practical stand-in
    (same architecture/loss family, 256-D embeddings). Full retrain on
    LibriSpeech+VoxCeleb is intentionally out of scope for this reproduction.
    """
    global _encoder
    if _encoder is None:
        from resemblyzer import VoiceEncoder

        _encoder = VoiceEncoder()
    return _encoder


def waveform_to_embedding(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract 256-D speaker embedding for a segment waveform."""
    from resemblyzer import preprocess_wav

    enc = get_encoder()
    wav = preprocess_wav(audio.astype(np.float32), source_sr=sr)
    if len(wav) < sr // 4:
        # too short; pad
        wav = np.pad(wav, (0, sr // 4 - len(wav)))
    emb = enc.embed_utterance(wav)
    return np.asarray(emb, dtype=np.float32)
