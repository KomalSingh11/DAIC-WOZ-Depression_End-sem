"""Shared data access for the new experiments (rule-E segmentation, official AVEC splits).

Nothing here writes to the dataset or to the original caches.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data_cache_ruleE"
FEAT_DIR = CACHE / "features"
AUDIO_DIR = CACHE / "audio"
AUDIO_STORE = ROOT / "data_cache_ruleE_audio"          # regenerated segment waveforms (new)
RESULTS = ROOT / "results"
SR = 16000
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
REP_LABEL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3",
             "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}


@lru_cache(maxsize=1)
def load_segments() -> List[dict]:
    """All 13364 rule-E segments, in a fixed canonical order (as stored in segments.json)."""
    d = json.load(open(CACHE / "segments.json"))
    return d["segments"]


def segment_table():
    """pandas DataFrame with one row per segment: idx, pid, seg_id, split, label, phq8, text, dur."""
    import pandas as pd
    segs = load_segments()
    rows = []
    for i, s in enumerate(segs):
        spans = s.get("spans") or [(s["start"], s["end"])]
        rows.append(dict(idx=i, pid=int(s["participant_id"]), seg_id=int(s["segment_id"]), split=s["split"],
                         label=int(s["label"]), phq8=int(s["phq8_score"]), text=s["text"],
                         dur=float(sum(b - a for a, b in spans))))
    return pd.DataFrame(rows)


def split_masks(df) -> Dict[str, np.ndarray]:
    return {k: (df["split"].values == k) for k in ("train", "dev", "test")}


def cut_segment(audio_full: np.ndarray, seg: dict, sr: int = SR) -> np.ndarray:
    """Identical to scripts/extract_features.py:cut_segment_audio (spans joined, pauses dropped)."""
    spans = seg.get("spans") or [(seg["start"], seg["end"])]
    pieces = []
    for a, b in spans:
        i0 = max(0, int(round(float(a) * sr)))
        i1 = min(len(audio_full), int(round(float(b) * sr)))
        if i1 > i0:
            pieces.append(audio_full[i0:i1])
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return (pieces[0] if len(pieces) == 1 else np.concatenate(pieces)).astype(np.float32)


def load_participant_audio(pid: int) -> np.ndarray:
    """Same normalisation as src/data/loader.py:DAICWOZLoader.load_audio (files are 16 kHz mono)."""
    audio, sr = sf.read(AUDIO_DIR / f"{pid}_AUDIO.wav", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    assert sr == SR, sr
    peak = float(np.max(np.abs(audio)) + 1e-8)
    if peak > 1.0:
        audio = audio / peak
    return audio


def load_rep_audio(pid: int, rep: str) -> Dict[int, np.ndarray]:
    """Waveforms of all segments of one participant for one representation (from AUDIO_STORE)."""
    d = np.load(AUDIO_STORE / rep / f"{pid}.npz")
    return {int(k.split("_")[1]): d[k].astype(np.float32) for k in d.files}


def load_cached_features(rep: str, keys=("embedding",)) -> Dict[str, np.ndarray]:
    """Stack per-segment cached features of one representation in canonical segment order.

    Returns dict key -> array (N, ...) plus 'present' boolean mask (segments with a feature file)."""
    segs = load_segments()
    out = {k: [] for k in keys}
    present = np.zeros(len(segs), dtype=bool)
    for i, s in enumerate(segs):
        p = FEAT_DIR / f"{s['participant_id']}_{s['segment_id']}_{rep}.npz"
        if p.exists():
            d = np.load(p)
            for k in keys:
                out[k].append(d[k])
            present[i] = True
        else:
            for k in keys:
                out[k].append(None)
    res = {}
    for k in keys:
        ref = next(x for x in out[k] if x is not None)
        res[k] = [x if x is not None else np.zeros_like(ref) for x in out[k]] if k != "formants" else out[k]
        if k != "formants":
            res[k] = np.stack(res[k])
    res["present"] = present
    return res


def participant_labels() -> Dict[int, Tuple[str, int, int]]:
    """pid -> (split, label, phq8)."""
    out = {}
    for s in load_segments():
        out[int(s["participant_id"])] = (s["split"], int(s["label"]), int(s["phq8_score"]))
    return out


def run_dir(study: str, tag: Optional[str] = None) -> Path:
    """results/<study>/ with metrics, figures, logs, checkpoints sub-folders."""
    d = RESULTS / study
    for sub in ("metrics", "figures", "logs", "checkpoints"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d
