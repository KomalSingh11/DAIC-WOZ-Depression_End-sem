"""Stage 1b — Resemblyzer (GE2E-family, 256-D) d-vectors of the Harvest sine-wave audio.

Same embedding function as the original pipeline (src/features/embeddings.py: waveform_to_embedding).
Speech is not re-embedded (its waveform does not depend on voicing): the cached speech d-vectors are copied.

Output: results/harvest/embeddings/harvest_<rep>.npz  with E (13364, 256) float32 in canonical segment order
        and `present` (bool).

    python experiments/harvest/extract_embeddings.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from experiments.common.data import REPS, load_cached_features, load_segments
from experiments.harvest.make_segment_audio_harvest import STORE

OUT = ROOT / "results" / "harvest" / "embeddings"


def main():
    from src.features.embeddings import get_encoder, waveform_to_embedding
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_segments()
    pos = {(int(s["participant_id"]), int(s["segment_id"])): i for i, s in enumerate(segs)}
    pids = sorted({k[0] for k in pos})
    enc = get_encoder()
    print("device", enc.device, flush=True)
    sp = load_cached_features("speech")
    np.savez(OUT / "harvest_speech.npz", E=sp["embedding"].astype(np.float32), present=sp["present"])
    for rep in REPS[1:]:
        f = OUT / f"harvest_{rep}.npz"
        if f.exists():
            print("exists", f.name); continue
        t0 = time.time()
        E = np.zeros((len(segs), 256), np.float32); present = np.zeros(len(segs), bool)
        for pid in pids:
            d = np.load(STORE / rep / f"{pid}.npz")
            for k in d.files:
                i = pos[(pid, int(k.split("_")[1]))]
                E[i] = waveform_to_embedding(d[k].astype(np.float32), sr=16000); present[i] = True
        np.savez(f, E=E, present=present)
        print(f"{rep}: {present.sum()} segments in {time.time()-t0:.0f}s; cached-pYIN present "
              f"{load_cached_features(rep)['present'].sum()}", flush=True)
    json.dump({"embedding": "Resemblyzer VoiceEncoder (src/features/embeddings.py)", "audio_store": str(STORE.relative_to(ROOT)),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, open(OUT / "config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
