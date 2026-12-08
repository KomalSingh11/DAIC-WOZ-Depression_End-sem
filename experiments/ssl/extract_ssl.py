"""Frozen SSL / pretrained speech-model embeddings for every rule-E segment.

One model is loaded on the GPU at a time. For every segment (5.0 s, 16 kHz) all hidden layers are kept and pooled
over time: mean and standard deviation per layer (temporal aggregation is compared downstream).
Each model's own feature extractor is used (its own waveform normalisation / log-mel front end).

Output: results/ssl/embeddings/<model>/<rep>.npz : mean (N, L+1, D) float16, std (N, L+1, D) float16,
        in the canonical segment order of data_cache_ruleE/segments.json. Layer 0 = CNN/conv front-end output.

    python experiments/ssl/extract_ssl.py --models wav2vec2 hubert wavlm xlsr whisper parakeet --reps speech
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.common.data import RESULTS, SR, cut_segment, load_participant_audio, load_rep_audio, load_segments

MODELS = {
    # name: (HF checkpoint, family)
    "wav2vec2": ("facebook/wav2vec2-base", "w2v"),
    "hubert": ("facebook/hubert-base-ls960", "w2v"),
    "wavlm": ("microsoft/wavlm-base-plus", "w2v"),
    "xlsr": ("facebook/wav2vec2-xls-r-300m", "w2v"),
    "whisper": ("openai/whisper-small", "whisper"),
    "parakeet": ("nvidia/parakeet-ctc-0.6b", "parakeet"),
}
OUT = RESULTS / "ssl" / "embeddings"


def load_model(name):
    from transformers import AutoFeatureExtractor, AutoModel
    ckpt, fam = MODELS[name]
    fe = AutoFeatureExtractor.from_pretrained(ckpt)
    if fam == "whisper":
        from transformers import WhisperModel
        model = WhisperModel.from_pretrained(ckpt, dtype=torch.float32).encoder
    elif fam == "parakeet":
        from transformers import ParakeetForCTC
        model = ParakeetForCTC.from_pretrained(ckpt, dtype=torch.float32).encoder
    else:
        model = AutoModel.from_pretrained(ckpt, dtype=torch.float32)
    return fe, model.cuda().eval(), fam


@torch.no_grad()
def embed_batch(fe, model, fam, waves):
    if fam == "w2v":
        inp = fe(waves, sampling_rate=SR, return_tensors="pt", padding=False)
        x = inp["input_values"].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            hs = model(x, output_hidden_states=True).hidden_states
        n_valid = None
    elif fam == "whisper":
        inp = fe(waves, sampling_rate=SR, return_tensors="pt")  # padded to 30 s
        with torch.autocast("cuda", dtype=torch.float16):
            hs = model(inp["input_features"].cuda(), output_hidden_states=True).hidden_states
        n_valid = int(np.ceil(len(waves[0]) / SR * 50))       # 50 frames/s -> pool only the real audio
    else:
        # Parakeet (FastConformer) activations reach ~5e4: fp16 overflows -> run in fp32
        inp = fe(waves, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.autocast("cuda", enabled=False):
            hs = model(input_features=inp["input_features"].cuda(), attention_mask=inp["attention_mask"].cuda(),
                       output_hidden_states=True).hidden_states
        n_valid = None
    # pool layer by layer (stacking all layers of a 30-s Whisper input exhausts 8 GB)
    means, stds = [], []
    for h in hs:
        h = (h[:, :n_valid] if n_valid is not None else h).float()
        means.append(h.mean(1)); stds.append(h.std(1))
    M = torch.stack(means, 1); S = torch.stack(stds, 1)       # (B, L+1, D)
    dt = np.float32 if fam == "parakeet" else np.float16      # Parakeet values exceed the fp16 range
    return M.cpu().numpy().astype(dt), S.cpu().numpy().astype(dt)


def segment_waves(rep):
    """Yield (canonical index, waveform) in canonical order, participant by participant."""
    segs = load_segments()
    by_pid = {}
    for i, s in enumerate(segs):
        by_pid.setdefault(int(s["participant_id"]), []).append((i, s))
    for pid, items in by_pid.items():
        if rep == "speech":
            audio = load_participant_audio(pid)
            for i, s in items:
                yield i, cut_segment(audio, s)
        else:
            aud = load_rep_audio(pid, rep)
            for i, s in items:
                yield i, aud[int(s["segment_id"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--reps", nargs="+", default=["speech"])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    N = len(load_segments())
    meta_path = OUT / "extraction_meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    for name in a.models:
        todo = [r for r in a.reps if not (OUT / name / f"{r}.npz").exists()]
        if not todo:
            print(f"{name}: all done"); continue
        t0 = time.time()
        fe, model, fam = load_model(name)
        torch.cuda.reset_peak_memory_stats()
        print(f"{name}: loaded in {time.time()-t0:.0f}s", flush=True)
        for rep in todo:
            t1 = time.time()
            M = S = None
            buf, idx = [], []

            def flush():
                nonlocal M, S
                m, s = embed_batch(fe, model, fam, buf)
                if M is None:
                    M = np.zeros((N,) + m.shape[1:], m.dtype); S = np.zeros_like(M)
                M[idx], S[idx] = m, s
                buf.clear(); idx.clear()

            for i, w in segment_waves(rep):
                buf.append(w.astype(np.float32)); idx.append(i)
                if len(buf) == a.batch:
                    flush()
            if buf:
                flush()
            (OUT / name).mkdir(parents=True, exist_ok=True)
            assert np.isfinite(M).all() and np.isfinite(S).all(), f"non-finite embeddings for {name}/{rep}"
            np.savez(OUT / name / f"{rep}.npz", mean=M, std=S)
            dt = time.time() - t1
            meta.setdefault(name, {}).update({
                "checkpoint": MODELS[name][0], "n_hidden_states": int(M.shape[1]), "dim": int(M.shape[2]),
                "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                f"seconds_{rep}": round(dt, 1), "peak_gpu_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "pooling": "mean and std over time of every hidden state (" + ("fp32" if fam == "parakeet" else "fp16 autocast") + " inference)",
                "input": "5.0 s segment, 16 kHz, model's own feature extractor" + (
                    "; padded to 30 s, pooled over the first 250 frames" if fam == "whisper" else "")})
            json.dump(meta, open(meta_path, "w"), indent=1)
            print(f"{name}/{rep}: {M.shape} in {dt:.0f}s ({N/dt:.1f} seg/s)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
