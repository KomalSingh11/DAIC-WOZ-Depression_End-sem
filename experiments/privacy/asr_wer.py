"""Main paper Table 4: ASR word error rate on speech and sine-wave speech.

Paper: Kaldi + ASpIRE chain model (Fisher English, multi-condition), tested on the 7255 training segments.
Here:
  * Kaldi ASpIRE chain model through Vosk (vosk-model-en-us-aspire-0.2 = the Kaldi ASpIRE chain TDNN packaged for Vosk).
  * Additional modern ASR (not in the paper): Whisper-small (greedy, English).
  * Evaluation units: complete 'Participant' transcript turns from TRAINING participants, 2-20 s long, sampled at random
    (seed 0). DEVIATION: the rule-E 5-s segments cannot be used, because chunks of a long turn all carry the full turn
    text (the transcript has no word timings), so their references are wrong. Sine-wave versions of each turn are
    synthesised with the same functions as the segments (src.audio.sinewave.make_representation).
  * Text normalisation (both sides): lower case; remove <...>, [...], parenthesised tokens, 'xxx', punctuation except
    apostrophes; informal forms expanded (wanna -> want to, ...); fillers (um, uh, mm, ...) removed on both sides
    (ASpIRE does not output fillers, DAIC-WOZ transcribes them).

    python experiments/privacy/asr_wer.py --stage audio --n 1500
    python experiments/privacy/asr_wer.py --stage vosk --workers 12
    python experiments/privacy/asr_wer.py --stage whisper
    python experiments/privacy/asr_wer.py --stage score
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from experiments.common.data import CACHE, REPS, RESULTS, SR, load_participant_audio, participant_labels

OUT = RESULTS / "privacy" / "asr"
VOSK_MODEL = ROOT / "models_external" / "vosk-model-en-us-aspire-0.2"


FILLERS = {"um", "uh", "mm", "hmm", "mhm", "er", "ah", "uhm", "umm", "hm", "eh"}
INFORMAL = {"wanna": "want to", "gonna": "going to", "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
            "'cause": "because", "cause": "because", "ok": "okay", "yeah": "yeah"}


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"<[^>]*>|\[[^\]]*\]|\([^)]*\)", " ", s)
    s = re.sub(r"\bxxx+\b", " ", s)
    s = re.sub(r"[^a-z' ]", " ", s)
    for a, b in INFORMAL.items():
        s = re.sub(rf"\b{a}\b", b, s)
    s = " ".join(w for w in s.split() if w not in FILLERS)
    return re.sub(r"\s+", " ", s).strip()


def select_turns(n: int, seed: int = 0) -> pd.DataFrame:
    rows = []
    for pid, (split, y, _) in participant_labels().items():
        if split != "train":
            continue
        tr = pd.read_csv(CACHE / "transcripts" / f"{pid}_TRANSCRIPT.csv", sep="\t")
        tr.columns = [c.lower().strip() for c in tr.columns]
        tr = tr[tr.speaker.astype(str).str.strip() == "Participant"]
        for k, r in tr.iterrows():
            d = float(r.stop_time) - float(r.start_time)
            t = norm_text(str(r.value))
            if 2.0 <= d <= 20.0 and len(t.split()) >= 2:
                rows.append(dict(pid=pid, turn=int(k), start=float(r.start_time), stop=float(r.stop_time), dur=d, ref=t))
    df = pd.DataFrame(rows).sample(n=n, random_state=seed).sort_values(["pid", "start"]).reset_index(drop=True)
    return df


def _synth(args):
    pid, items = args
    from src.audio.formants import prepare_formant_tracks
    from src.audio.sinewave import make_representation
    audio = load_participant_audio(pid)
    out = {}
    for uid, a, b in items:
        clip = audio[int(a * SR): int(b * SR)]
        tracks = prepare_formant_tracks(clip, SR, 50.0, 12.5, 1024, 3)
        for rep in REPS:
            w, _ = make_representation(clip, SR, rep, 50.0, 12.5, 1024, 3, tracks=tracks)
            out[(rep, uid)] = w.astype(np.float16)
    return out


def stage_audio(n, workers):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    df = select_turns(n)
    df["uid"] = [f"{p}_{t}" for p, t in zip(df.pid, df.turn)]
    df.to_csv(OUT / "turns.csv", index=False)
    jobs = [(pid, list(zip(g.uid, g.start, g.stop))) for pid, g in df.groupby("pid")]
    store = {r: {} for r in REPS}
    with Pool(workers) as p:
        for i, res in enumerate(p.imap_unordered(_synth, jobs), 1):
            for (rep, uid), w in res.items():
                store[rep][uid] = w
            print(f"audio {i}/{len(jobs)}", flush=True)
    for rep in REPS:
        np.savez(OUT / f"audio_{rep}.npz", **store[rep])
    print(f"{len(df)} turns, {df.dur.sum()/3600:.2f} h, {df.ref.str.split().str.len().sum()} reference words")


def _vosk_job(args):
    rep, uids = args
    from vosk import KaldiRecognizer, Model, SetLogLevel
    SetLogLevel(-1)
    model = Model(str(VOSK_MODEL))
    aud = np.load(OUT / f"audio_{rep}.npz")
    out = {}
    for u in uids:
        w = aud[u].astype(np.float32)
        pcm = (np.clip(w, -1, 1) * 32767).astype(np.int16).tobytes()
        rec = KaldiRecognizer(model, SR)
        rec.AcceptWaveform(pcm)
        out[u] = json.loads(rec.FinalResult()).get("text", "")
    return rep, out


def stage_vosk(workers):
    from multiprocessing import Pool
    df = pd.read_csv(OUT / "turns.csv")
    uids = list(df.uid)
    chunks = [uids[i::max(1, workers // 2)] for i in range(max(1, workers // 2))]
    jobs = [(rep, c) for rep in REPS for c in chunks]
    hyp = {r: {} for r in REPS}
    with Pool(workers) as p:
        for i, (rep, out) in enumerate(p.imap_unordered(_vosk_job, jobs), 1):
            hyp[rep].update(out)
            print(f"vosk {i}/{len(jobs)} ({rep})", flush=True)
    json.dump(hyp, open(OUT / "hyp_kaldi_aspire.json", "w"))


def stage_whisper():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    df = pd.read_csv(OUT / "turns.csv")
    proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", dtype=torch.float16).cuda().eval()
    hyp = {}
    for rep in REPS:
        aud = np.load(OUT / f"audio_{rep}.npz")
        hyp[rep] = {}
        uids = list(df.uid)
        for i in range(0, len(uids), 16):
            b = uids[i:i + 16]
            feats = proc([aud[u].astype(np.float32) for u in b], sampling_rate=SR, return_tensors="pt").input_features
            with torch.no_grad():
                ids = model.generate(feats.cuda().half(), language="en", task="transcribe", num_beams=1, max_new_tokens=128)
            for u, t in zip(b, proc.batch_decode(ids, skip_special_tokens=True)):
                hyp[rep][u] = t
        print(f"whisper {rep} done", flush=True)
    json.dump(hyp, open(OUT / "hyp_whisper_small.json", "w"))


def stage_score():
    import jiwer
    df = pd.read_csv(OUT / "turns.csv")
    refs = [norm_text(r) for r in df.ref]
    res = {}
    for sysname in ("kaldi_aspire", "whisper_small"):
        f = OUT / f"hyp_{sysname}.json"
        if not f.exists():
            continue
        hyp = json.load(open(f))
        res[sysname] = {}
        for rep in REPS:
            hs = [norm_text(hyp[rep].get(u, "")) for u in df.uid]
            o = jiwer.process_words(refs, hs)
            N = o.hits + o.substitutions + o.deletions
            res[sysname][rep] = {"WER": 100 * o.wer, "Sub": 100 * o.substitutions / N, "Ins": 100 * o.insertions / N,
                                 "Del": 100 * o.deletions / N, "ref_words": int(N),
                                 "empty_hyp_frac": float(np.mean([len(h) == 0 for h in hs])),
                                 "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hs))[:8]]}
            print(f"{sysname:14s} {rep:12s} WER {100*o.wer:6.2f} Sub {res[sysname][rep]['Sub']:5.2f} "
                  f"Ins {res[sysname][rep]['Ins']:5.2f} Del {res[sysname][rep]['Del']:5.2f}")
    json.dump(res, open(RESULTS / "privacy" / "metrics_wer.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["audio", "vosk", "whisper", "score"])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (RESULTS / "privacy").mkdir(parents=True, exist_ok=True)
    {"audio": lambda: stage_audio(a.n, a.workers), "vosk": lambda: stage_vosk(a.workers),
     "whisper": stage_whisper, "score": stage_score}[a.stage]()
