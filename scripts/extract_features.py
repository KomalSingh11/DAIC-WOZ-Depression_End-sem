from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio.formants import prepare_formant_tracks
from src.audio.sinewave import make_representation
from src.config import (
    ensure_dirs,
    load_config,
    max_segments,
    participant_ids_for_split,
    resolve_split_csv,
)
from src.data.loader import DAICWOZLoader
from src.data.segments import build_participant_segments
from src.features.embeddings import waveform_to_embedding
from src.features.fvtc import fvtc_from_formants
from src.utils.io import save_json, save_npz


def collect_segments(
    cfg: Dict[str, Any],
    loader: DAICWOZLoader,
) -> List[Dict[str, Any]]:
    all_segs: List[Dict[str, Any]] = []

    threshold = int(cfg["phq8_threshold"])
    max_seg = max_segments(cfg)

    # Load labels once from all official splits.
    labels_by_pid: Dict[int, Dict[str, Any]] = {}

    for split_name in ("train", "dev", "test"):
        labels = loader.load_labels(
            resolve_split_csv(cfg, split_name)
        )
        for pid, meta in labels.items():
            labels_by_pid[int(pid)] = meta

    for split_name in ("train", "dev", "test"):
        for pid in participant_ids_for_split(cfg, split_name):
            pid = int(pid)

            if pid not in labels_by_pid:
                print(f"[warn] no PHQ label for participant {pid}, skip")
                continue

            meta = labels_by_pid[pid]
            score = int(meta["phq8_score"])
            label = 1 if score >= threshold else 0

            transcript = loader.load_transcript(pid)

            segs = build_participant_segments(
                transcript,
                participant_id=pid,
                split=split_name,
                phq8_score=score,
                label=label,
                min_segment_sec=float(cfg["min_segment_sec"]),
                max_segments=max_seg,
            )

            all_segs.extend(seg.to_dict() for seg in segs)

    return all_segs


def extract_for_segment(
    audio_full: np.ndarray,
    sr: int,
    seg: Dict[str, Any],
    representation: str,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:

    start = max(0, int(float(seg["start"]) * sr))
    end = min(len(audio_full), int(float(seg["end"]) * sr))

    if end <= start:
        return {}

    clip = audio_full[start:end]

    if len(clip) < int(0.5 * sr):
        return {}

    frame_ms = float(cfg["frame_ms"])
    hop_ms = float(cfg["hop_ms"])
    n_fft = int(cfg["n_fft"])
    n_formants = int(cfg["n_formants"])

    # Generate speech / sine-F1 / sine-F2 / sine-F3 /
    # sine-F1F2 / sine-F1F2F3 representation.
    wave, _synth_tracks = make_representation(
        clip,
        sr,
        representation,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        n_fft=n_fft,
        n_formants=n_formants,
    )

    wave = np.asarray(wave, dtype=np.float32).squeeze()

    if wave.size == 0:
        return {}

    # Speaker embedding from the selected representation.
    embedding = waveform_to_embedding(wave, sr=sr)
    embedding = np.asarray(embedding, dtype=np.float32)

    # Re-estimate formants on the selected representation.
    fvtc_tracks = prepare_formant_tracks(
        wave,
        sr,
        frame_ms,
        hop_ms,
        n_fft,
        n_formants,
    )

    fvtc = fvtc_from_formants(
        fvtc_tracks["formants"],
        max_delay=int(cfg["fvtc"]["max_delay"]),
        window_frames=int(cfg["fvtc"]["window_frames"]),
        hop_frames=int(cfg["fvtc"]["hop_frames"]),
    )

    return {
        "embedding": embedding,
        "fvtc": np.asarray(fvtc, dtype=np.float32),
        "formants": np.asarray(
            fvtc_tracks["formants"],
            dtype=np.float32,
        ),
        "wave": wave,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract features for the DAIC-WOZ depression pipeline."
    )

    parser.add_argument(
        "--config",
        default=str(ROOT / "config.yaml"),
    )

    parser.add_argument(
        "--representations",
        nargs="+",
        default=None,
        help="Override representations from config.yaml.",
    )

    parser.add_argument(
        "--save-audio-preview",
        action="store_true",
    )

    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    reps = (
        args.representations
        if args.representations is not None
        else list(cfg["representations"])
    )

    loader = DAICWOZLoader(
        cfg["dataset_root"],
        cfg["cache_dir"],
    )

    print("Building segments...")
    segments = collect_segments(cfg, loader)

    save_json(
        {
            "n_segments": len(segments),
            "segments": segments,
        },
        Path(cfg["cache_dir"]) / "segments.json",
    )

    print(f"Segments: {len(segments)}")

    # Cache full audio per participant.
    audio_cache: Dict[int, tuple[np.ndarray, int]] = {}

    feat_dir = Path(cfg["cache_dir"]) / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    for rep in reps:
        print(f"\n=== Representation: {rep} ===")

        rows: List[Dict[str, Any]] = []

        for seg in tqdm(segments, desc=rep):
            pid = int(seg["participant_id"])
            segment_id = int(seg["segment_id"])

            if pid not in audio_cache:
                audio_cache[pid] = loader.load_audio(
                    pid,
                    target_sr=int(cfg["sample_rate"]),
                )

            audio, sr = audio_cache[pid]

            try:
                out = extract_for_segment(
                    audio,
                    sr,
                    seg,
                    rep,
                    cfg,
                )
            except Exception as exc:
                print(
                    f"[warn] failed: pid={pid}, segment={segment_id}, "
                    f"rep={rep}: {exc}"
                )
                continue

            if not out:
                continue

            key = f"{pid}_{segment_id}_{rep}"
            npz_path = feat_dir / f"{key}.npz"

            save_npz(
                npz_path,
                embedding=out["embedding"],
                fvtc=out["fvtc"],
                formants=out["formants"],
                label=np.array(
                    [int(seg["label"])],
                    dtype=np.int64,
                ),
                participant_id=np.array(
                    [pid],
                    dtype=np.int64,
                ),
                segment_id=np.array(
                    [segment_id],
                    dtype=np.int64,
                ),
            )

            if args.save_audio_preview and segment_id == 0:
                preview = (
                    Path(cfg["output_dir"])
                    / "audio_preview"
                    / f"{key}.wav"
                )
                preview.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                sf.write(preview, out["wave"], sr)

            rows.append(
                {
                    "path": str(npz_path),
                    "participant_id": pid,
                    "segment_id": segment_id,
                    "split": seg["split"],
                    "label": int(seg["label"]),
                    "phq8_score": int(seg["phq8_score"]),
                    "representation": rep,
                }
            )

        save_json(
            {
                "representation": rep,
                "n_items": len(rows),
                "items": rows,
            },
            feat_dir / f"index_{rep}.json",
        )

        print(f"Saved {len(rows)} feature files for {rep}")

    print("\nFeature extraction done.")
    print(f"Cache: {cfg['cache_dir']}")
    print(
        "Next: python scripts/run_depression.py "
        f"--config {args.config}"
    )


if __name__ == "__main__":
    main()