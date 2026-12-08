from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import soundfile as sf


class DAICWOZLoader:
    """Read-only access to DAIC-WOZ participant zips.

    Never modifies the dataset root. Extracts needed files into project cache only.
    """

    def __init__(self, dataset_root: str | Path, cache_dir: str | Path):
        self.dataset_root = Path(dataset_root)
        self.cache_dir = Path(cache_dir)
        self.audio_cache = self.cache_dir / "audio"
        self.transcript_cache = self.cache_dir / "transcripts"
        self.audio_cache.mkdir(parents=True, exist_ok=True)
        self.transcript_cache.mkdir(parents=True, exist_ok=True)

    def zip_path(self, participant_id: int) -> Path:
        return self.dataset_root / f"{participant_id}_P.zip"

    def ensure_participant_files(self, participant_id: int) -> Tuple[Path, Path]:
        wav_name = f"{participant_id}_AUDIO.wav"
        tr_name = f"{participant_id}_TRANSCRIPT.csv"
        wav_out = self.audio_cache / wav_name
        tr_out = self.transcript_cache / tr_name
        zpath = self.zip_path(participant_id)
        if not zpath.exists():
            raise FileNotFoundError(f"Missing dataset zip (read-only expected): {zpath}")

        if not wav_out.exists() or not tr_out.exists():
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                if wav_name not in names:
                    raise FileNotFoundError(f"{wav_name} not in {zpath}")
                if tr_name not in names:
                    raise FileNotFoundError(f"{tr_name} not in {zpath}")
                if not wav_out.exists():
                    with zf.open(wav_name) as src, open(wav_out, "wb") as dst:
                        dst.write(src.read())
                if not tr_out.exists():
                    with zf.open(tr_name) as src, open(tr_out, "wb") as dst:
                        dst.write(src.read())
        return wav_out, tr_out

    def load_audio(self, participant_id: int, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
        wav_path, _ = self.ensure_participant_files(participant_id)
        audio, sr = sf.read(wav_path, always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        if sr != target_sr:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            sr = target_sr
        peak = float(np.max(np.abs(audio)) + 1e-8)
        if peak > 1.0:
            audio = audio / peak
        return audio, sr

    def load_transcript(self, participant_id: int) -> pd.DataFrame:
        _, tr_path = self.ensure_participant_files(participant_id)
        df = pd.read_csv(tr_path, sep="\t")
        rename = {}
        for c in df.columns:
            cl = c.lower().strip()
            if cl in ("start_time", "stop_time", "speaker", "value"):
                rename[c] = cl
        return df.rename(columns=rename)

    def load_labels(self, split_csv: Path) -> Dict[int, Dict]:
        df = pd.read_csv(split_csv)
        # Normalize heterogeneous AVEC / full_test column names
        lower = {c.lower().replace(" ", ""): c for c in df.columns}

        def col(*names):
            for n in names:
                key = n.lower().replace(" ", "")
                if key in lower:
                    return lower[key]
            return None

        pid_c = col("Participant_ID", "participant_ID", "participant_id")
        score_c = col("PHQ8_Score", "PHQ_Score", "phq8_score", "phq_score")
        bin_c = col("PHQ8_Binary", "PHQ_Binary", "phq8_binary", "phq_binary")
        gen_c = col("Gender", "gender")
        if pid_c is None:
            raise ValueError(f"No participant id column in {split_csv}: {list(df.columns)}")
        out = {}
        for _, row in df.iterrows():
            pid = int(row[pid_c])
            score = int(row[score_c]) if score_c is not None else -1
            binary = int(row[bin_c]) if bin_c is not None else (1 if score >= 10 else 0 if score >= 0 else -1)
            out[pid] = {
                "phq8_score": score,
                "phq8_binary": binary,
                "gender": int(row[gen_c]) if gen_c is not None else None,
            }
        return out
