from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def resolve_split_csv(cfg: Dict[str, Any], split: str) -> Path:
    root = Path(cfg["dataset_root"])
    key = {"train": "train_csv", "dev": "dev_csv", "test": "test_csv"}[split]
    return root / cfg[key]


def participant_ids_for_split(cfg: Dict[str, Any], split: str) -> List[int]:
    if cfg.get("subset", {}).get("enabled", False):
        return list(cfg["subset"][f"{split}_ids"])
    import pandas as pd

    csv_path = resolve_split_csv(cfg, split)
    df = pd.read_csv(csv_path)
    return [int(x) for x in df["Participant_ID"].tolist()]


def max_segments(cfg: Dict[str, Any]) -> Optional[int]:
    if cfg.get("subset", {}).get("enabled", False):
        return cfg["subset"].get("max_segments_per_participant")
    return cfg.get("full", {}).get("max_segments_per_participant")


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    for key in ("cache_dir", "output_dir"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    Path(cfg["cache_dir"], "audio").mkdir(parents=True, exist_ok=True)
    Path(cfg["cache_dir"], "transcripts").mkdir(parents=True, exist_ok=True)
    Path(cfg["cache_dir"], "features").mkdir(parents=True, exist_ok=True)
    Path(cfg["output_dir"], "models").mkdir(parents=True, exist_ok=True)
    Path(cfg["output_dir"], "metrics").mkdir(parents=True, exist_ok=True)
    Path(cfg["output_dir"], "audio_preview").mkdir(parents=True, exist_ok=True)
