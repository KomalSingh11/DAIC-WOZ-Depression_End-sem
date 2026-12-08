from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.models.networks import SpeakerDNN
from src.train.engine import EmbDataset, train_classifier
from src.utils.io import save_json
from src.utils.metrics import multiclass_clf_eer


def load_items(feat_dir: Path, rep: str) -> List[Dict]:
    with open(feat_dir / f"index_{rep}.json", encoding="utf-8") as f:
        return json.load(f)["items"]


def index_by_spk_seg(items: List[Dict]) -> Dict[Tuple[int, int], Dict]:
    return {(int(it["participant_id"]), int(it["segment_id"])): it for it in items}


def random_train_test_keys(
    by_spk: Dict[int, List[Dict]],
    n_tr: int,
    n_te: int,
    seed: int,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict]:
    """Paper: randomly select n_tr train and n_te test segments per speaker.

    If a speaker has fewer than n_tr+n_te segments (subset smoke test), allocate
    all available segments with at least one test sample when possible.
    Speakers with <2 segments are skipped.
    """
    rng = np.random.default_rng(seed)
    train_keys: List[Tuple[int, int]] = []
    test_keys: List[Tuple[int, int]] = []
    meta = {"speakers_used": 0, "speakers_skipped": 0, "scaled_speakers": 0}

    for pid, lst in sorted(by_spk.items()):
        n = len(lst)
        if n < 2:
            meta["speakers_skipped"] += 1
            continue
        need = n_tr + n_te
        if n >= need:
            n_tr_use, n_te_use = n_tr, n_te
        else:
            # Subset/smoke: keep paper ratio as far as possible
            n_te_use = max(1, int(round(n * n_te / need)))
            n_te_use = min(n_te_use, n - 1)
            n_tr_use = n - n_te_use
            meta["scaled_speakers"] += 1

        order = rng.permutation(n)
        chosen = [lst[i] for i in order]
        for it in chosen[:n_tr_use]:
            train_keys.append((int(it["participant_id"]), int(it["segment_id"])))
        for it in chosen[n_tr_use : n_tr_use + n_te_use]:
            test_keys.append((int(it["participant_id"]), int(it["segment_id"])))
        meta["speakers_used"] += 1

    return train_keys, test_keys, meta


def load_xy(
    key_index: Dict[Tuple[int, int], Dict],
    keys: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for k in keys:
        it = key_index.get(k)
        if it is None:
            continue
        X.append(np.load(it["path"])["embedding"])
        y.append(int(it["participant_id"]))
    if not X:
        return np.zeros((0, 256), np.float32), np.zeros((0,), np.int64)
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64)


@torch.no_grad()
def dnn_probas(model: SpeakerDNN, X: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    loader = DataLoader(EmbDataset(X, np.zeros(len(X), dtype=np.int64)), batch_size=batch_size)
    outs = []
    for xb, _ in loader:
        logits = model(xb.to(device))
        outs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_dnn(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    n_speakers: int,
    cfg: dict,
    device: str,
) -> SpeakerDNN:
    epochs = int(cfg.get("speaker_clf", {}).get("epochs", cfg["epochs"]))
    train_loader = DataLoader(
        EmbDataset(Xtr, ytr), batch_size=cfg["batch_size"], shuffle=True
    )
    model = SpeakerDNN(input_dim=Xtr.shape[1], n_speakers=n_speakers)
    model, _ = train_classifier(
        model,
        train_loader,
        None,
        epochs,
        float(cfg.get("speaker_clf", {}).get("learning_rate", cfg["learning_rate"])),
        device,
        patience=cfg["early_stop_patience"],
    )
    return model


def eval_matched_unmatched(
    Xtr: np.ndarray,
    ytr_raw: np.ndarray,
    Xte: np.ndarray,
    yte_raw: np.ndarray,
    Xtr_speech: Optional[np.ndarray],
    ytr_speech_raw: Optional[np.ndarray],
    Xte_sine: Optional[np.ndarray],
    yte_sine_raw: Optional[np.ndarray],
    cfg: dict,
    device: str,
    do_unmatched: bool,
) -> dict:
    le = LabelEncoder()
    ytr = le.fit_transform(ytr_raw)
    mask = np.array([y in le.classes_ for y in yte_raw])
    Xte, yte_raw = Xte[mask], yte_raw[mask]
    yte = le.transform(yte_raw)

    # --- Matched LR ---
    lr = LogisticRegression(max_iter=2000)
    lr.fit(Xtr, ytr)
    matched_lr_eer = multiclass_clf_eer(yte, lr.predict_proba(Xte))

    # --- Matched DNN ---
    dnn = train_dnn(Xtr, ytr, len(le.classes_), cfg, device)
    matched_dnn_eer = multiclass_clf_eer(yte, dnn_probas(dnn, Xte, device, cfg["batch_size"]))

    out = {
        "matched": {
            "logistic_eer": matched_lr_eer,
            "dnn_eer": matched_dnn_eer,
        },
        "unmatched": None,
        "n_speakers": int(len(le.classes_)),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
    }

    if not do_unmatched or Xtr_speech is None or Xte_sine is None:
        return out

    # --- Unmatched: train on speech, test on sine-wave rep ---
    le_u = LabelEncoder()
    ytr_s = le_u.fit_transform(ytr_speech_raw)
    mask_u = np.array([y in le_u.classes_ for y in yte_sine_raw])
    Xte_u = Xte_sine[mask_u]
    yte_u_raw = yte_sine_raw[mask_u]
    yte_u = le_u.transform(yte_u_raw)

    lr_u = LogisticRegression(max_iter=2000)
    lr_u.fit(Xtr_speech, ytr_s)
    unmatched_lr_eer = multiclass_clf_eer(yte_u, lr_u.predict_proba(Xte_u))

    dnn_u = train_dnn(Xtr_speech, ytr_s, len(le_u.classes_), cfg, device)
    unmatched_dnn_eer = multiclass_clf_eer(
        yte_u, dnn_probas(dnn_u, Xte_u, device, cfg["batch_size"])
    )

    out["unmatched"] = {
        "logistic_eer": unmatched_lr_eer,
        "dnn_eer": unmatched_dnn_eer,
        "n_test": int(len(yte_u)),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="Speaker classification EER (paper Sec.5.1)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--reps", nargs="+", default=None)
    ap.add_argument(
        "--smoke-epochs",
        type=int,
        default=None,
        help="Override DNN epochs for a quick smoke test",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    if args.smoke_epochs is not None:
        cfg.setdefault("speaker_clf", {})["epochs"] = int(args.smoke_epochs)

    device = cfg.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    feat_dir = Path(cfg["cache_dir"]) / "features"
    scfg = cfg["speaker_clf"]
    n_tr = int(scfg["train_segments_per_speaker"])
    n_te = int(scfg["test_segments_per_speaker"])
    seed = int(scfg.get("seed", cfg.get("seed", 42)))

    reps = args.reps or list(cfg["representations"])
    speech_items = load_items(feat_dir, "speech") if (feat_dir / "index_speech.json").exists() else []
    speech_index = index_by_spk_seg(speech_items) if speech_items else {}

    # Segment keys sampled once from speech (or first available rep) so matched/unmatched share IDs
    base_items = speech_items if speech_items else load_items(feat_dir, reps[0])
    by_spk: Dict[int, List[Dict]] = {}
    for it in base_items:
        by_spk.setdefault(int(it["participant_id"]), []).append(it)
    train_keys, test_keys, split_meta = random_train_test_keys(by_spk, n_tr, n_te, seed)

    results = {
        "protocol": {
            "train_segments_per_speaker": n_tr,
            "test_segments_per_speaker": n_te,
            "seed": seed,
            "split_meta": split_meta,
            "metric": "EER (multiclass posteriors; see ASSUMPTIONS)",
        },
        "representations": {},
    }

    for rep in reps:
        idx_path = feat_dir / f"index_{rep}.json"
        if not idx_path.exists():
            print(f"skip missing {rep}")
            continue
        rep_index = index_by_spk_seg(load_items(feat_dir, rep))

        Xtr, ytr = load_xy(rep_index, train_keys)
        Xte, yte = load_xy(rep_index, test_keys)
        if len(set(ytr.tolist())) < 2 or len(yte) == 0:
            print(f"skip {rep}: insufficient speakers/samples")
            continue

        do_unmatched = rep != "speech" and bool(speech_index)
        Xtr_s = ytr_s = Xte_s = yte_s = None
        if do_unmatched:
            Xtr_s, ytr_s = load_xy(speech_index, train_keys)
            Xte_s, yte_s = load_xy(rep_index, test_keys)

        print(f"\n===== Speaker classification: {rep} =====")
        rep_result = eval_matched_unmatched(
            Xtr,
            ytr,
            Xte,
            yte,
            Xtr_s,
            ytr_s,
            Xte_s,
            yte_s,
            cfg,
            device,
            do_unmatched=do_unmatched,
        )
        results["representations"][rep] = rep_result
        print(json.dumps({rep: rep_result}, indent=2))

    out = Path(cfg["output_dir"]) / "metrics" / "speaker_results.json"
    save_json(results, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
