from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.models.networks import (
    CombinedDepressionNet,
    DepressionDNN,
    DilatedCNN,
)
from src.train.engine import (
    CombinedDataset,
    EmbDataset,
    FVTCDataset,
    collate_combined,
    collate_fvtc,
    predict,
    train_classifier,
)
from src.utils.io import save_json
from src.utils.metrics import (
    binary_metrics,
    majority_vote_participant,
)


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# LOAD FEATURE INDEX
# ============================================================

def load_index(
    feat_dir: Path,
    rep: str,
) -> List[Dict]:

    with open(
        feat_dir / f"index_{rep}.json",
        encoding="utf-8",
    ) as f:
        return json.load(f)["items"]


# ============================================================
# LOAD SPLIT ARRAYS
# ============================================================

def load_split_arrays(
    items: List[Dict],
    split: str,
) -> Tuple[
    np.ndarray,
    List[np.ndarray],
    np.ndarray,
    List[int],
]:

    emb = []
    fvtc = []
    y = []
    pids = []

    for it in items:

        if it["split"] != split:
            continue

        data = np.load(it["path"])

        emb.append(data["embedding"])
        fvtc.append(data["fvtc"])

        y.append(int(it["label"]))
        pids.append(int(it["participant_id"]))

    if not emb:

        return (
            np.zeros(
                (0, 256),
                dtype=np.float32,
            ),
            [],
            np.zeros(
                (0,),
                dtype=np.int64,
            ),
            [],
        )

    return (
        np.stack(emb),
        fvtc,
        np.asarray(
            y,
            dtype=np.int64,
        ),
        pids,
    )


# ============================================================
# EVALUATION
# ============================================================

def eval_pack(
    y,
    pred,
    pids,
) -> Dict:

    # --------------------------------------------------------
    # Segment-level metrics
    # --------------------------------------------------------

    segment = binary_metrics(
        y,
        pred,
    )

    # --------------------------------------------------------
    # Participant-level aggregation
    # --------------------------------------------------------

    yt, yp = majority_vote_participant(
        pids,
        y,
        pred,
    )

    participant = binary_metrics(
        yt,
        yp,
    )

    return {
        "segment_level": segment,
        "participant_level": participant,
    }


# ============================================================
# TRAIN + EVALUATE
# ============================================================

def train_and_evaluate(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs,
    lr,
    patience,
    pids_test,
    combined=False,
):

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model, history = train_classifier(
        model,
        train_loader,
        val_loader,
        epochs,
        lr,
        device,
        patience,
        combined=combined,
    )

    # --------------------------------------------------------
    # Test prediction
    # --------------------------------------------------------

    yt, yp, probs = predict(
        model,
        test_loader,
        device,
        combined=combined,
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    metrics = eval_pack(
        yt,
        yp,
        pids_test,
    )

    return (
        model,
        history,
        metrics,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--reps",
        nargs="+",
        default=None,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    cfg = load_config(args.config)

    ensure_dirs(cfg)
    import src.train.engine as engine_module

    engine_module.USE_CLASS_WEIGHTS = bool(cfg.get("use_class_weights", True))
    engine_module.FC_L2_LAMBDA = float(cfg.get("fc_l2_lambda", 0.01))

    seed = cfg.get(
        "seed",
        42,
    )

    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    # --------------------------------------------------------
    # Feature directory
    # --------------------------------------------------------

    feat_dir = Path(cfg.get("feature_dir", "data_cache/features"))

    # --------------------------------------------------------
    # Representations
    # --------------------------------------------------------

    reps = (
        args.reps
        or [
            r
            for r in cfg["representations"]
            if r in (
                "speech",
                "sine_F1F2",
                "sine_F1F2F3",
                "sine_F1",
                "sine_F2",
                "sine_F3",
            )
        ]
    )

    available = []

    for r in reps:

        if (
            feat_dir
            / f"index_{r}.json"
        ).exists():

            available.append(r)

        else:

            print(
                f"Skipping {r}: "
                f"index file not found."
            )

    if not available:

        raise SystemExit(
            "No feature indices found. "
            "Run scripts/extract_features.py first."
        )

    all_results = {}

    # ========================================================
    # REPRESENTATION LOOP
    # ========================================================

    for rep in available:

        print(
            f"\n===== Depression detection: {rep} ====="
        )

        # ----------------------------------------------------
        # Load index
        # ----------------------------------------------------

        items = load_index(
            feat_dir,
            rep,
        )

        # ----------------------------------------------------
        # Train split
        # ----------------------------------------------------

        (
            Xtr,
            Ftr,
            ytr,
            ptr,
        ) = load_split_arrays(
            items,
            "train",
        )

        # ----------------------------------------------------
        # Development split
        # ----------------------------------------------------

        (
            Xdv,
            Fdv,
            ydv,
            pdv,
        ) = load_split_arrays(
            items,
            "dev",
        )

        # ----------------------------------------------------
        # Test split
        # ----------------------------------------------------

        (
            Xte,
            Fte,
            yte,
            pte,
        ) = load_split_arrays(
            items,
            "test",
        )

        if (
            len(ytr) == 0
            or len(yte) == 0
        ):

            print(
                f"Skip {rep}: empty train/test"
            )

            continue

        # ====================================================
        # SPEAKER EMBEDDING DNN
        # ====================================================

        train_loader = DataLoader(
            EmbDataset(
                Xtr,
                ytr,
            ),
            batch_size=cfg["batch_size"],
            shuffle=True,
        )

        val_loader = (
            DataLoader(
                EmbDataset(
                    Xdv,
                    ydv,
                ),
                batch_size=cfg["batch_size"],
            )
            if len(ydv)
            else None
        )

        test_loader = DataLoader(
            EmbDataset(
                Xte,
                yte,
            ),
            batch_size=cfg["batch_size"],
        )

        dnn = DepressionDNN(
            input_dim=Xtr.shape[1]
        )

        dnn, hist_dnn, emb_metrics = (
            train_and_evaluate(
                dnn,
                train_loader,
                val_loader,
                test_loader,
                device,
                cfg["epochs"],
                cfg["learning_rate"],
                cfg["early_stop_patience"],
                pte,
            )
        )

        torch.save(
            dnn.state_dict(),
            Path(cfg["output_dir"])
            / "models"
            / f"dnn_{rep}.pt",
        )

        # ====================================================
        # FVTC DILATED CNN
        # ====================================================

        c = Ftr[0].shape[0]
        d = Ftr[0].shape[1]

        train_loader = DataLoader(
            FVTCDataset(
                Ftr,
                ytr,
            ),
            batch_size=cfg["batch_size"],
            shuffle=True,
            collate_fn=collate_fvtc,
        )

        val_loader = (
            DataLoader(
                FVTCDataset(
                    Fdv,
                    ydv,
                ),
                batch_size=cfg["batch_size"],
                collate_fn=collate_fvtc,
            )
            if len(ydv)
            else None
        )

        test_loader = DataLoader(
            FVTCDataset(
                Fte,
                yte,
            ),
            batch_size=cfg["batch_size"],
            collate_fn=collate_fvtc,
        )

        cnn = DilatedCNN(
            in_channels=c
        )

        cnn, hist_cnn, fvtc_metrics = (
            train_and_evaluate(
                cnn,
                train_loader,
                val_loader,
                test_loader,
                device,
                cfg["epochs"],
                cfg["learning_rate"],
                cfg["early_stop_patience"],
                pte,
            )
        )

        torch.save(
            cnn.state_dict(),
            Path(cfg["output_dir"])
            / "models"
            / f"cnn_{rep}.pt",
        )

        # ====================================================
        # COMBINED MODEL
        # ====================================================

        train_loader = DataLoader(
            CombinedDataset(
                Xtr,
                Ftr,
                ytr,
            ),
            batch_size=cfg["batch_size"],
            shuffle=True,
            collate_fn=collate_combined,
        )

        val_loader = (
            DataLoader(
                CombinedDataset(
                    Xdv,
                    Fdv,
                    ydv,
                ),
                batch_size=cfg["batch_size"],
                collate_fn=collate_combined,
            )
            if len(ydv)
            else None
        )

        test_loader = DataLoader(
            CombinedDataset(
                Xte,
                Fte,
                yte,
            ),
            batch_size=cfg["batch_size"],
            collate_fn=collate_combined,
        )

        comb = CombinedDepressionNet(
            emb_dim=Xtr.shape[1],
            fvtc_channels=c,
            fvtc_delay=d,
        )

        comb, hist_comb, comb_metrics = (
            train_and_evaluate(
                comb,
                train_loader,
                val_loader,
                test_loader,
                device,
                cfg["epochs"],
                cfg["learning_rate"],
                cfg["early_stop_patience"],
                pte,
                combined=True,
            )
        )

        torch.save(
            comb.state_dict(),
            Path(cfg["output_dir"])
            / "models"
            / f"combined_{rep}.pt",
        )

        # ====================================================
        # SAVE RESULTS
        # ====================================================

        all_results[rep] = {

            "spk_emb_dnn": emb_metrics,

            "fvtc_dilated_cnn": fvtc_metrics,

            "combined": comb_metrics,

            "n_train": int(
                len(ytr)
            ),

            "n_dev": int(
                len(ydv)
            ),

            "n_test": int(
                len(yte)
            ),
        }

        print(
            json.dumps(
                all_results[rep],
                indent=2,
            )
        )

    # ========================================================
    # SAVE ALL RESULTS
    # ========================================================

    save_json(
        all_results,
        Path(cfg["output_dir"])
        / "metrics"
        / "depression_results.json",
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()