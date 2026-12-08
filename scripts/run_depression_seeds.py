"""STEP 15 - depression detection with several random seeds -> mean +- std on the TEST set.

Trains, for every representation and seed, the three models of the main paper:
  dnn      speaker-embedding DNN                    (Table 2, "Spk-Emb")
  cnn      FVTC dilated CNN (Huang et al.)          (Table 2, "FVTC-Formants")
  combined DNN branch + CNN branch -> 2 units       (Table 3, Fig. 2)
The epoch is chosen on DEV (macro-F1); TEST is used only for the final numbers.

Usage (from project root):
    python -u scripts/run_depression_seeds.py --config config.yaml --reps speech sine_F1F2F3 \
        --seeds 42 43 44 --fvtc-variant centered --tag centered
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_depression as rd  # noqa: E402
import src.train.engine as engine  # noqa: E402
from src.config import ensure_dirs, load_config  # noqa: E402
from src.models.networks import CombinedDepressionNet, DepressionDNN, DilatedCNN  # noqa: E402
from src.train.engine import (  # noqa: E402
    CombinedDataset,
    EmbDataset,
    FVTCDataset,
    collate_combined,
    collate_fvtc,
)

METRICS = ("F1_D", "F1_C", "Acc")


def rebuild_centered(items, split, max_delay):
    from diagnose_fvtc import centered_fvtc  # same folder

    return [centered_fvtc(np.load(it["path"])["formants"], max_delay) for it in items if it["split"] == split]


def make_loaders(kind, E, F, y, bs, shuffle):
    if kind == "dnn":
        return DataLoader(EmbDataset(E, y), batch_size=bs, shuffle=shuffle)
    if kind == "cnn":
        return DataLoader(FVTCDataset(F, y), batch_size=bs, shuffle=shuffle, collate_fn=collate_fvtc)
    return DataLoader(CombinedDataset(E, F, y), batch_size=bs, shuffle=shuffle, collate_fn=collate_combined)


def summarise(runs):
    """runs: list of eval_pack dicts -> {level: {metric: (mean, std)}}"""
    out = {}
    for level in ("segment_level", "participant_level"):
        out[level] = {}
        for m in METRICS:
            v = np.array([r[level][m] for r in runs], dtype=float)
            out[level][m] = (float(v.mean()), float(v.std(ddof=0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--reps", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=["dnn", "cnn", "combined"], choices=["dnn", "cnn", "combined"])
    ap.add_argument("--fvtc-variant", choices=["saved", "centered"], default="saved")
    ap.add_argument("--class-weights", choices=["config", "on", "off"], default="config")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs (quick tests)")
    ap.add_argument("--lr", type=float, default=None, help="override config learning_rate")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    engine.USE_CLASS_WEIGHTS = (
        bool(cfg.get("use_class_weights", True)) if args.class_weights == "config" else args.class_weights == "on"
    )
    engine.FC_L2_LAMBDA = float(cfg.get("fc_l2_lambda", 0.01))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or cfg["epochs"]
    lr = args.lr or cfg["learning_rate"]
    bs = cfg["batch_size"]
    patience = cfg["early_stop_patience"]
    max_delay = int(cfg["fvtc"]["max_delay"])
    feat_dir = Path(cfg["cache_dir"]) / "features"
    reps = args.reps or list(cfg["representations"])
    print(f"device={device} epochs={epochs} lr={lr:g} batch={bs} patience={patience} seeds={args.seeds} "
          f"fvtc={args.fvtc_variant} class_weights={engine.USE_CLASS_WEIGHTS} l2={engine.FC_L2_LAMBDA}")

    out_path = Path(cfg["output_dir"]) / "metrics" / f"depression_seeds_{args.tag}.json"
    all_out = {"settings": {"epochs": epochs, "lr": lr, "seeds": args.seeds, "fvtc_variant": args.fvtc_variant,
                            "class_weights": engine.USE_CLASS_WEIGHTS, "fc_l2": engine.FC_L2_LAMBDA,
                            "select_metric": "macro_f1 on dev"}, "reps": {}}

    for rep in reps:
        if not (feat_dir / f"index_{rep}.json").exists():
            print(f"skip {rep}: no index")
            continue
        print(f"\n################ {rep} ################", flush=True)
        items = rd.load_index(feat_dir, rep)
        Etr, Ftr, ytr, _ = rd.load_split_arrays(items, "train")
        Edv, Fdv, ydv, _ = rd.load_split_arrays(items, "dev")
        Ete, Fte, yte, pte = rd.load_split_arrays(items, "test")
        if args.fvtc_variant == "centered":
            print("computing centered FVTC from cached formants ...", flush=True)
            Ftr = rebuild_centered(items, "train", max_delay)
            Fdv = rebuild_centered(items, "dev", max_delay)
            Fte = rebuild_centered(items, "test", max_delay)
        c, d = Ftr[0].shape
        print(f"train={len(ytr)} dev={len(ydv)} test={len(yte)} fvtc=({c},{d}); "
              f"test majority acc={(yte == 0).mean():.3f}", flush=True)

        per_model = {m: [] for m in args.models}
        for seed in args.seeds:
            for kind in args.models:
                print(f"\n--- {rep} | {kind} | seed {seed} ---", flush=True)
                rd.set_seed(seed)
                tl = make_loaders(kind, Etr, Ftr, ytr, bs, True)
                vl = make_loaders(kind, Edv, Fdv, ydv, bs, False)
                te = make_loaders(kind, Ete, Fte, yte, bs, False)
                if kind == "dnn":
                    model = DepressionDNN(input_dim=Etr.shape[1])
                elif kind == "cnn":
                    model = DilatedCNN(c, n_delays=d)
                else:
                    model = CombinedDepressionNet(emb_dim=Etr.shape[1], fvtc_channels=c, fvtc_delay=d)
                _, hist, metrics = rd.train_and_evaluate(
                    model, tl, vl, te, device, epochs, lr, patience, pte, combined=(kind == "combined"))
                s, q = metrics["segment_level"], metrics["participant_level"]
                print(f">>> TEST {rep} {kind} seed={seed} | segment F1_D={s['F1_D']:.3f} F1_C={s['F1_C']:.3f} "
                      f"Acc={s['Acc']:.3f} | participant F1_D={q['F1_D']:.3f} F1_C={q['F1_C']:.3f} Acc={q['Acc']:.3f}",
                      flush=True)
                metrics["seed"] = seed
                metrics["epochs_run"] = len(hist["history"])
                per_model[kind].append(metrics)
            all_out["reps"][rep] = {"per_seed": per_model, "summary": {k: summarise(v) for k, v in per_model.items() if v}}
            json.dump(all_out, open(out_path, "w"), indent=2)

        print(f"\n=== {rep}: TEST mean +- std over {len(args.seeds)} seeds ===")
        print(f"{'model':9s} | {'seg F1_D':>13s} {'seg F1_C':>13s} {'seg Acc':>13s} | {'part F1_D':>13s} {'part F1_C':>13s} {'part Acc':>13s}")
        for kind, s in all_out["reps"][rep]["summary"].items():
            f = lambda lv, m: f"{s[lv][m][0]:.3f}+-{s[lv][m][1]:.3f}"
            print(f"{kind:9s} | {f('segment_level','F1_D'):>13s} {f('segment_level','F1_C'):>13s} {f('segment_level','Acc'):>13s} | "
                  f"{f('participant_level','F1_D'):>13s} {f('participant_level','F1_C'):>13s} {f('participant_level','Acc'):>13s}",
                  flush=True)
    print("\nsaved:", out_path)


if __name__ == "__main__":
    main()
