"""STEP 10 - dev-set-only learning-rate search for the FVTC dilated CNN.

The grid also covers the strength of the l2 penalty on the two FC layers (see Step 10b in the chat).

Huang et al. (ICASSP 2020, Sec. 4.2) tune the learning rate over {1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6}
and the dropout over {0.2, 0.3, 0.4} for every new setting. Their best DAIC-WOZ value (3e-5) was found
for whole-file FVTC and batch 107, which is not our setting (5 s segments, batch 16), so the CNN
needs its own search. Here the CNN is trained on TRAIN and judged on DEV only.
The TEST split is never loaded.

Usage (from project root):
    python -u scripts/tune_cnn.py --config config.yaml --rep speech --lrs 1e-3 3e-4 1e-4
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
from src.models.networks import DilatedCNN  # noqa: E402
from src.train.engine import FVTCDataset, collate_fvtc, predict, train_classifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--rep", default="speech")
    ap.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-4])
    ap.add_argument("--l2", nargs="+", type=float, default=[0.0, 1e-3],
                    help="lambda of the l2 penalty on the two FC layers (Huang: 0.01)")
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15, help="shorter than Huang's 50, to keep the search fast")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fvtc-variant", choices=["saved", "centered"], default="saved",
                    help="saved = FVTC exactly as cached (Eq. 1 on zero-filled tracks); "
                         "centered = per-segment mean of each formant removed first (diagnostic alternative)")
    ap.add_argument("--class-weights", choices=["config", "on", "off"], default="config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    if args.class_weights == "config":
        engine.USE_CLASS_WEIGHTS = bool(cfg.get("use_class_weights", True))
    else:
        engine.USE_CLASS_WEIGHTS = args.class_weights == "on"
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    bs = args.batch_size or cfg["batch_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    items = rd.load_index(Path(cfg["cache_dir"]) / "features", args.rep)
    _, Ftr, ytr, _ = rd.load_split_arrays(items, "train")
    _, Fdv, ydv, pdv = rd.load_split_arrays(items, "dev")
    if args.fvtc_variant == "centered":
        from diagnose_fvtc import centered_fvtc  # same folder

        max_delay = int(cfg["fvtc"]["max_delay"])

        def rebuild(split):
            return [centered_fvtc(np.load(it["path"])["formants"], max_delay)
                    for it in items if it["split"] == split]

        Ftr, Fdv = rebuild("train"), rebuild("dev")
        print("FVTC variant: centered (recomputed from the cached formants)")
    c = Ftr[0].shape[0]
    d = Ftr[0].shape[1]
    print(f"rep={args.rep} train={len(ytr)} dev={len(ydv)} fvtc=({c},{d}) batch={bs} "
          f"class_weights={engine.USE_CLASS_WEIGHTS} dropout={args.dropout} seed={seed}")

    dev_control = float((ydv == 0).mean())
    print(f"dev reference: majority(all control) acc={dev_control:.3f}  macro-F1={(0 + 2 * dev_control / (1 + dev_control)) / 2:.3f}")

    results = []
    for l2 in args.l2:
        for lr in args.lrs:
            print(f"\n######## l2={l2:g}  lr={lr:g} ########")
            engine.FC_L2_LAMBDA = l2
            rd.set_seed(seed)
            tl = DataLoader(FVTCDataset(Ftr, ytr), batch_size=bs, shuffle=True, collate_fn=collate_fvtc)
            vl = DataLoader(FVTCDataset(Fdv, ydv), batch_size=bs, collate_fn=collate_fvtc)
            model = DilatedCNN(c, dropout=args.dropout, n_delays=d)
            model, hist = train_classifier(model, tl, vl, args.epochs, lr, device, args.patience)
            y, p, _ = predict(model, vl, device)
            m = rd.eval_pack(y, p, pdv)
            s, q = m["segment_level"], m["participant_level"]
            macro = 0.5 * (s["F1_D"] + s["F1_C"])
            n_ep = len(hist["history"])
            results.append({"lr": lr, "l2": l2, "dropout": args.dropout, "epochs_run": n_ep,
                            "dev": m, "dev_macro_F1_segment": macro})
            print(f">>> l2={l2:g} lr={lr:g}  DEV segment: F1_D={s['F1_D']:.3f} F1_C={s['F1_C']:.3f} "
                  f"Acc={s['Acc']:.3f} macro={macro:.3f} | participant: F1_D={q['F1_D']:.3f} "
                  f"F1_C={q['F1_C']:.3f} Acc={q['Acc']:.3f}")

    print("\n" + "=" * 86)
    print(f"{'l2':>8s} {'lr':>8s} {'epochs':>7s} {'seg F1_D':>9s} {'seg F1_C':>9s} {'seg Acc':>8s} {'macro':>7s}")
    for r in results:
        s = r["dev"]["segment_level"]
        print(f"{r['l2']:8g} {r['lr']:8g} {r['epochs_run']:7d} {s['F1_D']:9.3f} {s['F1_C']:9.3f} "
              f"{s['Acc']:8.3f} {r['dev_macro_F1_segment']:7.3f}")
    out = Path(cfg["output_dir"]) / "metrics" / f"tune_cnn_{args.rep}_{args.fvtc_variant}.json"
    json.dump(results, open(out, "w"), indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()