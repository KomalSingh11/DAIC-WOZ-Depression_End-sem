"""Main paper Tables 2 and 3 re-run on GPU with complete training logs.

Same protocol as scripts/run_depression_seeds.py (ASSUMPTIONS.md §7-8): rule-E segments, official splits,
Adam lr 3e-5, batch 16, <=200 epochs, patience 50, l2 0.01 on the CNN FC layers, no class weights,
checkpoint chosen by dev macro-F1, FVTC 'centered' variant (or 'literal' = cached matrices).
New: 5 seeds, per-epoch train/val loss/acc/F1/UAR/lr histories, test probabilities, checkpoints.

    python experiments/main_paper/run_depression_logged.py --rep speech --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from experiments.common.data import load_cached_features, run_dir, segment_table
from experiments.common.metrics import aggregate_participants, binary_report
from experiments.common.trainer import predict_proba, save_json, set_seed, train_logged
from src.models.networks import CombinedDepressionNet, DepressionDNN, DilatedCNN


def centered_fvtc_all(formants, max_delay=100):
    from diagnose_fvtc import centered_fvtc
    return np.stack([centered_fvtc(f, max_delay) for f in formants]).astype(np.float32)


def load_rep(rep: str, variant: str, cache: Path):
    f = cache / f"{rep}_{variant}.npz"
    if f.exists():
        d = np.load(f)
        return d["E"], d["F"], d["present"]
    d = load_cached_features(rep, keys=("embedding", "fvtc", "formants"))
    E = d["embedding"].astype(np.float32)
    if variant == "literal":
        F = d["fvtc"].astype(np.float32)
    else:
        F = centered_fvtc_all([x if x is not None else np.zeros((2, 3)) for x in d["formants"]])
    np.savez(f, E=E, F=F, present=d["present"])
    return E, F, d["present"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--models", nargs="+", default=["dnn", "cnn", "combined"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--fvtc-variant", choices=["centered", "literal"], default="centered")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--select", default="MacroF1")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    out = run_dir("main_paper")
    cache = out / "cache"; cache.mkdir(exist_ok=True)
    log = open(out / "logs" / f"depression_{args.tag}_{args.rep}.log", "a")

    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    df = segment_table()
    E, F, present = load_rep(args.rep, args.fvtc_variant, cache)
    P(f"{args.rep}: {present.sum()}/{len(present)} segments have features; args={vars(args)}")
    dev = torch.device("cuda")
    m = {s: (df.split.values == s) & present for s in ("train", "dev", "test")}
    T = lambda a: torch.tensor(a, device=dev)
    data = {s: dict(E=T(E[m[s]]), F=T(F[m[s]]), y=T(df.label.values[m[s]]).long(), pid=df.pid.values[m[s]])
            for s in m}
    # standardise nothing: the original pipeline fed raw embeddings / correlations (kept identical)

    for kind in args.models:
        for seed in args.seeds:
            name = f"{args.tag}_{args.rep}_{kind}_s{seed}"
            res_path = out / "metrics" / "runs" / f"{name}.json"
            if res_path.exists():
                P(f"skip {name} (exists)"); continue
            set_seed(seed)
            if kind == "dnn":
                model, key = DepressionDNN(E.shape[1]), ("E",)
            elif kind == "cnn":
                model, key = DilatedCNN(F.shape[1], n_delays=F.shape[2]), ("F",)
            else:
                model, key = CombinedDepressionNet(E.shape[1], F.shape[1], F.shape[2]), ("E", "F")
            model = model.to(dev)
            P(f"--- {name} ---")
            r = train_logged(model, [data["train"][k] for k in key], data["train"]["y"],
                             [data["dev"][k] for k in key], data["dev"]["y"],
                             epochs=args.epochs, lr=args.lr, batch_size=args.batch, patience=args.patience,
                             fc_l2=0.01, class_weights=args.class_weights, select=args.select, seed=seed, log_fn=P)
            res = {"rep": args.rep, "model": kind, "seed": seed, "fvtc_variant": args.fvtc_variant, **r}
            for s in ("dev", "test"):
                p = predict_proba(model, [data[s][k] for k in key])[:, 1]
                y = data[s]["y"].cpu().numpy()
                seg = binary_report(y, (p >= 0.5).astype(int), p)
                pids, yt, ys, ymean, yvote = aggregate_participants(data[s]["pid"], y, p)
                res[s] = {"segment": seg, "participant_vote": binary_report(yt, yvote, ys),
                          "participant_meanprob": binary_report(yt, ymean, ys)}
                res[f"{s}_pred"] = {"pid": data[s]["pid"].tolist(), "y": y.tolist(), "p": np.round(p, 5).tolist()}
            t = res["test"]
            P(f">>> TEST {name} best_ep={r['best_epoch']} | seg F1D {t['segment']['F1_D']:.3f} F1C {t['segment']['F1_C']:.3f} "
              f"Acc {t['segment']['Acc']:.3f} UAR {t['segment']['UAR']:.3f} | part(vote) F1D {t['participant_vote']['F1_D']:.3f} "
              f"Acc {t['participant_vote']['Acc']:.3f}")
            torch.save(model.state_dict(), out / "checkpoints" / f"{name}.pt")
            save_json(res, res_path)


if __name__ == "__main__":
    main()
