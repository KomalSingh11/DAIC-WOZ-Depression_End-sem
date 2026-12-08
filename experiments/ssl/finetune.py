"""(Separate experiment) Fine-tuning a pretrained SSL model for segment-level depression detection.

Model: <checkpoint> transformer + mean-pooling + linear head (2 classes). The convolutional feature encoder is frozen;
the transformer and head are trained with AdamW (lr 2e-5 transformer / 1e-3 head), linear warm-up 10 % then linear decay,
class-weighted cross-entropy, batch 16, fp16 autocast, up to --epochs epochs, checkpoint = best dev macro-F1,
patience 3 epochs. Per-epoch history (train/val loss, accuracy, F1(D), macro-F1, UAR, lr) is saved like every other
deep-learning run, plus per-step training loss.

    python experiments/ssl/finetune.py --model wavlm --seed 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from experiments.common.data import RESULTS, cut_segment, load_participant_audio, load_segments, segment_table
from experiments.common.metrics import aggregate_participants, binary_report
from experiments.common.trainer import save_json, set_seed
from experiments.ssl.extract_ssl import MODELS

OUT = RESULTS / "ssl" / "finetune"


def all_speech():
    segs = load_segments()
    W = np.zeros((len(segs), 80000), np.float32)
    cur, audio = None, None
    for i, s in enumerate(segs):
        if s["participant_id"] != cur:
            cur = s["participant_id"]; audio = load_participant_audio(cur)
        w = cut_segment(audio, s)[:80000]
        W[i, :len(w)] = w
    return W


class Clf(torch.nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(ckpt, dtype=torch.float32)
        self.enc.feature_extractor._freeze_parameters()
        self.enc.gradient_checkpointing_enable()
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, x):
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)   # per-utterance normalisation
        h = self.enc(x).last_hidden_state
        return self.head(h.mean(1))


@torch.no_grad()
def proba(model, W, bs=16):
    model.eval(); out = []
    for i in range(0, len(W), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(torch.from_numpy(W[i:i + bs]).cuda()).float(), -1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wavlm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.model}_s{a.seed}"
    log = open(OUT / f"{name}.log", "a")
    P = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    set_seed(a.seed)
    df = segment_table()
    sp = {s: df.split.values == s for s in ("train", "dev", "test")}
    y = df.label.values
    W = all_speech()
    Wtr, ytr = W[sp["train"]], y[sp["train"]]
    model = Clf(MODELS[a.model][0]).cuda()
    cnt = np.bincount(ytr); wts = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32).cuda()
    opt = torch.optim.AdamW([{"params": [p for p in model.enc.parameters() if p.requires_grad], "lr": 2e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    bs, accum = 16, 2          # effective batch 16 = 2 micro-batches of 8 (fits next to other GPU jobs)
    mb = bs // accum
    steps = a.epochs * int(np.ceil(len(Wtr) / bs)); warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if s < warm else max(0.0, (steps - s) / (steps - warm)))
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(a.seed)
    hist, step_loss, best, best_ep, bad, t0 = [], [], -1, 0, 0, time.time()
    stopped = a.epochs
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(len(Wtr)); run = 0.0; corr = 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            lv = 0.0                                   # batch loss = sum of the scaled micro-batch losses
            for j in range(0, len(idx), mb):
                sub_i = idx[j:j + mb]
                x = torch.from_numpy(Wtr[sub_i]).cuda(); t = torch.from_numpy(ytr[sub_i]).long().cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss_j = F.cross_entropy(logits.float(), t, weight=wts) * len(sub_i) / len(idx)
                scaler.scale(loss_j).backward()
                corr += int((logits.argmax(1) == t).sum())
                lv += float(loss_j.detach())
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += lv * len(idx); step_loss.append(lv)
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss_running": run / len(Wtr), "train_acc_running": corr / len(Wtr)}
        # train metrics on a fixed 2000-segment subset (eval mode) to save time; dev on all segments
        sub = np.sort(np.random.default_rng(0).choice(len(Wtr), 2000, replace=False))
        for part, Wp, yp in [("train", Wtr[sub], ytr[sub]), ("val", W[sp["dev"]], y[sp["dev"]])]:
            p = proba(model, Wp)
            rep = binary_report(yp, p.argmax(1), p[:, 1])
            rep["loss"] = float(F.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-12)), torch.from_numpy(yp).long(), weight=wts.cpu()))
            rec.update({f"{part}_{k}": v for k, v in rep.items() if k != "n"})
        hist.append(rec)
        P(f"ep {ep} lr {rec['lr']:.2e} | train loss {rec['train_loss']:.3f} acc {rec['train_Acc']:.3f} | val loss {rec['val_loss']:.3f} "
          f"acc {rec['val_Acc']:.3f} F1D {rec['val_F1_D']:.3f} macroF1 {rec['val_MacroF1']:.3f} UAR {rec['val_UAR']:.3f} ({time.time()-t0:.0f}s)")
        if rec["val_MacroF1"] > best:
            best, best_ep, bad = rec["val_MacroF1"], ep, 0
            torch.save(model.state_dict(), OUT / f"{name}.pt")
        else:
            bad += 1
            if bad >= a.patience:
                stopped = ep; P(f"early stop at {ep}"); break
    model.load_state_dict(torch.load(OUT / f"{name}.pt"))
    res = {"model": a.model, "checkpoint": MODELS[a.model][0], "seed": a.seed, "history": hist, "step_loss": step_loss,
           "best_epoch": best_ep, "stopped_epoch": stopped if stopped < a.epochs else len(hist), "early_stopped": stopped < a.epochs,
           "best_val": best, "seconds": time.time() - t0, "peak_gpu_GB": torch.cuda.max_memory_allocated() / 1e9}
    for s in ("dev", "test"):
        p = proba(model, W[sp[s]])[:, 1]
        _, yt, ys, ym, _ = aggregate_participants(df.pid.values[sp[s]], y[sp[s]], p)
        res[s] = {"segment": binary_report(y[sp[s]], (p >= .5).astype(int), p), "participant": binary_report(yt, ym, ys)}
        res[f"{s}_p"] = np.round(p, 5).tolist()
    P(f"TEST seg {res['test']['segment']} | part {res['test']['participant']}")
    save_json(res, OUT / f"{name}.json")


if __name__ == "__main__":
    main()
