"""Speaker-invariant trainer for Stage 3 (adversarial speaker loss with a gradient-reversal layer).

Same optimisation as experiments/common/trainer.py:train_logged (Adam, class-weighted CE, l2 on fc1/fc2 weights, the
same shuffling generator, the same per-epoch train/dev evaluation and tie rule) with two additions:

  * adversary (optional): a speaker classifier  h -> Linear(d,128) -> ReLU -> Linear(128, n_train_speakers)  on the
    model's last hidden layer h, attached through a gradient-reversal layer (Ganin & Lempitsky 2015). Loss per batch:
        CE_depression(y) + CE_speaker(GRL_lam(h))
    The adversary itself learns at full strength; the encoder receives  -lam_t * d CE_speaker / d h.
    lam_t = lam * min(1, epoch / warmup)  (linear warm-up).
  * min_epoch: epochs before min_epoch are not eligible as checkpoint and do not count towards patience.
    With adversary=None and min_epoch=1 the loop is identical to train_logged (checked by check_equivalence.py).

Extra per-epoch history fields: adv_lambda, train_adv_loss_running, train_spk_acc_running (adversary accuracy on the
training batches, chance = 1/n_train_speakers).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common.trainer import _eval, set_seed


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class SINet(nn.Module):
    """Wraps the unchanged Stage 2 networks and exposes their last hidden layer h."""

    def __init__(self, base: nn.Module, kind: str):
        super().__init__()
        self.base, self.kind = base, kind

    def hid(self, *x):
        b = self.base
        if self.kind == "dnn":
            h = b.embed(x[0]); return b.net[-1](h), h
        if self.kind == "cnn":
            h = b._features(x[0]); return b.classifier(h), h
        h = torch.cat([b.dnn(x[0]), b.cnn.embed(x[1])], dim=-1)
        return b.out(h), h

    def forward(self, *x):
        return self.hid(*x)[0]

    @property
    def hdim(self):
        return {"dnn": 128, "cnn": 32, "combined": 160}[self.kind]


def train_si(model: SINet, train_inputs: Sequence[torch.Tensor], y_train: torch.Tensor, spk_train: Optional[torch.Tensor],
             val_inputs: Sequence[torch.Tensor], y_val: torch.Tensor, *, adv_lambda: float = 0.0, warmup: int = 20,
             min_epoch: int = 1, epochs: int = 200, lr: float = 1e-5, batch_size: int = 16, patience: int = 50,
             fc_l2: float = 0.0, class_weights: bool = True, select: str = "UAR", seed: int = 42, log_every: int = 10,
             log_fn: Callable[[str], None] = print) -> Dict:
    set_seed(seed)
    dev = y_train.device
    n_classes = 2
    weight = None
    if class_weights:
        cnt = torch.bincount(y_train, minlength=n_classes).float()
        weight = (cnt.sum() / (n_classes * cnt.clamp_min(1))).to(dev)
    adversary = None
    if adv_lambda > 0:
        n_spk = int(spk_train.max()) + 1
        adversary = nn.Sequential(nn.Linear(model.hdim, 128), nn.ReLU(), nn.Linear(128, n_spk)).to(dev)
    fc, other = [], []
    for name, p in model.named_parameters():
        (fc if (fc_l2 > 0 and name.endswith(("fc1.weight", "fc2.weight"))) else other).append(p)
    groups = [{"params": other, "weight_decay": 0.0}]
    if fc:
        groups.append({"params": fc, "weight_decay": 2.0 * fc_l2})
    if adversary is not None:
        groups.append({"params": list(adversary.parameters()), "weight_decay": 0.0})
    opt = torch.optim.Adam(groups, lr=lr)

    n = y_train.shape[0]
    hist: List[Dict] = []
    best, best_ep, best_loss, bad, best_state = -np.inf, 0, np.inf, 0, None
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(seed)
    stopped = epochs
    has_bn = any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())
    for ep in range(1, epochs + 1):
        model.train()
        if adversary is not None:
            adversary.train()
        lam_t = adv_lambda * min(1.0, ep / warmup) if adversary is not None else 0.0
        perm = torch.randperm(n, generator=g).to(dev)
        run_loss, run_correct, run_adv, run_spk = 0.0, 0, 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if idx.numel() < 2 and has_bn:
                continue
            logits, h = model.hid(*[x[idx] for x in train_inputs])
            loss = F.cross_entropy(logits, y_train[idx], weight=weight)
            total = loss
            if adversary is not None:
                sl = adversary(_GRL.apply(h, lam_t))
                aloss = F.cross_entropy(sl, spk_train[idx])
                total = loss + aloss
                run_adv += float(aloss) * idx.numel()
                run_spk += int((sl.argmax(1) == spk_train[idx]).sum())
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            run_loss += float(loss) * idx.numel()
            run_correct += int((logits.argmax(1) == y_train[idx]).sum())
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"],
               "train_loss_running": run_loss / n, "train_acc_running": run_correct / n}
        if adversary is not None:
            rec.update(adv_lambda=lam_t, train_adv_loss_running=run_adv / n, train_spk_acc_running=run_spk / n)
        tr = _eval(model, train_inputs, y_train, weight)
        rec.update({f"train_{k}": v for k, v in tr.items() if k != "n"})
        va = _eval(model, val_inputs, y_val, weight)
        rec.update({f"val_{k}": v for k, v in va.items() if k != "n"})
        if ep >= min_epoch:
            score = va[select]
            if score > best + 1e-9 or (abs(score - best) <= 1e-9 and va["loss"] < best_loss):
                best, best_ep, best_loss, bad = score, ep, va["loss"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        hist.append(rec)
        if log_every and (ep % log_every == 0 or ep == 1):
            msg = (f"ep {ep:3d} | train loss {rec['train_loss']:.4f} acc {rec['train_Acc']:.3f} | val loss "
                   f"{rec['val_loss']:.4f} UAR {rec['val_UAR']:.3f} F1D {rec['val_F1_D']:.3f}")
            if adversary is not None:
                msg += f" | lam {lam_t:.2f} spk acc {rec['train_spk_acc_running']:.3f}"
            log_fn(msg)
        if bad >= patience:
            stopped = ep
            log_fn(f"early stop at epoch {ep} (best epoch {best_ep}, dev {select}={best:.4f})")
            break
    model.load_state_dict(best_state)
    return {"history": hist, "best_epoch": best_ep, "stopped_epoch": stopped if stopped < epochs else len(hist),
            "early_stopped": stopped < epochs, "best_val": best, "select": select, "seconds": time.time() - t0,
            "config": dict(epochs=epochs, lr=lr, batch_size=batch_size, patience=patience, fc_l2=fc_l2,
                           class_weights=class_weights, select=select, seed=seed, adv_lambda=adv_lambda,
                           warmup=warmup, min_epoch=min_epoch)}
