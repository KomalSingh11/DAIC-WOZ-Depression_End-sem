"""GPU trainer with complete per-epoch logging (used by every new deep-learning experiment).

Mirrors the optimisation of src/train/engine.py (Adam, plain or class-weighted cross-entropy,
l2 on fc1/fc2 weights as Adam weight_decay = 2*lambda, best epoch chosen on dev, patience) and adds:
train/val loss, train/val accuracy, F1(D), F1(C), macro-F1, UAR, learning rate, best epoch and
early-stopping epoch, all saved as JSON so every curve can be re-plotted.

Data are passed as tensors that live on the GPU (the data sets are small), avoiding DataLoader overhead.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import binary_report


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_proba(model, inputs: Sequence[torch.Tensor], bs: int = 1024) -> np.ndarray:
    model.eval()
    n = inputs[0].shape[0]
    out = []
    for i in range(0, n, bs):
        logits = model(*[x[i:i + bs] for x in inputs])
        out.append(torch.softmax(logits.float(), -1).cpu())
    return torch.cat(out).numpy()


def _eval(model, inputs, y, weight) -> Dict[str, float]:
    p = predict_proba(model, inputs)
    yt = y.cpu().numpy()
    loss = float(F.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-12)), y.cpu(),
                            weight=None if weight is None else weight.cpu()))
    rep = binary_report(yt, p.argmax(1), p[:, 1]) if p.shape[1] == 2 else {
        "Acc": float((p.argmax(1) == yt).mean())}
    rep["loss"] = loss
    return rep


def train_logged(model: torch.nn.Module,
                 train_inputs: Sequence[torch.Tensor], y_train: torch.Tensor,
                 val_inputs: Optional[Sequence[torch.Tensor]] = None, y_val: Optional[torch.Tensor] = None,
                 *, epochs: int = 200, lr: float = 3e-5, batch_size: int = 16, patience: int = 50,
                 fc_l2: float = 0.0, class_weights: bool = False, select: str = "MacroF1",
                 scheduler: Optional[str] = None, seed: int = 42, log_every: int = 10,
                 log_fn: Callable[[str], None] = print) -> Dict:
    """Train; return {'history': [...], 'best_epoch', 'stopped_epoch', 'best_val', 'config', 'state'}.

    select: dev metric used for checkpoint selection and early stopping ('MacroF1', 'F1_D', 'UAR', 'loss', 'Acc').
    Ties are broken by lower dev loss."""
    set_seed(seed)
    dev = y_train.device
    n_classes = int(max(int(y_train.max()), int(y_val.max()) if y_val is not None else 0)) + 1
    weight = None
    if class_weights:
        cnt = torch.bincount(y_train, minlength=n_classes).float()
        weight = (cnt.sum() / (n_classes * cnt.clamp_min(1))).to(dev)
    fc, other = [], []
    for name, p in model.named_parameters():
        (fc if (fc_l2 > 0 and name.endswith(("fc1.weight", "fc2.weight"))) else other).append(p)
    groups = [{"params": other, "weight_decay": 0.0}]
    if fc:
        groups.append({"params": fc, "weight_decay": 2.0 * fc_l2})
    opt = torch.optim.Adam(groups, lr=lr)
    sched = None
    if scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
    elif scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = y_train.shape[0]
    hist: List[Dict] = []
    best, best_ep, best_loss, bad, best_state = -np.inf, 0, np.inf, 0, None
    sign = -1.0 if select == "loss" else 1.0
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(seed)
    stopped = epochs
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(dev)
        run_loss, run_correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if idx.numel() < 2 and any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()):
                continue  # BatchNorm cannot train on a single sample
            logits = model(*[x[idx] for x in train_inputs])
            loss = F.cross_entropy(logits, y_train[idx], weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += float(loss) * idx.numel()
            run_correct += int((logits.argmax(1) == y_train[idx]).sum())
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"],
               "train_loss_running": run_loss / n, "train_acc_running": run_correct / n}
        tr = _eval(model, train_inputs, y_train, weight)
        rec.update({f"train_{k}": v for k, v in tr.items() if k != "n"})
        if val_inputs is not None:
            va = _eval(model, val_inputs, y_val, weight)
            rec.update({f"val_{k}": v for k, v in va.items() if k != "n"})
            score = sign * va[select]
            if score > best + 1e-9 or (abs(score - best) <= 1e-9 and va["loss"] < best_loss):
                best, best_ep, best_loss, bad = score, ep, va["loss"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if sched is not None:
                sched.step(va["loss"]) if scheduler == "plateau" else sched.step()
        elif sched is not None and scheduler == "cosine":
            sched.step()
        hist.append(rec)
        if log_every and (ep % log_every == 0 or ep == 1):
            msg = f"ep {ep:3d} lr {rec['lr']:.1e} | train loss {rec['train_loss']:.4f} acc {rec['train_Acc']:.3f}"
            if val_inputs is not None:
                msg += (f" | val loss {rec['val_loss']:.4f} acc {rec['val_Acc']:.3f}"
                        f" F1D {rec.get('val_F1_D', float('nan')):.3f} macroF1 {rec.get('val_MacroF1', float('nan')):.3f}")
            log_fn(msg)
        if val_inputs is not None and bad >= patience:
            stopped = ep
            log_fn(f"early stop at epoch {ep} (best epoch {best_ep}, dev {select}={sign*best:.4f})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_ep = len(hist)
    return {"history": hist, "best_epoch": best_ep, "stopped_epoch": stopped if stopped < epochs else len(hist),
            "early_stopped": stopped < epochs, "best_val": (sign * best) if val_inputs is not None else None,
            "select": select, "seconds": time.time() - t0,
            "config": dict(epochs=epochs, lr=lr, batch_size=batch_size, patience=patience, fc_l2=fc_l2,
                           class_weights=class_weights, select=select, scheduler=scheduler, seed=seed)}


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
