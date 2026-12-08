"""Pre-run checks for Stage 3 (no test data touched).

1. trainer_si.train_si with adversary off and min_epoch=1 reproduces experiments/common/trainer.py:train_logged exactly
   (same per-epoch history, best epoch) for the DNN and the CNN (BatchNorm) — 15 epochs, speech, seed 42.
2. Adversarial smoke test (5 epochs, lam 1.0): finite losses, adversary accuracy recorded, GRL sign check
   (encoder gradient of the speaker loss is reversed and scaled by lam).
3. Per-speaker normalisation: every participant's features have mean ~0 / std ~1 per dimension.
Writes results/stage3_speaker_invariant/checks/equivalence.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import torch

from experiments.common.trainer import set_seed, train_logged
from experiments.stage3 import run_si as R
from experiments.stage3.trainer_si import _GRL, train_si

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
out = {}
data = R.get_data("speech", False)
kw = dict(epochs=15, patience=50, batch_size=16, fc_l2=0.01, class_weights=True, select="UAR", seed=42, log_fn=lambda s: None)
for kind in ("dnn", "cnn"):
    set_seed(42); m1, key = R.S2.make_model(kind, data); m1 = m1.cuda()
    a = train_logged(m1, [data["train"][k] for k in key], data["train"]["y"], [data["dev"][k] for k in key], data["dev"]["y"],
                     lr=1e-4, **kw)
    set_seed(42); m2, _ = R.make_model(kind, data); m2 = m2.cuda()
    b = train_si(m2, [data["train"][k] for k in key], data["train"]["y"], None, [data["dev"][k] for k in key], data["dev"]["y"],
                 adv_lambda=0.0, min_epoch=1, lr=1e-4, **kw)
    keys = [k for k in a["history"][0] if k != "lr"]
    diff = max(abs(x[k] - y[k]) for x, y in zip(a["history"], b["history"]) for k in keys)
    out[f"equivalence_{kind}"] = dict(max_abs_history_diff=diff, best_epoch=(a["best_epoch"], b["best_epoch"]),
                                      passed=bool(diff == 0 and a["best_epoch"] == b["best_epoch"]))
set_seed(42); m, key = R.make_model("combined", data); m = m.cuda()
r = train_si(m, [data["train"][k] for k in key], data["train"]["y"], data["train"]["spk"], [data["dev"][k] for k in key],
             data["dev"]["y"], adv_lambda=1.0, warmup=2, min_epoch=1, epochs=5, patience=50, batch_size=16, fc_l2=0.01,
             class_weights=True, select="UAR", seed=42, log_fn=lambda s: None)
h = r["history"]
out["adv_smoke"] = dict(spk_acc=[e["train_spk_acc_running"] for e in h], lam=[e["adv_lambda"] for e in h],
                        finite=bool(all(np.isfinite(e["train_adv_loss_running"]) for e in h)),
                        n_train_speakers=int(data["train"]["spk"].max()) + 1)
x = torch.randn(4, 3, requires_grad=True)
_GRL.apply(x, 0.3).sum().backward()
out["grl_grad"] = dict(value=float(x.grad[0, 0]), passed=bool(torch.allclose(x.grad, torch.full_like(x.grad, -0.3))))
d = R.get_data("sine_F1", True)
E0, F0, pr = R.S2.load_inputs("pyin", "sine_F1")
df = R.S2.__dict__.get("segment_table") or __import__("experiments.common.data", fromlist=["x"]).segment_table
df = df()
dev, n_const, n_tiny, const_ok = [], 0, 0, True
for s in ("train", "dev", "test"):
    m = (df.split.values == s) & pr
    for X, Xn in ((E0[m], d[s]["E"].cpu().numpy()), (F0[m].reshape(m.sum(), -1), d[s]["F"].cpu().numpy().reshape(m.sum(), -1))):
        pid = d[s]["pid"]
        for q in np.unique(pid):
            raw, z = X[pid == q], Xn[pid == q]
            sd = raw.std(0)
            c = sd == 0                             # constant for this speaker (e.g. ReLU-zero d-vector dims) -> 0
            t = (sd > 0) & (sd <= 1e-4)             # near-constant: eps 1e-6 dominates -> shrunk, std < 1
            v = sd > 1e-4
            n_const += int(c.sum()); n_tiny += int(t.sum())
            const_ok &= bool(np.all(z[:, c] == 0)) and bool(np.all(z[:, t].std(0) <= 1 + 1e-3))
            if v.any():
                dev.append(max(np.abs(z[:, v].mean(0)).max(), np.abs(z[:, v].std(0) - 1).max()))
out["psn"] = dict(max_dev_from_mean0_std1_where_sd_gt_1em4=float(max(dev)), constant_dims_total=n_const,
                  near_constant_dims_total=n_tiny, constant_and_near_constant_ok=const_ok,
                  passed=bool(max(dev) < 1e-2 and const_ok))
(R.OUT / "checks").mkdir(parents=True, exist_ok=True)
json.dump(out, open(R.OUT / "checks" / "equivalence.json", "w"), indent=1)
print(json.dumps(out, indent=1))
