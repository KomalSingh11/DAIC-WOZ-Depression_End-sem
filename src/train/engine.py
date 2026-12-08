from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
# Set from config.yaml (key: use_class_weights) by scripts/run_depression.py
USE_CLASS_WEIGHTS = True
FC_L2_LAMBDA = 0.01  # Huang et al.: l2 on the two 32-unit FC layers

# ============================================================
# DATASETS
# ============================================================

class EmbDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class FVTCDataset(Dataset):
    def __init__(self, X: List[np.ndarray], y: np.ndarray):
        self.X = X
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.tensor(self.X[i], dtype=torch.float32), self.y[i]


def collate_fvtc(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


class CombinedDataset(Dataset):
    def __init__(
        self,
        emb: np.ndarray,
        fvtc: List[np.ndarray],
        y: np.ndarray,
    ):
        self.emb = torch.tensor(emb, dtype=torch.float32)
        self.fvtc = fvtc
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (
            self.emb[i],
            torch.tensor(self.fvtc[i], dtype=torch.float32),
            self.y[i],
        )


def collate_combined(batch):
    embs, fvtcs, ys = zip(*batch)
    return torch.stack(embs), torch.stack(fvtcs), torch.stack(ys)


# ============================================================
# CLASS WEIGHTS
# ============================================================

def compute_class_weights(
    y: np.ndarray,
    device: str,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights.

    This prevents the majority class from dominating
    depression classification.
    """

    y = np.asarray(y, dtype=np.int64)

    counts = np.bincount(y, minlength=2).astype(np.float32)

    counts[counts == 0] = 1.0

    weights = len(y) / (2.0 * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


# ============================================================
# DEPRESSION F1
# ============================================================

def depression_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    if precision + recall == 0:
        return 0.0

    return float(
        2.0 * precision * recall / (precision + recall)
    )


# ============================================================
# TRAINING
# ============================================================

def train_classifier(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    epochs: int,
    lr: float,
    device: str,
    patience: int = 8,
    combined: bool = False,
    select_metric: str = "macro_f1",   # "macro_f1" = (F1_D + F1_C) / 2 ; "f1_d" = Huang et al.
) -> Tuple[torch.nn.Module, Dict]:

    model = model.to(device)

    # --------------------------------------------------------
    # Get training labels from dataset
    # --------------------------------------------------------

    if hasattr(train_loader.dataset, "y"):
        train_y = train_loader.dataset.y.detach().cpu().numpy()

    else:
        raise ValueError(
            "Training dataset must contain labels in attribute 'y'."
        )

    if USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(train_y, device)
        print("Class weights:", class_weights.detach().cpu().numpy())
    else:
        class_weights = None
        print("Class weights: none (plain cross-entropy)")

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    # Huang et al. (ICASSP 2020): l2 regularisation, lambda = 0.01, on the two
    # 32-unit FC layers. Keras l2(0.01) adds 0.01*sum(w^2) to the loss, i.e. a
    # gradient of 0.02*w, which equals Adam weight_decay = 2 * 0.01.
    L2_LAMBDA = FC_L2_LAMBDA
    fc_params, other_params = [], []
    for name, p in model.named_parameters():
        if name.endswith(("fc1.weight", "fc2.weight")) and L2_LAMBDA > 0:
            fc_params.append(p)
        else:
            other_params.append(p)

    param_groups = [{"params": other_params, "weight_decay": 0.0}]
    if fc_params:
        param_groups.append(
            {"params": fc_params, "weight_decay": 2.0 * L2_LAMBDA}
        )
        print(f"L2 (lambda={L2_LAMBDA}) on {len(fc_params)} FC weight tensors")

    optimizer = torch.optim.Adam(param_groups, lr=lr)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer,
    #     mode="max",
    #     factor=0.5,
    #     patience=2,
    #     threshold=1e-3,
    #     min_lr=1e-5,
    # )

    # --------------------------------------------------------
    # Weighted loss
    # --------------------------------------------------------

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        #label_smoothing=0.10,
    )

    best_state = None
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_val_score = -1.0

    bad = 0
    history = []

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for ep in range(epochs):

        model.train()

        total = 0
        correct = 0
        loss_sum = 0.0

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        for batch in train_loader:

            if combined:

                emb, fv, y = batch

                emb = emb.to(device)
                fv = fv.to(device)
                y = y.to(device)

                logits = model(
                    emb,
                    fv,
                )

            else:

                x, y = batch

                x = x.to(device)
                y = y.to(device)

                logits = model(x)

            loss = criterion(
                logits,
                y,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            # Prevent unstable gradients
            # torch.nn.utils.clip_grad_norm_(
            #     model.parameters(),
            #     max_norm=1.0,
            # )

            optimizer.step()

            loss_sum += (
                float(loss.item()) * len(y)
            )

            pred = logits.argmax(
                dim=-1
            )

            correct += int(
                (pred == y).sum().item()
            )

            total += len(y)

        train_acc = correct / max(total, 1)

        train_loss = loss_sum / max(total, 1)

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_acc = None
        val_f1 = None

        if val_loader is not None:

            model.eval()

            vtot = 0
            vcorr = 0

            all_y = []
            all_pred = []

            with torch.no_grad():

                for batch in val_loader:

                    if combined:

                        emb, fv, y = batch

                        emb = emb.to(device)
                        fv = fv.to(device)
                        y = y.to(device)

                        logits = model(
                            emb,
                            fv,
                        )

                    else:

                        x, y = batch

                        x = x.to(device)
                        y = y.to(device)

                        logits = model(x)

                    pred = logits.argmax(
                        dim=-1
                    )

                    vcorr += int(
                        (pred == y).sum().item()
                    )

                    vtot += len(y)

                    all_y.append(
                        y.cpu().numpy()
                    )

                    all_pred.append(
                        pred.cpu().numpy()
                    )

            val_acc = vcorr / max(vtot, 1)

            all_y = np.concatenate(all_y)
            all_pred = np.concatenate(all_pred)

            val_f1 = depression_f1(
                all_y,
                all_pred,
            )

            # F1 of the control class (flip the labels)
            val_f1c = depression_f1(
                1 - all_y,
                1 - all_pred,
            )

            if select_metric == "f1_d":
                val_score = val_f1
            else:
                val_score = 0.5 * (val_f1 + val_f1c)

            # ------------------------------------------------
            # Select model using Depression F1
            # ------------------------------------------------

            improved = (
                val_score > best_val_score + 1e-6
                or (
                    abs(val_score - best_val_score) <= 1e-6
                    and val_acc > best_val_acc
                )
            )

            if improved:

                best_val_score = val_score
                best_val_f1 = val_f1
                best_val_acc = val_acc

                best_state = {
                    k: v.detach()
                    .cpu()
                    .clone()
                    for k, v in model.state_dict().items()
                }

                bad = 0

            else:

                bad += 1
            #scheduler.step(val_f1)

            if bad>=patience:
                print(
                    f"Early stopping at epoch {ep + 1} "
                    f"(best val_F1_D={best_val_f1:.4f})"
                )
                break

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        history.append(
            {
                "epoch": ep + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_F1_D": val_f1,
                #"loss": loss_sum / max(total, 1),
            }
        )

        if val_loader is not None:

            print(
                f"Epoch {ep + 1:02d} | "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_acc:.4f} | "
                f"val_acc={val_acc:.4f} | "
                f"val_F1_D={val_f1:.4f} | "
                f"val_F1_C={val_f1c:.4f}"
            )

        else:

            print(
                f"Epoch {ep + 1:02d} | "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_acc:.4f}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        # if (
        #     val_loader is not None
        #     and bad >= patience
        # ):
        #     break

    # ========================================================
    # RESTORE BEST MODEL
    # ========================================================

    if best_state is not None:

        model.load_state_dict(
            best_state
        )
        print(
            f"Restored best model: "
            f"val_F1_D={best_val_f1:.4f}, "
            f"val_acc={best_val_acc:.4f}"
        )

    return model, {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_F1_D": best_val_f1,
    }


# ============================================================
# PREDICTION
# ============================================================

@torch.no_grad()
def predict(
    model,
    loader,
    device: str,
    combined: bool = False,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:

    model.eval()

    ys = []
    preds = []
    probs = []

    for batch in loader:

        if combined:

            emb, fv, y = batch

            emb = emb.to(device)
            fv = fv.to(device)

            logits = model(
                emb,
                fv,
            )

        else:

            x, y = batch

            x = x.to(device)

            logits = model(x)

        probability = (
            torch.softmax(
                logits,
                dim=-1,
            )[:, 1]
            .cpu()
            .numpy()
        )

        pred = (
            logits.argmax(
                dim=-1
            )
            .cpu()
            .numpy()
        )

        ys.append(
            y.cpu().numpy()
        )

        preds.append(pred)
        probs.append(probability)

    return (
        np.concatenate(ys),
        np.concatenate(preds),
        np.concatenate(probs),
    )