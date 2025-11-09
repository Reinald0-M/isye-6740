import os
import math
import random
from typing import Dict, Tuple, Optional, List, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

BatchType = Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]

# ----------------------------
# Repro / device helpers
# ----------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# Losses
# ----------------------------

def position_loss(P_hat, P, reduction="mean"):
    return F.mse_loss(P_hat, P, reduction=reduction)

def position_aux_l1(P_hat: torch.Tensor, P: torch.Tensor, reduction: str = "mean"):
    return F.l1_loss(P_hat, P, reduction=reduction)

def edge_bce_loss(logits: torch.Tensor, A: torch.Tensor, pos_weight: Optional[float] = None) -> torch.Tensor:
    B, M, _ = A.shape
    eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)  # (B, M, M)
    mask = (1.0 - eye)  # float mask, 0 on diag, 1 off-diag

    if pos_weight is not None:
        pos_w = torch.tensor(pos_weight, device=A.device)
        loss = F.binary_cross_entropy_with_logits(logits, A, weight=mask, pos_weight=pos_w, reduction="sum")
    else:
        loss = F.binary_cross_entropy_with_logits(logits, A, weight=mask, reduction="sum")
    denom = mask.sum()
    return loss / (denom + 1e-8)

def safe_logit(p, eps=1e-6):
    p = p.clamp(min=eps, max=1 - eps)
    return torch.log(p) - torch.log(1 - p)

def logit_regression_loss(out: Dict[str, torch.Tensor], P: torch.Tensor, beta: float = 0.02, w: float = 1.0):
    """
    Train in logit space to keep gradients strong across [0,1].
    SmoothL1 with small beta is sensitive to tiny errors.
    """
    target_logits = safe_logit(P)
    return w * F.smooth_l1_loss(out["logits_xy"], target_logits, beta=beta, reduction="mean")


# ----------------------------
# Helpers: batch / model unpack
# ----------------------------

def _unpack_batch(batch: BatchType, device: torch.device):
    """
    Supports:
      - tuple (P, A) or (P, A, F_norm)
      - dict with keys "P", "A", optional "F"
    Returns P, A, F (or None)
    """
    if isinstance(batch, dict):
        P = batch["P"].to(device)
        A = batch["A"].to(device)
        Fn = batch.get("F", None)
        Fn = Fn.to(device).float() if Fn is not None else None
        return P, A, Fn
    else:
        if len(batch) == 2:
            P, A = batch
            return P.to(device), A.to(device), None
        elif len(batch) == 3:
            P, A, Fn = batch
            return P.to(device), A.to(device), Fn.to(device).float()
        else:
            raise ValueError("Batch must be (P,A) or (P,A,F_norm), or dict with keys 'P','A'[,'F'].")

def _forward_model(model: nn.Module, P: torch.Tensor, A: torch.Tensor):
    """
    Support both old signature (z, pos_out, A_hat, logits)
    and new signature (z, pos_out, A_hat, logits, F_hat).
    Returns: z, pos_out, A_hat, logits, F_hat (or None)
    """
    out = model(P, A)
    if isinstance(out, (list, tuple)):
        if len(out) == 4:
            z, pos_out, A_hat, logits = out
            return z, pos_out, A_hat, logits, None
        elif len(out) == 5:
            z, pos_out, A_hat, logits, F_hat = out
            return z, pos_out, A_hat, logits, F_hat
        else:
            raise ValueError("Model forward must return 4 or 5 items.")
    else:
        raise ValueError("Model forward should return a tuple/list.")


# ----------------------------
# Train / Eval loops
# ----------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    w_force: float = 1.0,
    pos_weight_edges: Optional[float] = None,
    max_grad_norm: Optional[float] = 1.0,
) -> Dict[str, float]:
    model.train()
    total_pos = 0.0          # logit-space loss (reported)
    total_pos_l1 = 0.0       # aux L1 in [0,1] (for interpretability)
    total_edge = 0.0
    total_force = 0.0        # normalized MSE(F_hat, F_norm)
    total = 0.0

    for batch in loader:
        P, A, Fn = _unpack_batch(batch, device)

        optimizer.zero_grad(set_to_none=True)
        z, pos_out, A_hat, logits, F_hat = _forward_model(model, P, A)

        # --- Position losses ---
        L_pos = logit_regression_loss(pos_out, P, beta=0.02, w=w_pos)  # main loss in logit space
        L_pos_l1 = 0.1 * position_aux_l1(pos_out["P_hat"], P, reduction="mean")  # tiny aux

        # --- Edge loss ---
        L_edge = w_edge * edge_bce_loss(logits, A, pos_weight=pos_weight_edges)

        # --- Force loss ---
        if (Fn is not None) and (F_hat is not None):
            L_force = w_force * F.mse_loss(F_hat, Fn, reduction="mean")
        else:
            L_force = torch.tensor(0.0, device=device)

        loss = L_pos + L_pos_l1 + L_edge + L_force
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        Bsz = P.size(0)
        total_pos += (L_pos.item()) * Bsz
        total_pos_l1 += (L_pos_l1.item()) * Bsz
        total_edge += (L_edge.item()) * Bsz
        total_force += (L_force.item()) * Bsz
        total += Bsz

    return {
        "train_pos_logit": total_pos / max(total, 1),
        "train_pos_l1": total_pos_l1 / max(total, 1),
        "train_edge": total_edge / max(total, 1),
        "train_force": total_force / max(total, 1),
        "train_total": (total_pos + total_pos_l1 + total_edge + total_force) / max(total, 1),
    }

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    w_force: float = 1.0,
    threshold: float = 0.5,
    force_stats: Optional[Tuple[float, float]] = None,  # (mean, std) for physical RMSE
):
    model.eval()
    total_pos_logit = 0.0   # weighted logit-space loss
    total_pos_l1 = 0.0      # small aux L1 (already scaled by 0.1)
    total_edge = 0.0        # weighted edge loss
    total_force = 0.0       # weighted force loss (normalized)
    total = 0.0

    # for metrics
    correct_edges = 0.0
    total_edges = 0.0
    # force accumulators for RMSE (normalized space)
    mse_force_sum = 0.0
    n_force = 0

    for batch in loader:
        P, A, Fn = _unpack_batch(batch, device)

        z, pos_out, A_hat, logits, F_hat = _forward_model(model, P, A)

        # Position losses (mirror train_one_epoch)
        L_pos_logit = logit_regression_loss(pos_out, P, beta=0.02, w=w_pos)
        L_pos_l1 = 0.1 * F.l1_loss(pos_out["P_hat"], P, reduction="mean")

        # Unbiased edge metric but keep training weight for val_total
        L_edge = w_edge * edge_bce_loss(logits, A, pos_weight=None)

        # Force loss (if available)
        if (Fn is not None) and (F_hat is not None):
            L_force = w_force * F.mse_loss(F_hat, Fn, reduction="mean")
            # unweighted MSE for reporting RMSE (normalized)
            mse_force_sum += F.mse_loss(F_hat, Fn, reduction="sum").item()
            n_force += P.size(0)
        else:
            L_force = torch.tensor(0.0, device=device)

        Bsz = P.size(0)
        total_pos_logit += L_pos_logit.item() * Bsz
        total_pos_l1 += L_pos_l1.item() * Bsz
        total_edge += L_edge.item() * Bsz
        total_force += L_force.item() * Bsz
        total += Bsz

        # Edge accuracy off-diagonal
        B, M, _ = A.shape
        eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)  # (B, M, M)
        mask = (1 - eye).bool()
        pred = (A_hat > threshold)
        correct_edges += (pred[mask] == A[mask].bool()).sum().item()
        total_edges += mask.sum().item()

    metrics = {
        "val_pos_logit": total_pos_logit / max(total, 1),
        "val_pos_l1": total_pos_l1 / max(total, 1),
        "val_edge": total_edge / max(total, 1),
        "val_force": total_force / max(total, 1),  # normalized, weighted by w_force
        "val_total": (total_pos_logit + total_pos_l1 + total_edge + total_force) / max(total, 1),
    }
    if total_edges > 0:
        metrics["val_edge_acc"] = correct_edges / total_edges

    # Optional: report normalized and physical RMSE for force
    if n_force > 0:
        rmse_norm = math.sqrt(mse_force_sum / n_force)
        metrics["val_force_rmse_norm"] = rmse_norm
        if force_stats is not None:
            mean, std = force_stats
            metrics["val_force_rmse_phys"] = float(rmse_norm * float(std))
    return metrics


# ----------------------------
# Checkpointing
# ----------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    path: str,
    extra: Optional[dict] = None,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "epoch": epoch,
    }
    if optimizer is not None:
        payload["optim_state"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, path)
    print(f"[utils] Saved checkpoint to {path}")


def load_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[str] = None,
) -> int:
    ckpt = torch.load(path, map_location=map_location or "cpu")
    model.load_state_dict(ckpt["model_state"], strict=True)
    if optimizer is not None and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    epoch = int(ckpt.get("epoch", 0))
    print(f"[utils] Loaded checkpoint from {path} (epoch={epoch})")
    return epoch


# ----------------------------
# Visualization (test flow)
# ----------------------------

@torch.no_grad()
def _draw_graph(ax, P: torch.Tensor, A: torch.Tensor, title: str = "", thresh: Optional[float] = None):
    """
    Draw a 2D graph: nodes as points, edges as light lines.
    P: (M, 2) in [0,1]
    A: (M, M) either binary or probabilities. If thresh is not None, we binarize.
    """
    Pn = P.detach().cpu().numpy()
    An = A.detach().cpu().numpy()

    if thresh is not None:
        An = (An > thresh).astype(np.float32)

    # draw edges
    M = Pn.shape[0]
    for i in range(M):
        for j in range(i + 1, M):
            if An[i, j] > 0.5:
                ax.plot([Pn[i, 0], Pn[j, 0]], [Pn[i, 1], Pn[j, 1]], linewidth=2, alpha=1)

    # draw nodes
    ax.scatter(Pn[:, 0], Pn[:, 1], s=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=8)
    ax.set_aspect('equal', adjustable='box')

@torch.no_grad()
def test(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    w_force: float = 1.0,                      # NEW
    threshold: float = 0.5,                    # for edge accuracy (A_hat already in [0,1])
    num_samples: int = 10,
    save_path: str = "test_samples.png",
    edge_thresh: float = 0.5,                  # for plotting threshold
    force_stats: Optional[Tuple[float, float]] = None,  # (mean, std) for physical-unit RMSE (optional)
):
    """
    1) Runs FULL evaluation over test_loader and returns metrics:
         - test_pos_l1, test_pos_l2, test_edge, test_total, test_edge_acc
         - test_force (weighted norm MSE), test_force_rmse_norm, [test_force_rmse_phys]
    2) Then samples `num_samples` items uniformly from the loader,
       runs the model, and saves a 2×N grid (GT row, Pred row).

    Set save_path=None to skip plotting.
    """
    model.eval()
    total_pos_l1 = 0.0
    total_pos_l2 = 0.0
    total_edge = 0.0
    total_force = 0.0
    total = 0.0

    correct_edges = 0.0
    total_edges = 0.0

    mse_force_sum = 0.0
    n_force = 0

    # ---------- pass 1: compute metrics over entire test set ----------
    for batch in test_loader:
        P, A, Fn = _unpack_batch(batch, device)

        _, pos_out, A_hat, logits, F_hat = _forward_model(model, P, A)

        # position losses (mirror evaluate/train_one_epoch)
        L_pos_l1 = F.l1_loss(pos_out["P_hat"], P, reduction="mean")
        L_pos_l2 = F.mse_loss(pos_out["P_hat"], P, reduction="mean")

        # edge loss (unbiased pos_weight=None), but keep training weight for test_total
        L_edge = w_edge * edge_bce_loss(logits, A, pos_weight=None)

        # force (optional)
        if (Fn is not None) and (F_hat is not None):
            L_force = w_force * F.mse_loss(F_hat, Fn, reduction="mean")
            mse_force_sum += F.mse_loss(F_hat, Fn, reduction="sum").item()
            n_force += P.size(0)
        else:
            L_force = torch.tensor(0.0, device=device)

        Bsz = P.size(0)
        total_pos_l1 += L_pos_l1.item() * Bsz
        total_pos_l2 += L_pos_l2.item() * Bsz
        total_edge += L_edge.item() * Bsz
        total_force += L_force.item() * Bsz
        total += Bsz

        # edge accuracy (off-diagonal) using predicted probabilities A_hat ∈ [0,1]
        B, M, _ = A.shape
        eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)  # (B,M,M)
        mask = (1.0 - eye).bool()
        pred = (A_hat > threshold)
        correct_edges += (pred[mask] == A[mask].bool()).sum().item()
        total_edges += mask.sum().item()

    metrics = {
        "test_pos_l1":    round(total_pos_l1 / max(total, 1), 5),
        "test_pos_l2":    round(total_pos_l2 / max(total, 1), 5),
        "test_edge":      round(total_edge / max(total, 1), 5),
        "test_force":     round(total_force / max(total, 1), 5),        # weighted norm MSE
        "test_total":     round((total_pos_l1 + total_edge + total_force) / max(total, 1), 5),
        "test_edge_acc":  round(correct_edges / total_edges, 5) if total_edges > 0 else float("nan"),
    }

    if n_force > 0:
        rmse_norm = math.sqrt(mse_force_sum / n_force)
        metrics["test_force_rmse_norm"] = round(rmse_norm, 6)
        if force_stats is not None:
            _, std = force_stats
            metrics["test_force_rmse_phys"] = round(float(rmse_norm * float(std)), 6)

    # ---------- optional: plot random samples after computing metrics ----------
    if num_samples > 0 and save_path is not None:
        # reservoir sample `num_samples` items uniformly from the loader
        P_list, A_list, P_hat_list, A_hat_list, labels = [], [], [], [], []
        seen = 0

        def _get_item_from_batch(batch, idx_in_batch):
            if isinstance(batch, dict):
                P = batch["P"][idx_in_batch]
                A = batch["A"][idx_in_batch]
            else:
                P = batch[0][idx_in_batch]
                A = batch[1][idx_in_batch]
            return P, A

        for batch in test_loader:
            B = batch["P"].shape[0] if isinstance(batch, dict) else batch[0].shape[0]

            for i in range(B):
                P_i, A_i = _get_item_from_batch(batch, i)  # (M,2), (M,M)

                # reservoir sampling
                if len(P_list) < num_samples:
                    P_b = P_i.unsqueeze(0).to(device)
                    A_b = A_i.unsqueeze(0).to(device)
                    _, pos_out_b, A_hat_b, _ = _forward_model(model, P_b, A_b)[:4]  # ignore force for plotting

                    P_list.append(P_i.cpu())
                    A_list.append(A_i.cpu())
                    P_hat_list.append(pos_out_b["P_hat"].squeeze(0).cpu())
                    A_hat_list.append(A_hat_b.squeeze(0).cpu())
                    labels.append(seen)
                else:
                    j = np.random.randint(0, seen + 1)
                    if j < num_samples:
                        P_b = P_i.unsqueeze(0).to(device)
                        A_b = A_i.unsqueeze(0).to(device)
                        _, pos_out_b, A_hat_b, _ = _forward_model(model, P_b, A_b)[:4]

                        P_list[j] = P_i.cpu()
                        A_list[j] = A_i.cpu()
                        P_hat_list[j] = pos_out_b["P_hat"].squeeze(0).cpu()
                        A_hat_list[j] = A_hat_b.squeeze(0).cpu()
                        labels[j] = seen
                seen += 1

        if len(P_list) > 0:
            ncols = len(P_list)
            fig, axes = plt.subplots(2, ncols, figsize=(2.3 * ncols, 4.6), dpi=400)
            if ncols == 1:  # normalize shape
                axes = np.array([[axes[0]], [axes[1]]])

            for j in range(ncols):
                _draw_graph(axes[0, j], P_list[j], A_list[j], title=f"GT #{labels[j]}", thresh=None)
                _draw_graph(axes[1, j], P_hat_list[j], A_hat_list[j], title=f"Pred #{labels[j]}", thresh=edge_thresh)

            plt.tight_layout()
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight", dpi=400)
            print(f"[utils] Saved test grid to {save_path}")
            plt.close(fig)
        else:
            print("[utils] test_loader is empty—skipping plot.")

    return metrics

# ----------------------------
# Full fit
# ----------------------------

def fit(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-3,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    w_force: float = 1.0,                      # NEW
    pos_weight_edges: Optional[float] = None,
    ckpt_dir: str = "checkpoints",
    ckpt_name: str = "model.pt",
    print_every: int = 1,
    force_stats: Optional[Tuple[float, float]] = None,  # (mean, std) to report phys RMSE on val
) -> Dict[str, List[float]]:
    """
    Minimal training harness for the logit-space position head + optional force regression.
    Saves the best (lowest val_total) checkpoint to ckpt_dir/ckpt_name.
    train_one_epoch returns:
      - train_pos_logit, train_pos_l1, train_edge, train_force, train_total
    evaluate(...) returns:
      - val_pos_logit, val_pos_l1, val_edge, val_force, val_total, val_edge_acc (optional)
      - val_force_rmse_norm, [val_force_rmse_phys] if force present
    """
    os.makedirs(ckpt_dir, exist_ok=True)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)

    best_val = math.inf
    history: Dict[str, List[float]] = {
        "train_total": [],
        "train_pos_logit": [],
        "train_pos_l1": [],
        "train_edge": [],
        "train_force": [],
        "val_total": [],
        "val_pos_logit": [],
        "val_pos_l1": [],
        "val_edge": [],
        "val_force": [],
        "val_edge_acc": [],
        "val_force_rmse_norm": [],
        "val_force_rmse_phys": [],
    }

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(
            model, train_loader, opt, device,
            w_pos=w_pos, w_edge=w_edge, w_force=w_force,
            pos_weight_edges=pos_weight_edges
        )

        # Record training metrics
        history["train_total"].append(tr["train_total"])
        history["train_pos_logit"].append(tr.get("train_pos_logit", float("nan")))
        history["train_pos_l1"].append(tr.get("train_pos_l1", float("nan")))
        history["train_edge"].append(tr.get("train_edge", float("nan")))
        history["train_force"].append(tr.get("train_force", float("nan")))

        log = (
            f"[epoch {epoch:03d}] "
            f"train_total={tr['train_total']:.4f} "
            f"(pos_logit={tr.get('train_pos_logit', float('nan')):.4f}, "
            f"pos_l1={tr.get('train_pos_l1', float('nan')):.4f}, "
            f"edge={tr.get('train_edge', float('nan')):.4f}, "
            f"force={tr.get('train_force', float('nan')):.4f})"
        )

        if val_loader is not None:
            val = evaluate(
                model, val_loader, device,
                w_pos=w_pos, w_edge=w_edge, w_force=w_force,
                force_stats=force_stats
            )

            # Gracefully handle missing keys
            v_total = val.get("val_total", float("nan"))
            v_pos_logit = val.get("val_pos_logit", float("nan"))
            v_pos_l1 = val.get("val_pos_l1", float("nan"))
            v_edge = val.get("val_edge", float("nan"))
            v_force = val.get("val_force", float("nan"))
            v_acc = val.get("val_edge_acc", float("nan"))
            v_frmse_norm = val.get("val_force_rmse_norm", float("nan"))
            v_frmse_phys = val.get("val_force_rmse_phys", float("nan"))

            # Record validation metrics
            history["val_total"].append(v_total)
            history["val_pos_logit"].append(v_pos_logit)
            history["val_pos_l1"].append(v_pos_l1)
            history["val_edge"].append(v_edge)
            history["val_force"].append(v_force)
            history["val_edge_acc"].append(v_acc)
            history["val_force_rmse_norm"].append(v_frmse_norm)
            history["val_force_rmse_phys"].append(v_frmse_phys)

            log += (
                f" | val_total={v_total:.4f} "
                f"(pos_logit={v_pos_logit:.4f}, pos_l1={v_pos_l1:.4f}, "
                f"edge={v_edge:.4f}, force={v_force:.4f}, acc={v_acc:.3f})"
            )
            if not math.isnan(v_frmse_norm):
                if math.isnan(v_frmse_phys):
                    log += f" | force_RMSE(norm)={v_frmse_norm:.4f}"
                else:
                    log += f" | force_RMSE(norm)={v_frmse_norm:.4f}, phys={v_frmse_phys:.4f}"

            # Save best checkpoint
            if v_total < best_val:
                best_val = v_total
                save_checkpoint(
                    model, opt, epoch, os.path.join(ckpt_dir, ckpt_name),
                    extra={"best_val_total": best_val}
                )
        else:
            # No val set: save last epoch
            if epoch == epochs:
                save_checkpoint(model, opt, epoch, os.path.join(ckpt_dir, ckpt_name))

        if (epoch % print_every) == 0:
            print(log)

    return history
