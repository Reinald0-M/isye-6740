# utils.py
import os
import math
import random
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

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

# def position_loss(P_hat: torch.Tensor, P: torch.Tensor, reduction="mean") -> torch.Tensor:
#     loss = F.l1_loss(P_hat, P, reduction=reduction)
#     return loss

def position_loss(P_hat, P, reduction="mean"):
    return F.mse_loss(P_hat, P, reduction=reduction)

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
    pos_weight_edges: Optional[float] = None,
    max_grad_norm: Optional[float] = 1.0,
) -> Dict[str, float]:
    model.train()
    total_pos = 0.0
    total_edge = 0.0
    total = 0.0

    for batch in loader:
        # Expect batch as (P, A) or dict with keys
        if isinstance(batch, dict):
            P = batch["P"].to(device)  # (B, M, 2)
            A = batch["A"].to(device)  # (B, M, M)
        else:
            P, A = batch
            P = P.to(device)
            A = A.to(device)

        optimizer.zero_grad(set_to_none=True)
        z, P_hat, A_hat, logits = model(P, A)

        L_pos = position_loss(P_hat, P, reduction="mean")
        L_edge = edge_bce_loss(logits, A, pos_weight=pos_weight_edges)
        loss = w_pos * L_pos + w_edge * L_edge

        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_pos += L_pos.item() * P.size(0)
        total_edge += L_edge.item() * P.size(0)
        total += P.size(0)

    return {
        "train_pos": total_pos / max(total, 1),
        "train_edge": total_edge / max(total, 1),
        "train_total": (w_pos * total_pos + w_edge * total_edge) / max(total, 1),
    }

@torch.no_grad()
def evaluate(model, loader, device, w_pos: float = 1.0, w_edge: float = 5.0, threshold: float = 0.5):
    model.eval()
    total_pos = total_edge = total = 0.0
    correct_edges = total_edges = 0.0

    for batch in loader:
        if isinstance(batch, dict):
            P = batch["P"].to(device)
            A = batch["A"].to(device)
        else:
            P, A = batch
            P = P.to(device)
            A = A.to(device)

        z, P_hat, A_hat, logits = model(P, A)

        L_pos = F.l1_loss(P_hat, P, reduction="mean")
        # use unbiased metric for reporting
        L_edge = edge_bce_loss(logits, A, pos_weight=None)
        total_pos += L_pos.item() * P.size(0)
        total_edge += L_edge.item() * P.size(0)
        total += P.size(0)

        # ---- FIX START: expand eye/mask to batch ----
        B, M, _ = A.shape
        eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)  # (B, M, M)
        mask = (1 - eye).bool()  # off-diagonal True
        # --------------------------------------------
        pred = (A_hat > threshold)

        correct_edges += (pred[mask] == A[mask].bool()).sum().item()
        total_edges += mask.sum().item()

    metrics = {
        "val_pos": total_pos / max(total, 1),
        "val_edge": total_edge / max(total, 1),
        "val_total": (w_pos * total_pos + w_edge * total_edge) / max(total, 1),
    }
    if total_edges > 0:
        metrics["val_edge_acc"] = correct_edges / total_edges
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
    # Load state dict leniently to tolerate small API/name changes in decoder
    state_dict = ckpt["model_state"]
    load_res = model.load_state_dict(state_dict, strict=False)
    if isinstance(load_res, dict):
        missing = load_res.get('missing_keys', [])
        unexpected = load_res.get('unexpected_keys', [])
        if missing:
            print(f"[utils] Warning: missing keys when loading checkpoint: {missing}")
        if unexpected:
            print(f"[utils] Warning: unexpected keys in checkpoint: {unexpected}")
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


# @torch.no_grad()
# def test(
#     model: nn.Module,
#     test_loader,
#     device: torch.device,
#     w_pos: float = 1.0,
#     w_edge: float = 5.0,
#     threshold: float = 0.5,
#     num_samples: int = 10,
#     save_path: str = "test_samples.png",
#     edge_thresh: float = 0.5,
# ):
#     """
#     1) Runs FULL evaluation over test_loader and returns metrics:
#          - val_pos, val_edge, val_total, val_edge_acc
#     2) Then samples `num_samples` items uniformly from the loader,
#        runs the model, and saves a 2×N grid (GT row, Pred row).

#     Set save_path=None to skip plotting.
#     """
#     # ---------- pass 1: compute metrics over entire test set ----------
#     model.eval()
#     total_pos = total_edge = total = 0.0
#     correct_edges = total_edges = 0.0

#     for batch in test_loader:
#         # unpack
#         if isinstance(batch, dict):
#             P = batch["P"].to(device)  # (B,M,2)
#             A = batch["A"].to(device)  # (B,M,M)
#         else:
#             P, A = batch
#             P = P.to(device); A = A.to(device)

#         # forward
#         _, P_hat, A_hat, logits = model(P, A)

#         # losses
#         L_pos = F.l1_loss(P_hat, P, reduction="mean")
#         # mask off diagonal (expand to batch)
#         B, M, _ = A.shape
#         eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)  # (B,M,M)
#         mask = (1.0 - eye)

#         L_edge = F.binary_cross_entropy_with_logits(logits, A, weight=mask, reduction="sum")
#         denom = mask.sum()
#         L_edge = L_edge / (denom + 1e-8)

#         total_pos += L_pos.item() * B
#         total_edge += L_edge.item() * B
#         total += B

#         # edge accuracy (off-diagonal)
#         mask_bool = mask.bool()
#         pred = (torch.sigmoid(logits) > threshold)
#         correct_edges += (pred[mask_bool] == A[mask_bool].bool()).sum().item()
#         total_edges += mask_bool.sum().item()

#     metrics = {
#         "val_pos": total_pos / max(total, 1),
#         "val_edge": total_edge / max(total, 1),
#         "val_total": (w_pos * total_pos + w_edge * total_edge) / max(total, 1),
#     }
#     if total_edges > 0:
#         metrics["val_edge_acc"] = correct_edges / total_edges
#     else:
#         metrics["val_edge_acc"] = float("nan")

#     # ---------- optional: plot random samples after computing metrics ----------
#     if num_samples > 0:
#         # reservoir sample `num_samples` items uniformly from the loader
#         P_list, A_list, P_hat_list, A_hat_list, labels = [], [], [], [], []
#         seen = 0

#         def _get_item_from_batch(batch, idx_in_batch):
#             if isinstance(batch, dict):
#                 P = batch["P"][idx_in_batch]
#                 A = batch["A"][idx_in_batch]
#             else:
#                 P = batch[0][idx_in_batch]
#                 A = batch[1][idx_in_batch]
#             return P, A

#         for batch in test_loader:
#             if isinstance(batch, dict):
#                 B = batch["P"].shape[0]
#             else:
#                 B = batch[0].shape[0]

#             for i in range(B):
#                 P_i, A_i = _get_item_from_batch(batch, i)  # (M,2), (M,M)

#                 if len(P_list) < num_samples:
#                     P_b = P_i.unsqueeze(0).to(device)
#                     A_b = A_i.unsqueeze(0).to(device)
#                     _, P_hat_b, A_hat_b, _ = model(P_b, A_b)

#                     P_list.append(P_i.cpu())
#                     A_list.append(A_i.cpu())
#                     P_hat_list.append(P_hat_b.squeeze(0).cpu())
#                     A_hat_list.append(A_hat_b.squeeze(0).cpu())
#                     labels.append(seen)
#                 else:
#                     j = np.random.randint(0, seen + 1)
#                     if j < num_samples:
#                         P_b = P_i.unsqueeze(0).to(device)
#                         A_b = A_i.unsqueeze(0).to(device)
#                         _, P_hat_b, A_hat_b, _ = model(P_b, A_b)

#                         P_list[j] = P_i.cpu()
#                         A_list[j] = A_i.cpu()
#                         P_hat_list[j] = P_hat_b.squeeze(0).cpu()
#                         A_hat_list[j] = A_hat_b.squeeze(0).cpu()
#                         labels[j] = seen
#                 seen += 1

#         if len(P_list) > 0:
#             ncols = len(P_list)
#             fig, axes = plt.subplots(2, ncols, figsize=(2.3 * ncols, 4.6), dpi=120)
#             if ncols == 1:  # normalize shape
#                 axes = np.array([[axes[0]], [axes[1]]])

#             for j in range(ncols):
#                 _draw_graph(axes[0, j], P_list[j], A_list[j], title=f"GT #{labels[j]}", thresh=None)
#                 _draw_graph(axes[1, j], P_hat_list[j], A_hat_list[j], title=f"Pred #{labels[j]}", thresh=edge_thresh)

#             plt.tight_layout()
#             os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
#             if save_path is not None:
#                 plt.savefig(save_path, bbox_inches="tight", dpi=400)
#                 print(f"[utils] Saved test grid to {save_path}")
#             plt.close(fig)
#         else:
#             print("[utils] test_loader is empty—skipping plot.")

#     return metrics

@torch.no_grad()
def test(
    model: nn.Module,
    test_loader,
    device: torch.device,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    threshold: float = 0.5,
    num_samples: int = 10,
    save_path: str = "test_samples.png",
    edge_thresh: float = 0.5,
):
    """
    1) Runs FULL evaluation over test_loader and returns metrics:
         - val_pos_l1, val_pos_l2, val_edge, val_total, val_edge_acc
    2) Then samples `num_samples` items uniformly from the loader,
       runs the model, and saves a 2×N grid (GT row, Pred row).

    Set save_path=None to skip plotting.
    """
    model.eval()
    total_pos_l1 = total_pos_l2 = total_edge = total = 0.0
    correct_edges = total_edges = 0.0

    # ---------- pass 1: compute metrics over entire test set ----------
    for batch in test_loader:
        if isinstance(batch, dict):
            P = batch["P"].to(device)  # (B, M, 2)
            A = batch["A"].to(device)  # (B, M, M)
        else:
            P, A = batch
            P = P.to(device)
            A = A.to(device)

        # forward
        _, P_hat, A_hat, logits = model(P, A)

        # --- Position losses ---
        L_pos_l1 = F.l1_loss(P_hat, P, reduction="mean")
        L_pos_l2 = F.mse_loss(P_hat, P, reduction="mean")

        # --- Edge loss ---
        B, M, _ = A.shape
        eye = torch.eye(M, device=A.device).unsqueeze(0).expand(B, -1, -1)
        mask = (1.0 - eye)
        L_edge = F.binary_cross_entropy_with_logits(logits, A, weight=mask, reduction="sum")
        L_edge = L_edge / (mask.sum() + 1e-8)

        total_pos_l1 += L_pos_l1.item() * B
        total_pos_l2 += L_pos_l2.item() * B
        total_edge += L_edge.item() * B
        total += B

        # --- Edge accuracy (off-diagonal) ---
        mask_bool = mask.bool()
        pred = (torch.sigmoid(logits) > threshold)
        correct_edges += (pred[mask_bool] == A[mask_bool].bool()).sum().item()
        total_edges += mask_bool.sum().item()

    metrics = {
        "test_pos_l1": round(total_pos_l1 / max(total, 1), 5),
        "test_pos_l2": round(total_pos_l2 / max(total, 1), 5),
        "test_edge": round(total_edge / max(total, 1), 5),
        "test_total": round((w_pos * total_pos_l1 + w_edge * total_edge) / max(total, 1), 5),
        "test_edge_acc": round(correct_edges / total_edges, 5) if total_edges > 0 else float("nan"),
    }

    # ---------- optional: plot random samples ----------
    if num_samples > 0 and save_path is not None:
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
                P_i, A_i = _get_item_from_batch(batch, i)

                if len(P_list) < num_samples:
                    P_b = P_i.unsqueeze(0).to(device)
                    A_b = A_i.unsqueeze(0).to(device)
                    _, P_hat_b, A_hat_b, _ = model(P_b, A_b)

                    P_list.append(P_i.cpu())
                    A_list.append(A_i.cpu())
                    P_hat_list.append(P_hat_b.squeeze(0).cpu())
                    A_hat_list.append(A_hat_b.squeeze(0).cpu())
                    labels.append(seen)
                else:
                    j = np.random.randint(0, seen + 1)
                    if j < num_samples:
                        P_b = P_i.unsqueeze(0).to(device)
                        A_b = A_i.unsqueeze(0).to(device)
                        _, P_hat_b, A_hat_b, _ = model(P_b, A_b)

                        P_list[j] = P_i.cpu()
                        A_list[j] = A_i.cpu()
                        P_hat_list[j] = P_hat_b.squeeze(0).cpu()
                        A_hat_list[j] = A_hat_b.squeeze(0).cpu()
                        labels[j] = seen
                seen += 1

        if len(P_list) > 0:
            ncols = len(P_list)
            fig, axes = plt.subplots(2, ncols, figsize=(2.3 * ncols, 4.6), dpi=400)
            if ncols == 1:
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
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-3,
    w_pos: float = 1.0,
    w_edge: float = 5.0,
    pos_weight_edges: Optional[float] = None,
    ckpt_dir: str = "checkpoints",
    ckpt_name: str = "model.pt",
    print_every: int = 1,
) -> Dict[str, List[float]]:
    """
    Minimal training harness. Saves the best (lowest val_total) checkpoint to ckpt_dir/ckpt_name.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    best_val = math.inf
    history = {"train_total": [], "val_total": []}

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(
            model, train_loader, opt, device,
            w_pos=w_pos, w_edge=w_edge,
            pos_weight_edges=pos_weight_edges
        )
        history["train_total"].append(tr["train_total"])

        log = f"[epoch {epoch:03d}] train_total={tr['train_total']:.4f} (pos={tr['train_pos']:.4f}, edge={tr['train_edge']:.4f})"

        if val_loader is not None:
            val = evaluate(model, val_loader, device, w_pos=w_pos, w_edge=w_edge)
            history["val_total"].append(val["val_total"])
            log += f" | val_total={val['val_total']:.4f} (pos={val['val_pos']:.4f}, edge={val['val_edge']:.4f}, acc={val.get('val_edge_acc', float('nan')):.3f})"

            if val["val_total"] < best_val:
                best_val = val["val_total"]
                save_checkpoint(model, opt, epoch, os.path.join(ckpt_dir, ckpt_name),
                                extra={"best_val_total": best_val})
        else:
            # still save last epoch
            if epoch == epochs:
                save_checkpoint(model, opt, epoch, os.path.join(ckpt_dir, ckpt_name))

        if (epoch % print_every) == 0:
            print(log)

    return history

