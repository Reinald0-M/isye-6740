import torch
import numpy as np
import matplotlib.pyplot as plt

def load_dataset(npz_path: str):
    """Return dict with positions [S,M,2], adj [S,M,M]."""
    D = np.load(npz_path, allow_pickle=True)
    return {
        "positions": D["positions"],  # [S, M, 2]
        "adj":       D["adj"],        # [S, M, M]
    }

def _edge_list_from_adj(A: np.ndarray):
    """Build undirected edge list from symmetric adj (ignores self-diagonal)."""
    M = A.shape[0]
    edges = []
    for i in range(M):
        for j in range(i+1, M):
            if A[i, j]:
                edges.append((i, j))
    return edges

def _mirror_points_xy(P: np.ndarray):
    """
    Mirror quadrant [0,0.5]^2 to the full unit cell [0,1]^2.
    Input P: [M,2] points in quadrant.
    Output list of 4 arrays: each [M,2].
    """
    x = P[:, 0:1]; y = P[:, 1:2]
    return [
        np.hstack([x, y]),
        np.hstack([1.0 - x, y]),
        np.hstack([x, 1.0 - y]),
        np.hstack([1.0 - x, 1.0 - y]),
    ]

def draw_sample(ax, positions: np.ndarray, adj: np.ndarray, mirror: bool = True):
    """
    Plot one sample on a provided axis.
    - mirror=True draws the full unit cell by mirroring the quadrant 4 times.
    """
    M = positions.shape[0]
    edges = _edge_list_from_adj(adj)

    if mirror:
        for Pm in _mirror_points_xy(positions):
            # edges
            for i, j in edges:
                xi, yi = Pm[i]
                xj, yj = Pm[j]
                ax.plot([xi, xj], [yi, yj], lw=1.5, color="black", alpha=0.9)
            # nodes
            ax.plot(Pm[:, 0], Pm[:, 1], "o", ms=3.0, color="#1f77b4")
        ax.set_title("Unit Cell")
    else:
        for i, j in edges:
            xi, yi = positions[i]; xj, yj = positions[j]
            ax.plot([xi, xj], [yi, yj], lw=1.5, color="black", alpha=0.9)
        ax.plot(positions[:, 0], positions[:, 1], "o", ms=4.0, color="#1f77b4")
        ax.set_title("Quadrant")

    ax.set_aspect("equal")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])

def show_one(npz_path: str, idx: int = 0, mirror: bool = True, save: str | None = None):
    """Render a single sample by index."""
    D = load_dataset(npz_path)
    P, A = D["positions"][idx], D["adj"][idx]
    fig, ax = plt.subplots(figsize=(4, 4))
    draw_sample(ax, P, A, mirror=mirror)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
        print(f"Saved → {save}")
    else:
        plt.show()

def show_grid(npz_path: str, rows: int = 3, cols: int = 4, start: int = 0, mirror: bool = True, save: str | None = None):
    """Render a grid of samples, starting at 'start' and wrapping around."""
    D = load_dataset(npz_path)
    P_all, A_all = D["positions"], D["adj"]
    S = P_all.shape[0]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = np.atleast_2d(axes)
    k = start
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            idx = k % S
            draw_sample(ax, P_all[idx], A_all[idx], mirror=mirror)
            ax.set_title(f"Design {idx+1}")
            k += 1
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=220)
        print(f"Saved grid → {save}")
    else:
        plt.show()

def mirror_graph(P: np.ndarray, A: np.ndarray):
    """
    Mirror a quadrant graph to the full unit cell.

    Inputs
      P: (M, 2) positions in [0, 0.5]
      A: (M, M) adjacency (0/1), symmetric, zero diagonal

    Returns
      P_full: (4M, 2) positions mirrored into [0, 1]
      A_full: (4M, 4M) block-diagonal adjacency (no cross-mirror edges)
    """
    assert P.ndim == 2 and P.shape[1] == 2, f"P must be (M,2), got {P.shape}"
    assert A.ndim == 2 and A.shape[0] == A.shape[1], f"A must be (M,M), got {A.shape}"
    M = P.shape[0]

    x = P[:, [0]]
    y = P[:, [1]]

    # Four mirrored copies
    P1 = np.hstack([x,        y       ])        # (M,2)
    P2 = np.hstack([1.0 - x,  y       ])
    P3 = np.hstack([x,        1.0 - y ])
    P4 = np.hstack([1.0 - x,  1.0 - y ])

    P_full = np.concatenate([P1, P2, P3, P4], axis=0)     # (4M, 2)

    # Block-diagonal adjacency (copies do NOT connect to each other)
    A_full = np.zeros((4*M, 4*M), dtype=A.dtype)
    for k in range(4):
        A_full[k*M:(k+1)*M, k*M:(k+1)*M] = A

    return P_full, A_full

def build_mirrored_dataset(npz_path: str, save_npz: str | None = None, torch_tensor=True):
    """
    Load quadrant dataset, mirror each sample, and return NumPy arrays.

    Returns
      P_full: (S, 4M, 2)
      A_full: (S, 4M, 4M)
    Optionally saves to `save_npz` (np.savez) with keys 'positions' and 'adj'.
    """
    D = load_dataset(npz_path)
    P_all = D["positions"]   # (S, M, 2) in [0, 0.5]
    A_all = D["adj"]         # (S, M, M)

    S, M, _ = P_all.shape
    P_list, A_list = [], []

    for s in range(S):
        P_full, A_full = mirror_graph(P_all[s], A_all[s])
        P_list.append(P_full)
        A_list.append(A_full)

    P_full = np.stack(P_list, axis=0)            # (S, 4M, 2)
    A_full = np.stack(A_list, axis=0)            # (S, 4M, 4M)

    if save_npz is not None:
        np.savez(save_npz, positions=P_full, adj=A_full)
        print(f"[mirror] Saved mirrored dataset → {save_npz}")

    if torch_tensor:
        P_full = torch.tensor(P_full, dtype=torch.float32)
        A_full = torch.tensor(A_full, dtype=torch.float32)
    return P_full, A_full

