"""Small visualization utilities for beam geometries and regression results.

Functions:
 - plot_force_comparison(y_true, y_pred, y_std=None, out_path=None)
 - plot_structure(P, A, out_path=None, title=None)
 - save_results_csv(rows, out_path)
"""
from typing import Optional, Sequence
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


def plot_force_comparison(y_true: Optional[Sequence[float]], y_pred: Sequence[float], y_std: Optional[Sequence[float]] = None, out_path: Optional[str] = None):
    """Scatter plot measured vs predicted forces with optional error bars.

    If y_true is None, plots predicted values as a simple bar plot with errorbars.
   """
    plt.figure(figsize=(6, 4))
    x = np.arange(len(y_pred))
    if y_true is not None:
        plt.errorbar(x, y_pred, yerr=y_std if y_std is not None else None, fmt='o', label='pred')
        plt.plot(x, y_true, 's', label='measured')
        plt.xlabel('sample')
        plt.ylabel('force')
        plt.legend()
        plt.title('Measured vs Predicted Force')
    else:
        plt.errorbar(x, y_pred, yerr=y_std if y_std is not None else None, fmt='o')
        plt.xlabel('sample')
        plt.ylabel('predicted force')
        plt.title('Predicted Force')

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_structure(P: np.ndarray, A: np.ndarray, out_path: Optional[str] = None, title: Optional[str] = None):
    """Plot node positions P (M,2) and edges where A>0.5.

    - P: array of shape (M, 2)
    - A: adjacency matrix (M, M) binary or probabilistic
    """
    assert P.ndim == 2 and P.shape[1] == 2
    M = P.shape[0]
    fig, ax = plt.subplots(figsize=(4, 6))
    # draw edges
    adj = (A > 0.5).astype(int)
    for i in range(M):
        for j in range(i+1, M):
            if adj[i, j]:
                xs = [P[i, 0], P[j, 0]]
                ys = [P[i, 1], P[j, 1]]
                ax.plot(xs, ys, color='0.6', linewidth=0.8)

    # draw nodes
    ax.scatter(P[:, 0], P[:, 1], c='C0', s=18)
    # highlight top and bottom
    top = P[:, 1] > P[:, 1].mean()
    bot = P[:, 1] <= P[:, 1].mean()
    ax.scatter(P[top, 0], P[top, 1], c='C2', s=24, label='top')
    ax.scatter(P[bot, 0], P[bot, 1], c='C3', s=24, label='bottom')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    if title:
        ax.set_title(title)
    ax.legend(loc='best')
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def save_results_csv(rows: Sequence[dict], out_path: str):
    """Write a list of dict rows to CSV. Overwrites if exists."""
    if len(rows) == 0:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
