#!/usr/bin/env python3
"""CLI: run end-to-end inversion and save visualizations.

Usage examples:
  python3 scripts/run_inversion.py --checkpoint checkpoints/model_logit2.pt --targets 200,300 --outdir runs/inversion
  python3 scripts/run_inversion.py --dry-run  # quick smoke test (compute embeddings + fit GP only)
"""
import os
import sys
import argparse
import numpy as np
import torch
import pandas as pd

# ensure repo root is on sys.path so top-level modules (utils, model) import correctly
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils import build_mirrored_dataset
from model.GNN import GraphAutoencoder
from model.utils import load_checkpoint, get_device
from model.deep_kernel_regressor import DeepKernelRegressor
from model.visualize import plot_force_comparison, plot_structure, save_results_csv


def compute_all_embeddings(encoder, P_tensor, A_tensor, batch_size=64):
    device = next(encoder.parameters()).device
    encoder.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(P_tensor), batch_size):
            Pb = P_tensor[i:i+batch_size].to(device)
            Ab = A_tensor[i:i+batch_size].to(device)
            z = encoder(Pb, Ab)
            zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def make_decode_fn(model, device):
    # wrapper: z_numpy (1,D) -> (P_hat (M,2), A_hat (M,M))
    def decode_fn(z_numpy):
        z_t = torch.from_numpy(z_numpy.astype(np.float32)).to(device)
        model.eval()
        with torch.no_grad():
            P_hat, A_hat, _ = model.decoder(z_t)
        P_hat = P_hat.squeeze(0).cpu().numpy()
        A_hat = (A_hat.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)
        return P_hat, A_hat
    return decode_fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/model_logit2.pt")
    p.add_argument("--outdir", type=str, default="runs/inversion")
    p.add_argument("--targets", type=str, default="200")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--penalize", action="store_true", help="use decode-time penalty during inversion")
    p.add_argument("--latent-dim", type=int, default=12)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = get_device()

    # dataset
    print("Loading dataset...")
    P_full, A_full = build_mirrored_dataset("data/dataset.npz", save_npz=None, torch_tensor=True)
    N, M_full, _ = P_full.shape

    # load model
    model = GraphAutoencoder(
        M=M_full,
        latent_dim=args.latent_dim,
        enc_dim=96,
        enc_depth=4,
        enc_heads=4,
        rwpe_dim=8,
        dec_node_dim=96,
        edge_hidden=96,
        edge_temp=1.0,
    )
    _ = load_checkpoint(model, args.checkpoint, optimizer=None, map_location=str(device))
    model = model.to(device)
    model.eval()

    print("Computing embeddings...")
    Z = compute_all_embeddings(model.encoder, P_full, A_full, batch_size=64)

    # sim features and measured
    df_sim2d = pd.read_csv("data/results_beam_force_2d++.csv")
    sim_feat = df_sim2d["F_N"].to_numpy().reshape(-1, 1).astype(np.float32)

    df_measured = pd.read_excel("data/Infill Inverse Results.xlsx")
    df_measured = df_measured.dropna(subset=["Force"]).copy()
    df_measured = df_measured[(df_measured["Force"] < 590) & (df_measured["Force"] > 0)]
    ids = df_measured["ID"].to_numpy().astype(int)

    Z_sub = Z[ids]
    sim_feat_sub = sim_feat[ids].reshape(len(ids), -1)
    y = df_measured["Force"].to_numpy().astype(np.float32).reshape(-1)

    # fit regressor
    reg = DeepKernelRegressor(encoder=None, train_encoder=False)
    print("Fitting GP regressor on", Z_sub.shape[0], "samples")
    reg.fit(Z_sub, sim_feat_sub, y)

    # quick prediction plot of subset
    mean, std = reg.predict(Z_sub, sim_feat_sub, return_std=True)
    plot_force_comparison(y_true=y, y_pred=mean, y_std=std, out_path=os.path.join(args.outdir, "pred_vs_meas.png"))

    if args.dry_run:
        print("Dry run complete. Embeddings computed, GP fitted. Exiting.")
        return

    decode_fn = make_decode_fn(model, device)

    # run inversion for each target
    targets = [float(t) for t in args.targets.split(",")]
    rows = []
    for t in targets:
        print(f"Inverting for target {t}...")
        if args.penalize:
            z_opt, mean_t, std_t = reg.find_embedding_with_decode_penalty(
                target=t,
                phys_features=None,
                decode_fn=decode_fn,
                prior_z=None,
                prior_weight=1e-2,
                invalid_penalty=1e3,
            )
        else:
            # use simple inversion (no decode penalty)
            z_opt, mean_t, std_t = reg.find_embedding_for_target(
                target=t,
                phys_features=None,
                init_z=None,
                prior_z=None,
                prior_weight=1e-2,
                bounds=(-3.0, 3.0),
            )

        P_hat, A_hat = decode_fn(z_opt)
        img_path = os.path.join(args.outdir, f"decoded_{int(t)}.png")
        plot_structure(P_hat, A_hat, out_path=img_path, title=f"decoded target={t}")

        rows.append({
            "target": t,
            "pred_mean": float(mean_t),
            "pred_std": float(std_t),
            "z_opt": np.array2string(z_opt.ravel(), precision=4, separator=","),
            "decoded_img": img_path,
        })

    csv_path = os.path.join(args.outdir, "inversion_results.csv")
    save_results_csv(rows, csv_path)
    print("Saved results to", csv_path)


if __name__ == '__main__':
    main()
