# Example: train and invert using model/deep_kernel_regressor.py
import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd

# repo utilities
from utils import build_mirrored_dataset      # loads & mirrors dataset: returns torch tensors
from model.GNN import GraphAutoencoder
from model.utils import load_checkpoint, get_device
from model.deep_kernel_regressor import DeepKernelRegressor, SmallEncoder

device = get_device()

# --- 1) Load dataset (mirrored full-cell tensors) ---
P_full, A_full = build_mirrored_dataset("data/dataset.npz", save_npz=None, torch_tensor=True)
# P_full: (S, 4*M, 2), A_full: (S, 4*M, 4*M)
N, M_full, _ = P_full.shape

# --- 2) Instantiate your autoencoder and load checkpoint (same as in your notebooks) ---
latent_dim = 12   # set to the latent size you trained with
model = GraphAutoencoder(
    M=M_full,
    latent_dim=latent_dim,
    enc_dim=96,
    enc_depth=4,
    enc_heads=4,
    rwpe_dim=8,
    dec_node_dim=96,   # match checkpoint decoder node dim
    edge_hidden=96,    # match checkpoint edge MLP hidden dim
    edge_temp=1.0,
)
_ = load_checkpoint(model, "checkpoints/model_logit2.pt", optimizer=None, map_location=str(device))
model = model.to(device)
model.eval()

# --- 3) Compute all embeddings z = encoder(P, A) for the whole dataset ---
# Simple batching helper:
def compute_all_embeddings(encoder, P_tensor, A_tensor, batch_size=64):
    device = next(encoder.parameters()).device
    encoder.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(P_tensor), batch_size):
            Pb = P_tensor[i:i+batch_size].to(device)
            Ab = A_tensor[i:i+batch_size].to(device)
            z = encoder(Pb, Ab)   # returns (B, latent_dim)
            zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)

Z = compute_all_embeddings(model.encoder, P_full, A_full, batch_size=64)  # shape (N, latent_dim)

# --- 4) Prepare simulated physical features (from CSV used in your notebooks) ---
df_sim2d = pd.read_csv("data/results_beam_force_2d++.csv")
# If the CSV rows align to your dataset indexes (the notebook uses an ID mapping), then:
# e.g., sim_feat = df_sim2d["F_N"].to_numpy().reshape(-1, 1)
# If your dataset uses a subset or re-indexes, follow same `ids` array as your notebook to slice rows.
sim_feat = df_sim2d["F_N"].to_numpy().reshape(-1, 1).astype(np.float32)  # shape (N, 1)

# --- 5) Choose a target variable y to predict with the GP ---
# (example: measured experimental Force from the Excel sheet used in notebook)
df_measured = pd.read_excel("data/Infill Inverse Results.xlsx")
# Follow the same filtering / ID mapping used in main_Force.ipynb
df_measured = df_measured.dropna(subset=["Force"]).copy()
df_measured = df_measured[(df_measured["Force"] < 590) & (df_measured["Force"] > 0)]
ids = df_measured["ID"].to_numpy().astype(int)

# Subset Z and sim_feat according to the IDs mapping
Z_sub = Z[ids]
sim_feat_sub = sim_feat[ids].reshape(len(ids), -1)
y = df_measured["Force"].to_numpy().astype(np.float32).reshape(-1)

# --- 6) Fit the DeepKernelRegressor (GP on [z, sim_feat]) ---
reg = DeepKernelRegressor(encoder=None, train_encoder=False)  # no extra encoder; using pure z
reg.fit(Z_sub, sim_feat_sub, y)  # fits sklearn GPR

# --- 7) Use regressor: predict a few samples ---
mean, std = reg.predict(Z_sub[:5], sim_feat_sub[:5], return_std=True)
print("mean:", mean[:5], "std:", std[:5])

# --- 8) Inversion: find a z that yields target Force (given phys features fixed) ---
# pick phys_features for which you want a new design (shape (1, F))
example_phys = sim_feat_sub[0:1]   # use sim features of sample 0 as the fixed physics condition
desired_force = 200.0         # the target measured force you want (example)

z_opt, y_pred_mean, y_pred_std = reg.find_embedding_for_target(
    target=desired_force,
    phys_features=example_phys,
    init_z=None,             # if None the code will attempt to infer latent dimension; else pass shape (1, latent_dim)
    prior_z=None,            # optional; pass a known z to bias solution
    prior_weight=1e-2,
    bounds=(-3.0, 3.0),      # latent space bounds per-dim
    method="L-BFGS-B"
)
print("z_opt shape:", z_opt.shape, "pred:", y_pred_mean, "+/-", y_pred_std)

# --- 9) Decode z_opt to geometry and inspect validity ---
z_tensor = torch.from_numpy(z_opt.astype(np.float32)).to(device)
with torch.no_grad():
    P_hat, A_hat, logits = model.decoder(z_tensor)   # P_hat: (1, M_full, 2), A_hat: (1, M_full, M_full)
P_hat = P_hat.squeeze(0).cpu().numpy()
A_hat = (A_hat.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)
# Save or visualize with utils.draw_sample or your plotting helper