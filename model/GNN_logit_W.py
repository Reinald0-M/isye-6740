import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict

# --------------------------
# Regressor
# --------------------------

class ForceRegressor(nn.Module):
    """z (B, latent_dim) -> scalar force (B,)"""
    def __init__(self, in_dim, hidden=256, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

    def forward(self, z):
        return self.mlp(z).squeeze(-1)  # (B,)

# --------------------------
# RWPE utilities
# --------------------------

def degree_encoding(A):
    # (B, M, 1) degree including self-loop for stability
    B, M, _ = A.shape
    I = torch.eye(M, device=A.device).unsqueeze(0)
    deg = (A + I).sum(-1, keepdim=True)
    return deg

@torch.no_grad()
def random_walk_pos_enc(A, k=16, add_self_loops=True, log_scale=False, eps=1e-8):
    """
    Random-Walk Positional Encodings (a.k.a. RWSE):
      RWPE[t-1, i] = (T^t)_{ii},  t=1..k, where T = D^{-1}(A + I)
    Returns: (B, M, k)
    Complexity: O(k * M^3) per batch (dense). For larger M, switch to sparse matmul.
    """
    B, M, _ = A.shape
    I = torch.eye(M, device=A.device).unsqueeze(0)
    Ahat = A + I if add_self_loops else A

    # Row-normalized transition matrix T = D^{-1} Ahat
    deg = Ahat.sum(-1).clamp(min=eps)                # (B, M)
    Dinv = torch.diag_embed(1.0 / deg)               # (B, M, M)
    T = Dinv @ Ahat                                  # (B, M, M)

    # Accumulate diagonals of T^t
    rw_list = []
    Tk = T.clone()
    for _ in range(k):
        diag = Tk.diagonal(dim1=-2, dim2=-1)         # (B, M)
        rw_list.append(diag)
        Tk = Tk @ T                                   # (B, M, M)

    RW = torch.stack(rw_list, dim=-1)                # (B, M, k)
    if log_scale:
        RW = torch.log(RW.clamp(min=eps))
    return RW

# --------------------------
# Building blocks
# --------------------------

class MLP(nn.Module):
    def __init__(self, dim, hidden_mult=4, dropout=0.1):
        super().__init__()
        hidden = int(hidden_mult * dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)

class GatedResidual(nn.Module):
    def __init__(self, dim): super().__init__(); self.alpha = nn.Parameter(torch.ones(1))
    def forward(self, x, y): return x + self.alpha * y

class GraphNorm(nn.Module):
    def __init__(self, dim): super().__init__(); self.ln = nn.LayerNorm(dim)
    def forward(self, x): return self.ln(x)

class LocalGCN(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.lin_self = nn.Linear(dim, dim)
        self.lin_msg  = nn.Linear(dim, dim)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, H, A):
        B, M, C = H.shape
        I = torch.eye(M, device=H.device).unsqueeze(0).expand(B, -1, -1)
        Ahat = A + I
        deg = Ahat.sum(-1).clamp(min=1e-6)
        Dm2 = torch.diag_embed(deg.pow(-0.5))
        An  = Dm2 @ Ahat @ Dm2
        msg = torch.bmm(An, self.lin_msg(H))
        out = msg + self.lin_self(H)
        return self.dropout(F.gelu(out))

class MultiheadSelfAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1, bias_dim=1):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim; self.heads = heads; self.dk = dim // heads
        self.to_q = nn.Linear(dim, dim); self.to_k = nn.Linear(dim, dim); self.to_v = nn.Linear(dim, dim)
        self.out  = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout); self.proj_drop = nn.Dropout(dropout)
        self.bias_proj = nn.Linear(bias_dim, heads)

    def forward(self, H, bias_feat=None, mask=None):
        B, N, C = H.shape
        q = self.to_q(H).view(B, N, self.heads, self.dk).transpose(1, 2)
        k = self.to_k(H).view(B, N, self.heads, self.dk).transpose(1, 2)
        v = self.to_v(H).view(B, N, self.heads, self.dk).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        if bias_feat is not None:
            Bf = self.bias_proj(bias_feat).permute(0, 3, 1, 2)  # (B, h, N, N)
            attn = attn + Bf
        if mask is not None:
            mask_ = mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(~mask_, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out  = attn @ v
        out  = out.transpose(1, 2).contiguous().view(B, N, C)
        out  = self.proj_drop(self.out(out))
        return out

class GPSLayer(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1, bias_dim=1):
        super().__init__()
        self.norm1 = GraphNorm(dim); self.local = LocalGCN(dim, dropout=dropout); self.res1 = GatedResidual(dim)
        self.norm2 = GraphNorm(dim); self.attn  = MultiheadSelfAttention(dim, heads=heads, dropout=dropout, bias_dim=bias_dim); self.res2 = GatedResidual(dim)
        self.norm3 = GraphNorm(dim); self.ffn   = MLP(dim, hidden_mult=4, dropout=dropout); self.res3 = GatedResidual(dim)

    def forward(self, H, A, attn_bias_feat):
        x = self.norm1(H)
        H_local = self.local(x[:, 1:], A)                 # exclude CLS in local
        H = self.res1(H, torch.cat([x[:, :1], H_local], dim=1))
        x = self.norm2(H)
        H_global = self.attn(x, bias_feat=attn_bias_feat)
        H = self.res2(H, H_global)
        x = self.norm3(H)
        H = self.res3(H, self.ffn(x))
        return H

# --------------------------
# Encoder with RWPE
# --------------------------

class GraphTransformerEncoder(nn.Module):
    """
    Inputs:
      P: (B, M, 2) node coords or features
      A: (B, M, M) adjacency (0/1)
    Output:
      z: (B, latent_dim)
    """
    def __init__(self, M, latent_dim, dim=256, depth=6, heads=8, rwpe_dim=16, dropout=0.1,
                 rwpe_log=False):
        super().__init__()
        self.M = M
        self.dim = dim
        self.latent_dim = latent_dim
        self.rwpe_dim = rwpe_dim
        self.rwpe_log = rwpe_log

        in_dim = 2 + 1 + rwpe_dim  # (x,y) + degree + RWPE
        self.node_embed = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)

        self.bias_dim = 2
        self.layers = nn.ModuleList([
            GPSLayer(dim=dim, heads=heads, dropout=dropout, bias_dim=self.bias_dim)
            for _ in range(depth)
        ])

        self.readout = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, latent_dim),
        )

    def _attn_bias_features(self, A):
        B, M, _ = A.shape
        N = M + 1
        A_cls = torch.ones(B, N, N, device=A.device)
        A_cls[:, 1:, 1:] = A
        eye = torch.eye(N, device=A.device).unsqueeze(0)
        A_nodiag = A_cls * (1 - eye)
        bias = torch.stack([A_nodiag, 1.0 - A_nodiag], dim=-1)  # (B, N, N, 2)
        return bias

    def forward(self, P, A):
        B, M, _ = P.shape
        assert M == self.M, f"Fixed-M encoder expects M={self.M}, got {M}"

        deg = degree_encoding(A)                             # (B, M, 1)
        RW  = random_walk_pos_enc(A, k=self.rwpe_dim, log_scale=self.rwpe_log)  # (B, M, rwpe_dim)
        X0  = torch.cat([P, deg, RW], dim=-1)               # (B, M, 2+1+rwpe_dim)
        H   = self.node_embed(X0)                           # (B, M, dim)

        cls = self.cls.expand(B, -1, -1)
        H   = torch.cat([cls, H], dim=1)                    # (B, M+1, dim)

        attn_bias_feat = self._attn_bias_features(A)

        for layer in self.layers:
            H = layer(H, A, attn_bias_feat)

        z = self.readout(H[:, 0])                           # CLS → latent
        return z

# --------------------------
# Position head
# --------------------------

class LogitPositionHead(nn.Module):
    """Predicts x,y in logit space; returns both raw logits and final [0,1] coords."""
    def __init__(self, in_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, 2)  # outputs logit(x), logit(y)
        )
    def forward(self, H):                      # H: (B, M, node_dim)
        logits_xy = self.mlp(H)                # (B, M, 2)   (unbounded)
        P_hat = torch.sigmoid(logits_xy)       # (B, M, 2)   ([0,1] for eval)
        return {"logits_xy": logits_xy, "P_hat": P_hat}

# --------------------------
# Decoder & Autoencoder
# --------------------------

class GraphDecoder(nn.Module):
    def __init__(self, M, latent_dim, node_dim=128, edge_hidden=128, edge_temp=1.0):
        super().__init__()
        self.M = M
        self.node_dim = node_dim
        self.edge_temp = nn.Parameter(torch.tensor(float(edge_temp)))

        self.dec_nodes = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, M * node_dim)
        )
        # NEW: logit-space head
        self.node_head = LogitPositionHead(node_dim)

        self.edge_pair = nn.Sequential(
            nn.Linear(2 * node_dim, edge_hidden), nn.GELU(),
            nn.Linear(edge_hidden, edge_hidden), nn.GELU(),
            nn.Linear(edge_hidden, 1)
        )

    @staticmethod
    def _symm_no_diag(MAT):
        MAT = 0.5 * (MAT + MAT.transpose(1, 2))
        B, N, _ = MAT.shape
        eye = torch.eye(N, device=MAT.device).unsqueeze(0)
        return MAT * (1 - eye) + (-10.0) * eye

    def forward(self, z):
        B = z.size(0)
        H = self.dec_nodes(z).view(B, self.M, self.node_dim)

        # Positions (dict with logits + P_hat)
        pos_out = self.node_head(H)
        P_hat = pos_out["P_hat"]

        # Edges unchanged
        Hi = H.unsqueeze(2).expand(-1, -1, self.M, -1)
        Hj = H.unsqueeze(1).expand(-1, self.M, -1, -1)
        pair = torch.cat([Hi, Hj], dim=-1)
        logits = self.edge_pair(pair).squeeze(-1)
        logits = self._symm_no_diag(logits)
        logits = logits / self.edge_temp.clamp(min=1e-3)
        A_hat = torch.sigmoid(logits)

        return pos_out, A_hat, logits

class GraphAutoencoder(nn.Module):
    def __init__(self, M, latent_dim=256, enc_dim=256, enc_depth=6, enc_heads=8, rwpe_dim=16,
                 dec_node_dim=128, edge_hidden=128, edge_temp=1.0, dropout=0.1, rwpe_log=False):
        super().__init__()
        self.encoder = GraphTransformerEncoder(
            M=M, latent_dim=latent_dim, dim=enc_dim, depth=enc_depth, heads=enc_heads,
            rwpe_dim=rwpe_dim, dropout=dropout, rwpe_log=rwpe_log
        )
        self.decoder = GraphDecoder(
            M=M, latent_dim=latent_dim, node_dim=dec_node_dim,
            edge_hidden=edge_hidden, edge_temp=edge_temp
        )
        self.force_head = ForceRegressor(in_dim=latent_dim, hidden=256, dropout=dropout)

    def forward(self, P, A):
        z = self.encoder(P, A)
        pos_out, A_hat, logits = self.decoder(z)
        F_hat = self.force_head(z)  # (B,)
        return z, pos_out, A_hat, logits, F_hat

