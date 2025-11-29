"""Deep Kernel-style Gaussian Process regressor wrapper

This module implements a practical, easy-to-use regressor that combines
latent embeddings (from a graph autoencoder) with simulated physical
features and applies a Gaussian Process regressor to predict crash-force
performance with calibrated uncertainty estimates.

Design choices and notes:
- Keep dependencies minimal and generic: numpy, torch, scikit-learn, joblib.
- Provide an optional small PyTorch encoder network that can be trained
  via an MSE objective prior to fitting the GP (a lightweight DKL proxy).
- If embeddings are already computed by the GAE, pass them directly and
  set `train_encoder=False`.
- The GP is a scikit-learn GaussianProcessRegressor wrapped to expose
  both mean predictions and predictive standard deviations.

API summary:
- class DeepKernelRegressor
  - fit(embeddings, phys_features, y, val_split=0.1, encoder_epochs=50, ...)
  - predict(embeddings, phys_features, return_std=True)
  - save(path_prefix) / load(path_prefix)

Example usage (see bottom of file):
  - Provide precomputed `embeddings` (N x D) and `phys_features` (N x F)
  - Call .fit(...) then .predict(...)

This file is intentionally self-contained and documented so you can adapt
it for your project. It does not attempt to implement exact Bayesian DKL
inference (that's more involved and typically uses GPyTorch), but it
implements a pragmatic, data-efficient pipeline matching the description
in your proposal.
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import joblib
from scipy.optimize import minimize


class SmallEncoder(nn.Module):
    """Simple MLP encoder used to refine / compress provided embeddings.

    The encoder is optional: if you already have latent embeddings from a
    Graph Autoencoder, pass them straight to the regressor and set
    `train_encoder=False`. If you'd like the regressor to slightly adapt
    the embeddings to the target (pre-GP), set `train_encoder=True` and
    optionally pass an encoder instance.
    """

    def __init__(self, in_dim: int, hidden: int = 128, out_dim: Optional[int] = None):
        super().__init__()
        if out_dim is None:
            out_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepKernelRegressor:
    """Wrapper combining a (optional) torch encoder and sklearn GPR.

    Inputs to fit/predict are two numpy arrays:
      - embeddings: shape (N, D_latent) — latent vectors from GAE
      - phys_features: shape (N, F) — simulated physical features (scalars)

    The wrapper concatenates [embeddings, phys_features] and fits a
    GaussianProcessRegressor. Optionally, it trains the encoder first on
    the regression target (MSE) to slightly adapt the embeddings for the
    downstream GP.
    """

    def __init__(
        self,
        encoder: Optional[nn.Module] = None,
        train_encoder: bool = False,
        gp_kernel: Optional[object] = None,
        random_state: int = 0,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder
        self.train_encoder = train_encoder
        if self.encoder is not None:
            self.encoder.to(self.device)

        if gp_kernel is None:
            # Standard RBF with a white noise term and a constant scale.
            gp_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-6)

        self.gp = GaussianProcessRegressor(kernel=gp_kernel, normalize_y=True, random_state=random_state)
        # dimensions recorded after fit
        self._latent_dim: Optional[int] = None
        self._phys_dim: int = 0

    # ------------------ Utilities ------------------
    def _concat_inputs(self, embeddings: np.ndarray, phys_features: Optional[np.ndarray]) -> np.ndarray:
        # If phys_features is None but the regressor was trained with a
        # physical feature dimension, provide zeros so shapes match.
        if phys_features is None:
            if getattr(self, "_phys_dim", 0) and self._phys_dim > 0:
                zeros = np.zeros((embeddings.shape[0], self._phys_dim), dtype=embeddings.dtype)
                return np.concatenate([embeddings, zeros], axis=1)
            return embeddings
        return np.concatenate([embeddings, phys_features], axis=1)

    def _encode(self, embeddings: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Pass numpy embeddings through the encoder (if provided).

        Returns numpy array of encoded features on CPU.
        """
        if self.encoder is None:
            return embeddings

        self.encoder.eval()
        X = torch.from_numpy(embeddings.astype(np.float32)).to(self.device)
        with torch.no_grad():
            Z = self.encoder(X).cpu().numpy()
        return Z

    # ------------------ Training helpers ------------------
    def _train_encoder(self, embeddings: np.ndarray, phys_features: Optional[np.ndarray], y: np.ndarray, *,
                       epochs: int = 100, lr: float = 1e-3, batch_size: int = 128, val_split: float = 0.1):
        """Train encoder to regress to y (MSE). This is a pragmatic step to
        adapt the embedding space for the downstream GP. It's not full
        DKL, but often helpful in practice.
        """
        assert self.encoder is not None, "No encoder available to train"

        X = self._concat_inputs(embeddings, phys_features)
        N = X.shape[0]
        # Use simple supervised MSE on the concatenated input; the encoder
        # will learn to transform the provided embeddings (or input chunk)
        # into a representation that better explains y.
        idx = np.arange(N)
        split = int(N * (1 - val_split))
        train_idx = idx[:split]
        val_idx = idx[split:]

        optimizer = optim.Adam(self.encoder.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        X_all = torch.from_numpy(X.astype(np.float32)).to(self.device)
        y_all = torch.from_numpy(y.astype(np.float32)).to(self.device).view(-1, 1)

        for epoch in range(epochs):
            self.encoder.train()
            # simple full-batch or mini-batch
            perm = np.random.permutation(split)
            for i in range(0, split, batch_size):
                batch_idx = train_idx[perm[i:i+batch_size]]
                xb = X_all[batch_idx]
                yb = y_all[batch_idx]
                optimizer.zero_grad()
                zb = self.encoder(xb)
                # map to scalar via a linear head for direct regression
                # create a temporary linear head on the fly
                pred = zb.mean(dim=1, keepdim=True) if zb.dim() == 2 else zb
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()

            # optional: compute val loss every few epochs (kept lightweight)
            if (epoch + 1) % max(1, epochs // 10) == 0 and len(val_idx) > 0:
                self.encoder.eval()
                with torch.no_grad():
                    zv = self.encoder(X_all[val_idx])
                    pv = zv.mean(dim=1, keepdim=True)
                    val_loss = loss_fn(pv, y_all[val_idx]).item()
                # We don't print by default to keep the method silent; callers
                # can print or log if desired.

    # ------------------ Public API ------------------
    def fit(self,
            embeddings: np.ndarray,
            phys_features: Optional[np.ndarray],
            y: np.ndarray,
            *,
            encoder_epochs: int = 50,
            encoder_lr: float = 1e-3,
            encoder_batch_size: int = 128,
            val_split: float = 0.1,
            ): 
        """Fit the model.

        Parameters:
          embeddings: (N, D) latent vectors from GAE (numpy)
          phys_features: (N, F) simulated physical features (numpy) or None
          y: (N,) regression targets (numpy)

        Behavior:
          - If encoder exists and train_encoder is True: train encoder via
            MSE for `encoder_epochs` on the concatenated inputs.
          - Encode embeddings (if encoder present), concatenate with
            phys_features, then fit a sklearn GaussianProcessRegressor.
        """
        assert embeddings.ndim == 2
        assert y.ndim == 1

        # Optionally train encoder to adapt embeddings
        if self.encoder is not None and self.train_encoder:
            # temporarily store and set encoder lr etc. via helper
            # the helper references self.encoder and will run on self.device
            self._train_encoder(embeddings, phys_features, y,
                                epochs=encoder_epochs, lr=encoder_lr,
                                batch_size=encoder_batch_size, val_split=val_split)

        # produce final embeddings to feed the GP
        Z = self._encode(embeddings)
        X = self._concat_inputs(Z, phys_features)

        # record dims for later use in inversion helpers
        self._latent_dim = Z.shape[1]
        self._phys_dim = phys_features.shape[1] if phys_features is not None else 0

        # Fit GP (sklearn) on CPU numpy arrays
        self.gp.fit(X, y)

    def predict(self, embeddings: np.ndarray, phys_features: Optional[np.ndarray], *, return_std: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (mean, std) for inputs.

        If `return_std` is False, the second element returned will be None.
        """
        Z = self._encode(embeddings)
        X = self._concat_inputs(Z, phys_features)
        if return_std:
            mean, std = self.gp.predict(X, return_std=True)
            return mean, std
        mean = self.gp.predict(X, return_std=False)
        return mean, None

    def find_embedding_for_target(
        self,
        target: float,
        phys_features: Optional[np.ndarray],
        init_z: Optional[np.ndarray] = None,
        prior_z: Optional[np.ndarray] = None,
        prior_weight: float = 1e-2,
        bounds: Optional[Tuple[float, float]] = None,
        method: str = "L-BFGS-B",
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Find a latent embedding z (1 x D) whose GP-predicted mean matches `target`.

        This treats the trained GaussianProcessRegressor as a black-box function
        f(z) = GP.predict([z, phys_features]) and minimizes (f(z) - target)^2
        using a derivative-free / black-box optimizer (SciPy's L-BFGS-B over z).

        Returns: (z_opt, y_pred_mean, y_pred_std)

        Notes:
          - `phys_features` should be shape (1, F) or None.
          - `init_z` if None will be sampled from N(0, 0.1).
          - `prior_z` and `prior_weight` add a quadratic regularizer to keep
            the solution near known latent regions (helpful for decoding validity).
        """
        # prepare phys_features for concatenation
        if phys_features is None:
            phys_arr = None
        else:
            phys_arr = np.asarray(phys_features).reshape(1, -1)

        # dimension of latent vector
        if init_z is None:
            # try to get a reasonable D from GP if available
            # assume GP was trained on concatenated [z, phys_feats]
            # fallback: require user to provide init_z
            # prefer recorded latent_dim from fit
            if getattr(self, "_latent_dim", None) is not None:
                D = int(self._latent_dim)
            elif hasattr(self.gp, "X_train_") and self.gp.X_train_.shape[1] > 0:
                D = self.gp.X_train_.shape[1] - (phys_arr.shape[1] if phys_arr is not None else 0)
            else:
                raise ValueError("init_z must be provided when GP training data unavailable to infer dimension")
            init_z = np.zeros((1, D), dtype=float) + 1e-2 * np.random.randn(1, D)
        init_z = np.asarray(init_z).reshape(1, -1)
        D = init_z.shape[1]

        x0 = init_z.ravel()

        def obj(x_flat):
            z = x_flat.reshape(1, D)
            mean, _ = self.predict(z, phys_arr, return_std=True)
            err = float((mean.ravel()[0] - float(target)) ** 2)
            if prior_z is not None:
                prior_z_arr = np.asarray(prior_z).reshape(1, -1)
                reg = prior_weight * float(((z - prior_z_arr) ** 2).sum())
            else:
                reg = 0.0
            return err + reg

        # bounds for each latent dim
        if bounds is not None:
            b = [bounds] * D
        else:
            b = [(-5.0, 5.0)] * D

        res = minimize(obj, x0, method=method, bounds=b, options=options)
        z_opt = res.x.reshape(1, -1)
        mean_opt, std_opt = self.predict(z_opt, phys_arr, return_std=True)
        return z_opt, float(mean_opt.ravel()[0]), float(std_opt.ravel()[0])

    def find_embedding_with_decode_penalty(
        self,
        target: float,
        phys_features: Optional[np.ndarray],
        decode_fn,  # callable: z_numpy (1,D) -> (P_hat (M,2), A_hat (M,M))
        validity_fn: Optional[callable] = None,
        init_z: Optional[np.ndarray] = None,
        prior_z: Optional[np.ndarray] = None,
        prior_weight: float = 1e-2,
        invalid_penalty: float = 1e3,
        bounds: Optional[Tuple[float, float]] = None,
        method: str = "L-BFGS-B",
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Find z that matches target while penalizing decoded invalid geometry.

        - decode_fn: function mapping z numpy (1,D) -> (P_hat (M,2), A_hat (M,M)).
        - validity_fn: function mapping (P_hat, A_hat) -> float penalty (0 = valid, >0 invalid cost).
          If None, a default connectivity-based validator is used (checks for a path between
          bottom and top nodes in the full cell using y-coordinate thresholds).

        The optimizer minimizes: (GP_mean(z) - target)^2 + prior_weight * ||z-prior||^2 + invalid_penalty * validity_cost
        where validity_cost is returned by validity_fn (0 for valid geometries).
        """
        if phys_features is None:
            phys_arr = None
        else:
            phys_arr = np.asarray(phys_features).reshape(1, -1)

        if init_z is None:
            if hasattr(self.gp, "X_train_") and self.gp.X_train_.shape[1] > 0:
                # prefer recorded latent_dim if available
                if getattr(self, "_latent_dim", None) is not None:
                    D = int(self._latent_dim)
                else:
                    D = self.gp.X_train_.shape[1] - (phys_arr.shape[1] if phys_arr is not None else 0)
            else:
                raise ValueError("init_z must be provided when GP training data unavailable to infer dimension")
            init_z = np.zeros((1, D), dtype=float) + 1e-2 * np.random.randn(1, D)
        init_z = np.asarray(init_z).reshape(1, -1)
        D = init_z.shape[1]

        # default validity: check connectivity from bottom (y<0.05) to top (y>0.95)
        def default_validity(P_hat, A_hat):
            # P_hat: (M,2), A_hat: (M,M) binary
            M = P_hat.shape[0]
            top_idx = [i for i in range(M) if P_hat[i, 1] > 0.95]
            bot_idx = [i for i in range(M) if P_hat[i, 1] < 0.05]
            if len(top_idx) == 0 or len(bot_idx) == 0:
                return 1.0  # invalid
            # BFS from any bottom to see if any top reachable
            adj = (A_hat > 0.5).astype(int)
            from collections import deque
            visited = [False] * M
            q = deque(bot_idx)
            for b in bot_idx:
                visited[b] = True
            while q:
                u = q.popleft()
                if u in top_idx:
                    return 0.0
                for v in range(M):
                    if adj[u, v] and not visited[v]:
                        visited[v] = True
                        q.append(v)
            return 1.0  # not connected

        validity = validity_fn if validity_fn is not None else default_validity

        x0 = init_z.ravel()

        def obj(x_flat):
            z = x_flat.reshape(1, D)
            mean, _ = self.predict(z, phys_arr, return_std=True)
            err = float((mean.ravel()[0] - float(target)) ** 2)
            if prior_z is not None:
                prior_z_arr = np.asarray(prior_z).reshape(1, -1)
                reg = prior_weight * float(((z - prior_z_arr) ** 2).sum())
            else:
                reg = 0.0

            # decode and compute validity cost
            try:
                P_hat, A_hat = decode_fn(z)
                vcost = float(validity(P_hat, A_hat))
            except Exception:
                # if decode fails, assign a large penalty
                vcost = 1.0

            return err + reg + invalid_penalty * vcost

        if bounds is not None:
            b = [bounds] * D
        else:
            b = [(-5.0, 5.0)] * D

        res = minimize(obj, x0, method=method, bounds=b, options=options)
        z_opt = res.x.reshape(1, -1)
        mean_opt, std_opt = self.predict(z_opt, phys_arr, return_std=True)
        return z_opt, float(mean_opt.ravel()[0]), float(std_opt.ravel()[0])

    def save(self, path_prefix: str) -> None:
        """Save both the GP and encoder (if present).

        - GP is saved with joblib to `{path_prefix}.gp.jbl`
        - Encoder is saved with torch.save to `{path_prefix}.encoder.pt`
        """
        joblib.dump(self.gp, f"{path_prefix}.gp.jbl")
        if self.encoder is not None:
            torch.save(self.encoder.state_dict(), f"{path_prefix}.encoder.pt")

    def load(self, path_prefix: str) -> None:
        """Load GP and encoder state (if encoder exists).

        The caller must have created the regressor object with a compatible
        encoder architecture if an encoder state is present on disk.
        """
        self.gp = joblib.load(f"{path_prefix}.gp.jbl")
        if self.encoder is not None:
            state = torch.load(f"{path_prefix}.encoder.pt", map_location=self.device)
            self.encoder.load_state_dict(state)


if __name__ == "__main__":
    # Quick synthetic demo that shows usage. This will run if you execute
    # `python model/deep_kernel_regressor.py`.
    print("Running quick demo of DeepKernelRegressor on synthetic data...")
    rng = np.random.RandomState(0)
    N = 200
    D_latent = 16
    F_phys = 3

    # Synthetic latent embeddings (e.g. from GAE)
    embeddings = rng.normal(size=(N, D_latent)).astype(np.float32)
    # Synthetic physical features (e.g. simple beam model numbers)
    phys = rng.uniform(low=0.0, high=1.0, size=(N, F_phys)).astype(np.float32)
    # Synthetic target (nonlinear function + noise)
    y = (embeddings[:, :2].sum(axis=1) * 2.0 + phys.sum(axis=1) * 3.0 + rng.normal(scale=0.1, size=N)).astype(np.float32)

    # Create regressor with a trainable encoder
    enc = SmallEncoder(in_dim=D_latent + F_phys, hidden=64, out_dim=32)
    reg = DeepKernelRegressor(encoder=enc, train_encoder=True)
    reg.fit(embeddings, phys, y, encoder_epochs=40)

    mean, std = reg.predict(embeddings[:5], phys[:5], return_std=True)
    print("pred mean:", mean[:5])
    print("pred std:", std[:5])
