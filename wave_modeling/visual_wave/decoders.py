"""Lightweight decoders, anti-shrinkage ablations, and spatial anchor fusion.

Implements a KISS-ordered suite of decoders evaluated strictly with inner
temporal validation (last 25% of training frames, zero test leakage):
  - D0: RidgeDecoder (closed-form GPU ridge regression, baseline anchor)
  - D1: PCARidgeDecoder (train-fitted truncated SVD/PCA + ridge)
  - D2: PCAMLPDecoder (PCA + ridge-initialized residual bottleneck MLP)
  - D3: UVAugmentWrapper (optional normalized spatial image coordinates, NO time)
  - D4: ValCalWrapper (inner-val std-matching amplitude calibration diagnostic)

And two spatial anchor fusion schemes for sparse stereo + dense visual completion:
  - GaussianBlendFusion (in-hull Gaussian blend with Delaunay, out-hull visual)
  - ResidualAnchorFusion (simple-Kriging residual correction over visual prior)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree


def compute_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    err = pred - y
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    r = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 1e-8 and np.std(y) > 1e-8 else 0.0
    amp_r = float(np.std(pred) / (np.std(y) + 1e-8))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "r": r, "AmpR": amp_r}


def make_inner_val_mask(frames: np.ndarray, train_frac: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Chronological inner split on unique training frames (no future leakage)."""
    frames = np.asarray(frames, dtype=np.int64)
    u_f = np.sort(np.unique(frames))
    if len(u_f) < 4:
        cut_i = max(1, int(train_frac * len(frames)))
        in_tr = np.zeros(len(frames), dtype=bool)
        in_tr[:cut_i] = True
        return in_tr, ~in_tr
    cut_f = u_f[int(train_frac * len(u_f))]
    in_tr = frames <= cut_f
    in_va = ~in_tr
    if in_va.sum() < 20 or in_tr.sum() < 30:
        cut_i = max(1, int(train_frac * len(frames)))
        in_tr = np.zeros(len(frames), dtype=bool)
        in_tr[:cut_i] = True
        in_va = ~in_tr
    return in_tr, in_va


def _solve_ridge_torch(A: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    n_s, d = A.shape
    if n_s < d:
        K = A @ A.T
        K.diagonal().add_(alpha)
        return A.T @ torch.linalg.solve(K, y)
    G = A.T @ A
    G.diagonal().add_(alpha)
    return torch.linalg.solve(G, A.T @ y)


def _standardize_fit(X: torch.Tensor, eps: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True)
    active = (sd > eps).float()
    sd_safe = torch.where(sd > eps, sd, torch.ones_like(sd))
    Xs = ((X - mu) / sd_safe) * active
    return Xs, mu, sd_safe, active


def _standardize_apply(X: torch.Tensor, mu: torch.Tensor, sd_safe: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return ((X - mu) / sd_safe) * active


def _fit_pca_basis(X: torch.Tensor, k_max: int, seed: int = 42) -> torch.Tensor:
    """Truncated SVD right singular vectors V (D, k) fitted strictly on X (centered)."""
    n_s, d = X.shape
    k = min(k_max, n_s - 1, d)
    if k <= 0:
        return torch.eye(d, device=X.device, dtype=X.dtype)
    if min(n_s, d) <= 2048:
        # Exact thin SVD is fast and deterministic on GPU
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        return Vh[:k].T.contiguous()
    gen = torch.Generator(device=X.device)
    gen.manual_seed(seed)
    q = min(k + 16, min(n_s, d))
    # Randomized SVD via torch.svd_lowrank with fixed RNG state
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(X.device) if X.is_cuda else None
    torch.manual_seed(seed)
    if X.is_cuda:
        torch.cuda.manual_seed(seed)
    try:
        _, _, V = torch.svd_lowrank(X, q=q, niter=4)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, X.device)
    return V[:, :k].contiguous()


@dataclass
class DecoderResult:
    name: str
    val_metrics: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class BaseDecoder:
    name: str = "BaseDecoder"

    def __init__(self, device: Optional[str | torch.device] = None) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.info: dict[str, Any] = {}
        self.val_pred_: Optional[np.ndarray] = None
        self.val_true_: Optional[np.ndarray] = None

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        tr_frames: np.ndarray,
        uv_tr: Optional[np.ndarray] = None,
    ) -> "BaseDecoder":
        raise NotImplementedError

    def predict(
        self,
        X_te: np.ndarray,
        uv_te: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError


class RidgeDecoder(BaseDecoder):
    """D0: Closed-form GPU ridge regression with strict inner-train standardization & exact LOO."""

    def __init__(
        self,
        alphas: Sequence[float] = (
            0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0,
            1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0,
        ),
        device: Optional[str | torch.device] = None,
        name: str = "D0_Ridge",
    ) -> None:
        super().__init__(device=device)
        self.alphas = tuple(float(a) for a in alphas)
        self.name = name
        self._state: dict[str, Any] = {}

    @torch.inference_mode()
    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        tr_frames: np.ndarray,
        uv_tr: Optional[np.ndarray] = None,
    ) -> "RidgeDecoder":
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)

        in_tr_np, in_va_np = make_inner_val_mask(tr_frames, 0.75)
        in_tr = torch.from_numpy(in_tr_np).to(self.device)
        in_va = torch.from_numpy(in_va_np).to(self.device)

        best_a = 1000.0
        best_mse = float("inf")
        best_va_pred = None
        if int(in_va.sum().item()) >= 20 and int(in_tr.sum().item()) >= 30:
            # Fit standardization & target mean STRICTLY on inner-train (zero inner-val leak)
            A_in, mu_in, sd_in, act_in = _standardize_fit(X[in_tr])
            A_va = _standardize_apply(X[in_va], mu_in, sd_in, act_in)
            ym_in = y[in_tr].mean()
            y_in = y[in_tr] - ym_in
            y_va = y[in_va] - ym_in
            dual = A_in.shape[0] < A_in.shape[1]
            gram = A_in @ A_in.T if dual else A_in.T @ A_in
            rhs = y_in if dual else A_in.T @ y_in
            val_design = A_va @ A_in.T if dual else A_va
            system = None
            for a in self.alphas:
                system = gram.clone()
                system.diagonal().add_(a)
                pv = val_design @ torch.linalg.solve(system, rhs)
                mse = float(((pv - y_va) ** 2).mean().item())
                if mse < best_mse:
                    best_mse, best_a = mse, a
                    best_va_pred = (pv + ym_in).cpu().numpy()
            del A_in, A_va, gram, val_design, system

        # Refit cleanly on ALL training frames using selected best_a
        Xs, mu, sd_safe, active = _standardize_fit(X)
        ym = y.mean()
        yc = y - ym
        w_full = _solve_ridge_torch(Xs, yc, best_a)
        self._state = {
            "w": w_full, "mu": mu, "sd_safe": sd_safe, "active": active, "ym": ym, "alpha": best_a
        }
        self.val_pred_ = best_va_pred
        self.val_true_ = np.asarray(y_tr, dtype=np.float64)[in_va_np] if best_va_pred is not None else None
        self.info = {
            "best_alpha": best_a,
            "val_rmse": float(np.sqrt(best_mse)) if np.isfinite(best_mse) else float("nan"),
        }
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray, uv_te: Optional[np.ndarray] = None) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        return (Xs @ s["w"] + s["ym"]).cpu().numpy()

    @torch.inference_mode()
    def predict_loo_train(self, X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        """Exact closed-form Leave-One-Out predictions on training anchors via Hat matrix diagonal.

        Avoids in-sample residual collapse when feeding ridge priors into ResidualAnchorFusion.
        """
        s = self._state
        a = float(s["alpha"])
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
        A = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        pred_in = A @ s["w"] + s["ym"]
        n_s, d = A.shape
        if n_s < d:
            K = A @ A.T
            K.diagonal().add_(a)
            K_inv = torch.linalg.inv(K)
            h_ridge = 1.0 - a * torch.diagonal(K_inv)
        else:
            G = A.T @ A
            G.diagonal().add_(a)
            M = torch.linalg.solve(G, A.T)
            h_ridge = (A * M.T).sum(dim=1)
        denom = (1.0 - (1.0 / max(n_s, 1)) - h_ridge).clamp(min=1e-3)
        pred_loo = y - (y - pred_in) / denom
        return pred_loo.cpu().numpy()


class PCARidgeDecoder(BaseDecoder):
    """D1: Train-fitted truncated PCA + Ridge with expanded (k, alpha) grid."""

    def __init__(
        self,
        k_grid: Sequence[int] = (64, 128, 256, 512),
        alphas: Sequence[float] = (
            0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0,
            1000.0, 3000.0, 10000.0, 30000.0,
        ),
        use_uv: bool = False,
        uv_weight: float = 1.0,
        device: Optional[str | torch.device] = None,
        name: str = "D1_PCARidge",
    ) -> None:
        super().__init__(device=device)
        self.k_grid = tuple(int(k) for k in k_grid)
        self.alphas = tuple(float(a) for a in alphas)
        self.use_uv = use_uv
        self.uv_weight = float(uv_weight)
        self.name = name
        self._state: dict[str, Any] = {}

    def _augment_uv(
        self,
        Z: torch.Tensor,
        uv_np: Optional[np.ndarray],
        uv_mu: Optional[torch.Tensor] = None,
        uv_sd: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_uv or uv_np is None:
            return Z, None, None
        uv = torch.from_numpy(np.asarray(uv_np, dtype=np.float32)).to(self.device)
        if uv_mu is None or uv_sd is None:
            uv_mu = uv.mean(dim=0, keepdim=True)
            uv_sd = uv.std(dim=0, keepdim=True).clamp(min=1e-4)
        uv_s = ((uv - uv_mu) / uv_sd) * self.uv_weight
        return torch.cat([Z, uv_s], dim=1), uv_mu, uv_sd

    @torch.inference_mode()
    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        tr_frames: np.ndarray,
        uv_tr: Optional[np.ndarray] = None,
    ) -> "PCARidgeDecoder":
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
        in_tr_np, in_va_np = make_inner_val_mask(tr_frames, 0.75)
        in_tr = torch.from_numpy(in_tr_np).to(self.device)
        in_va = torch.from_numpy(in_va_np).to(self.device)

        # Fit standardization & PCA strictly on inner-train when selecting (k, alpha)
        X_in_s, mu_in, sd_in, act_in = _standardize_fit(X[in_tr])
        X_va_s = _standardize_apply(X[in_va], mu_in, sd_in, act_in)
        ym_in = y[in_tr].mean()
        y_in_c = y[in_tr] - ym_in
        y_va_c = y[in_va] - ym_in

        k_max = min(max(self.k_grid), X_in_s.shape[0] - 1, X_in_s.shape[1])
        V_in = _fit_pca_basis(X_in_s, k_max=k_max, seed=42)
        Z_in_all = X_in_s @ V_in
        Z_va_all = X_va_s @ V_in

        uv_in = uv_tr[in_tr_np] if (self.use_uv and uv_tr is not None) else None
        uv_va = uv_tr[in_va_np] if (self.use_uv and uv_tr is not None) else None

        best_k = min(128, V_in.shape[1])
        best_a = 300.0
        best_mse = float("inf")
        best_va_pred = None

        for k in self.k_grid:
            k_eff = min(k, V_in.shape[1])
            if k_eff < 4:
                continue
            Zk_in = Z_in_all[:, :k_eff]
            Zk_va = Z_va_all[:, :k_eff]
            z_sd = Zk_in.std(dim=0, keepdim=True).clamp(min=1e-4)
            Zk_in_n = Zk_in / z_sd
            Zk_va_n = Zk_va / z_sd
            Zk_in_n, uv_mu_i, uv_sd_i = self._augment_uv(Zk_in_n, uv_in)
            Zk_va_n, _, _ = self._augment_uv(Zk_va_n, uv_va, uv_mu_i, uv_sd_i)
            for a in self.alphas:
                w = _solve_ridge_torch(Zk_in_n, y_in_c, a)
                pv = Zk_va_n @ w
                mse = float(((pv - y_va_c) ** 2).mean().item())
                if mse < best_mse:
                    best_mse, best_k, best_a = mse, k_eff, a
                    best_va_pred = (pv + ym_in).cpu().numpy()

        # Refit on full train split using selected (best_k, best_a)
        Xs, mu, sd_safe, active = _standardize_fit(X)
        ym = y.mean()
        yc = y - ym
        V_full = _fit_pca_basis(Xs, k_max=best_k, seed=42)
        Z_full = Xs @ V_full
        z_sd_full = Z_full.std(dim=0, keepdim=True).clamp(min=1e-4)
        Z_full_n = Z_full / z_sd_full
        Z_full_n, uv_mu, uv_sd = self._augment_uv(Z_full_n, uv_tr)
        w_full = _solve_ridge_torch(Z_full_n, yc, best_a)

        self._state = {
            "mu": mu, "sd_safe": sd_safe, "active": active,
            "V": V_full, "z_sd": z_sd_full, "w": w_full, "ym": ym,
            "uv_mu": uv_mu, "uv_sd": uv_sd,
        }
        self.val_pred_ = best_va_pred
        self.val_true_ = np.asarray(y_tr, dtype=np.float64)[in_va_np] if best_va_pred is not None else None
        self.info = {
            "best_k": int(best_k),
            "best_alpha": float(best_a),
            "val_rmse": float(np.sqrt(best_mse)) if np.isfinite(best_mse) else float("nan"),
        }
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray, uv_te: Optional[np.ndarray] = None) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        Z = (Xs @ s["V"]) / s["z_sd"]
        Z, _, _ = self._augment_uv(Z, uv_te, s["uv_mu"], s["uv_sd"])
        return (Z @ s["w"] + s["ym"]).cpu().numpy()


class _ResidualBottleneckMLP(nn.Module):
    """Linear ridge skip + zero-initialized nonlinear bottleneck residual."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Zero-init final residual projection so training starts exactly at Ridge solution
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.linear(x) + self.net(x)).squeeze(-1)


class PCAMLPDecoder(BaseDecoder):
    """D2: Train-fitted PCA + Ridge-initialized Residual Bottleneck MLP.

    Hyperparameters (best_k, ridge init alpha, early-stop epoch) are strictly
    chosen on the chronological inner validation split. Final model refits on
    all training frames for the exact inner-val optimal epoch count.
    """

    def __init__(
        self,
        k_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        lr: float = 1.5e-3,
        weight_decay: float = 2e-2,
        max_epochs: int = 120,
        loss_type: str = "mse",
        use_uv: bool = False,
        uv_weight: float = 1.0,
        seed: int = 42,
        device: Optional[str | torch.device] = None,
        name: str = "D2_PCAResMLP",
    ) -> None:
        super().__init__(device=device)
        self.k_dim = int(k_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_epochs = int(max_epochs)
        self.loss_type = loss_type
        self.use_uv = use_uv
        self.uv_weight = float(uv_weight)
        self.seed = int(seed)
        self.name = name
        self._state: dict[str, Any] = {}

    def _augment_uv(
        self,
        Z: torch.Tensor,
        uv_np: Optional[np.ndarray],
        uv_mu: Optional[torch.Tensor] = None,
        uv_sd: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_uv or uv_np is None:
            return Z, None, None
        uv = torch.from_numpy(np.asarray(uv_np, dtype=np.float32)).to(self.device)
        if uv_mu is None or uv_sd is None:
            uv_mu = uv.mean(dim=0, keepdim=True)
            uv_sd = uv.std(dim=0, keepdim=True).clamp(min=1e-4)
        uv_s = ((uv - uv_mu) / uv_sd) * self.uv_weight
        return torch.cat([Z, uv_s], dim=1), uv_mu, uv_sd

    def _init_model_from_ridge(self, Z: torch.Tensor, yc: torch.Tensor, ridge_alpha: float) -> _ResidualBottleneckMLP:
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.seed)
        mdl = _ResidualBottleneckMLP(Z.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout).to(self.device)
        with torch.no_grad():
            w = _solve_ridge_torch(Z, yc, ridge_alpha)
            mdl.linear.weight.copy_(w.unsqueeze(0))
            mdl.linear.bias.zero_()
        return mdl

    def _criterion(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "huber":
            return nn.functional.huber_loss(pred, target, delta=10.0)
        return nn.functional.mse_loss(pred, target)

    def _train_epochs(
        self,
        Z_tr: torch.Tensor,
        y_tr_c: torch.Tensor,
        ridge_alpha: float,
        epochs: int,
        Z_va: Optional[torch.Tensor] = None,
        y_va_c: Optional[torch.Tensor] = None,
    ) -> tuple[_ResidualBottleneckMLP, int, float, Optional[np.ndarray]]:
        mdl = self._init_model_from_ridge(Z_tr, y_tr_c, ridge_alpha)
        opt = torch.optim.AdamW(mdl.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

        n = len(Z_tr)
        batch_size = min(512, max(64, n // 4))
        best_ep = 0
        best_val_mse = float("inf")
        best_va_pred: Optional[np.ndarray] = None
        best_state = {k: v.detach().clone() for k, v in mdl.state_dict().items()}

        if Z_va is not None and y_va_c is not None:
            mdl.eval()
            with torch.no_grad():
                pv0 = mdl(Z_va)
                best_val_mse = float(((pv0 - y_va_c) ** 2).mean().item())
                best_va_pred = pv0.cpu().numpy()

        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + 17)
        for ep in range(1, epochs + 1):
            mdl.train()
            perm = torch.randperm(n, generator=gen, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = self._criterion(mdl(Z_tr[idx]), y_tr_c[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()

            if Z_va is not None and y_va_c is not None:
                mdl.eval()
                with torch.no_grad():
                    pv = mdl(Z_va)
                    mse = float(((pv - y_va_c) ** 2).mean().item())
                    if mse < best_val_mse:
                        best_val_mse = mse
                        best_ep = ep
                        best_va_pred = pv.cpu().numpy()
                        best_state = {k: v.detach().clone() for k, v in mdl.state_dict().items()}

        if Z_va is not None:
            mdl.load_state_dict(best_state)
        mdl.eval()
        return mdl, best_ep, best_val_mse, best_va_pred

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        tr_frames: np.ndarray,
        uv_tr: Optional[np.ndarray] = None,
    ) -> "PCAMLPDecoder":
        with torch.no_grad():
            X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
            y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
            in_tr_np, in_va_np = make_inner_val_mask(tr_frames, 0.75)
            in_tr = torch.from_numpy(in_tr_np).to(self.device)
            in_va = torch.from_numpy(in_va_np).to(self.device)

            X_in_s, mu_in, sd_in, act_in = _standardize_fit(X[in_tr])
            X_va_s = _standardize_apply(X[in_va], mu_in, sd_in, act_in)
            ym_in = y[in_tr].mean()
            y_in_c = y[in_tr] - ym_in
            y_va_c = y[in_va] - ym_in

            k_eff = min(self.k_dim, X_in_s.shape[0] - 1, X_in_s.shape[1])
            V_in = _fit_pca_basis(X_in_s, k_max=k_eff, seed=self.seed)
            Z_in = X_in_s @ V_in
            z_sd_in = Z_in.std(dim=0, keepdim=True).clamp(min=1e-4)
            Z_in = Z_in / z_sd_in
            Z_va = (X_va_s @ V_in) / z_sd_in

            uv_in = uv_tr[in_tr_np] if (self.use_uv and uv_tr is not None) else None
            uv_va = uv_tr[in_va_np] if (self.use_uv and uv_tr is not None) else None
            Z_in, uv_mu_i, uv_sd_i = self._augment_uv(Z_in, uv_in)
            Z_va, _, _ = self._augment_uv(Z_va, uv_va, uv_mu_i, uv_sd_i)

            # Pick best ridge init alpha on inner-val (expanded range to prevent boundary clipping)
            best_a, best_r_mse = 300.0, float("inf")
            for a in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0):
                w = _solve_ridge_torch(Z_in, y_in_c, a)
                mse = float(((Z_va @ w - y_va_c) ** 2).mean().item())
                if mse < best_r_mse:
                    best_r_mse, best_a = mse, a

        # Train residual MLP with inner-val early stopping
        _, best_ep, best_val_mse, va_pred_c = self._train_epochs(
            Z_in, y_in_c, best_a, self.max_epochs, Z_va, y_va_c
        )
        self.val_pred_ = (va_pred_c + float(ym_in.item())) if va_pred_c is not None else None
        self.val_true_ = np.asarray(y_tr, dtype=np.float64)[in_va_np]

        # Refit cleanly on ALL train frames using selected best_ep
        with torch.no_grad():
            Xs, mu, sd_safe, active = _standardize_fit(X)
            ym = y.mean()
            yc = y - ym
            V_full = _fit_pca_basis(Xs, k_max=k_eff, seed=self.seed)
            Z_full = Xs @ V_full
            z_sd_full = Z_full.std(dim=0, keepdim=True).clamp(min=1e-4)
            Z_full = Z_full / z_sd_full
            Z_full, uv_mu, uv_sd = self._augment_uv(Z_full, uv_tr)

        if best_ep > 0:
            mdl_full, _, _, _ = self._train_epochs(Z_full, yc, best_a, best_ep)
        else:
            mdl_full = self._init_model_from_ridge(Z_full, yc, best_a)
            mdl_full.eval()

        self._state = {
            "mu": mu, "sd_safe": sd_safe, "active": active,
            "V": V_full, "z_sd": z_sd_full, "ym": ym,
            "uv_mu": uv_mu, "uv_sd": uv_sd, "model": mdl_full,
        }
        self.info = {
            "k_dim": int(k_eff),
            "ridge_init_alpha": float(best_a),
            "best_epoch": int(best_ep),
            "val_rmse_ridge_init": float(np.sqrt(best_r_mse)),
            "val_rmse": float(np.sqrt(best_val_mse)),
        }
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray, uv_te: Optional[np.ndarray] = None) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        Z = (Xs @ s["V"]) / s["z_sd"]
        Z, _, _ = self._augment_uv(Z, uv_te, s["uv_mu"], s["uv_sd"])
        return (s["model"](Z) + s["ym"]).cpu().numpy()

    def save_checkpoint(self, path: str | Any) -> None:
        s = self._state
        payload = {
            "in_dim": int(s["model"].linear.in_features),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "use_uv": self.use_uv,
            "uv_weight": self.uv_weight,
            "mu": s["mu"].cpu(),
            "sd_safe": s["sd_safe"].cpu(),
            "active": s["active"].cpu(),
            "V": s["V"].cpu(),
            "z_sd": s["z_sd"].cpu(),
            "ym": s["ym"].cpu(),
            "uv_mu": None if s["uv_mu"] is None else s["uv_mu"].cpu(),
            "uv_sd": None if s["uv_sd"] is None else s["uv_sd"].cpu(),
            "model_state": {k: v.cpu() for k, v in s["model"].state_dict().items()},
            "info": self.info,
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str | Any, device: Optional[str | torch.device] = None) -> "PCAMLPDecoder":
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        p = torch.load(path, map_location=dev, weights_only=True)
        obj = cls(
            hidden_dim=int(p["hidden_dim"]),
            dropout=float(p["dropout"]),
            use_uv=bool(p["use_uv"]),
            uv_weight=float(p["uv_weight"]),
            device=dev,
        )
        mdl = _ResidualBottleneckMLP(int(p["in_dim"]), hidden_dim=obj.hidden_dim, dropout=obj.dropout).to(dev)
        mdl.load_state_dict(p["model_state"])
        mdl.eval()
        obj._state = {
            "mu": p["mu"].to(dev), "sd_safe": p["sd_safe"].to(dev), "active": p["active"].to(dev),
            "V": p["V"].to(dev), "z_sd": p["z_sd"].to(dev), "ym": p["ym"].to(dev),
            "uv_mu": None if p["uv_mu"] is None else p["uv_mu"].to(dev),
            "uv_sd": None if p["uv_sd"] is None else p["uv_sd"].to(dev),
            "model": mdl,
        }
        obj.info = dict(p.get("info", {}))
        return obj


class UVAugmentWrapper(BaseDecoder):
    """D3 helper: wraps a non-PCA decoder (e.g. Ridge) by appending scaled spatial UV."""

    def __init__(self, base_decoder: BaseDecoder, uv_scale: float = 1.0, name: Optional[str] = None) -> None:
        super().__init__(device=base_decoder.device)
        self.base = base_decoder
        self.uv_scale = float(uv_scale)
        self.name = name or f"{base_decoder.name}+UV"

    def _concat(self, X: np.ndarray, uv: Optional[np.ndarray]) -> np.ndarray:
        if uv is None:
            return X
        return np.hstack([X.astype(np.float32, copy=False), uv.astype(np.float32, copy=False) * self.uv_scale])

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, tr_frames: np.ndarray, uv_tr: Optional[np.ndarray] = None) -> "UVAugmentWrapper":
        self.base.fit(self._concat(X_tr, uv_tr), y_tr, tr_frames, uv_tr=None)
        self.val_pred_ = self.base.val_pred_
        self.val_true_ = self.base.val_true_
        self.info = dict(self.base.info)
        return self

    def predict(self, X_te: np.ndarray, uv_te: Optional[np.ndarray] = None) -> np.ndarray:
        return self.base.predict(self._concat(X_te, uv_te), uv_te=None)


class ValCalWrapper(BaseDecoder):
    """D4 diagnostic: 1D inner-validation std-matching gain calibration.

    Fits gain ``s = clip(std(y_val) / std(pred_val), 0.85, 1.8)`` strictly on
    inner-val predictions to test the AmpR vs RMSE trade-off without test leakage.
    """

    def __init__(self, base_decoder: BaseDecoder, name: Optional[str] = None) -> None:
        super().__init__(device=base_decoder.device)
        self.base = base_decoder
        self.name = name or f"{base_decoder.name}+ValCal"
        self.gain_: float = 1.0
        self.center_: float = 0.0

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, tr_frames: np.ndarray, uv_tr: Optional[np.ndarray] = None) -> "ValCalWrapper":
        self.base.fit(X_tr, y_tr, tr_frames, uv_tr=uv_tr)
        self.center_ = float(np.mean(y_tr))
        if self.base.val_pred_ is not None and self.base.val_true_ is not None:
            sd_p = float(np.std(self.base.val_pred_))
            sd_y = float(np.std(self.base.val_true_))
            if sd_p > 1e-4:
                self.gain_ = float(np.clip(sd_y / sd_p, 0.85, 1.8))
        self.info = {**self.base.info, "valcal_gain": self.gain_}
        return self

    def predict(self, X_te: np.ndarray, uv_te: Optional[np.ndarray] = None) -> np.ndarray:
        raw = self.base.predict(X_te, uv_te=uv_te)
        return self.center_ + self.gain_ * (raw - self.center_)


def build_decoder_suite(device: Optional[str | torch.device] = None, seed: int = 42) -> list[BaseDecoder]:
    """Return ordered KISS ablation suite D0 -> D4 (fair k_dim=256 for PCA-MLP)."""
    return [
        RidgeDecoder(device=device, name="D0_Ridge"),
        PCARidgeDecoder(k_grid=(64, 128, 256, 512), use_uv=False, device=device, name="D1_PCARidge"),
        PCAMLPDecoder(k_dim=256, hidden_dim=128, dropout=0.25, loss_type="mse", use_uv=False, seed=seed, device=device, name="D2_PCAResMLP_MSE"),
        PCAMLPDecoder(k_dim=256, hidden_dim=128, dropout=0.25, loss_type="huber", use_uv=False, seed=seed, device=device, name="D2b_PCAResMLP_Huber"),
        PCARidgeDecoder(k_grid=(64, 128, 256, 512), use_uv=True, uv_weight=1.0, device=device, name="D3_PCARidge+UV"),
        PCAMLPDecoder(k_dim=256, hidden_dim=128, dropout=0.25, loss_type="mse", use_uv=True, uv_weight=1.0, seed=seed, device=device, name="D3b_PCAResMLP+UV"),
        ValCalWrapper(RidgeDecoder(device=device, name="D0_Ridge"), name="D4_Ridge+ValCal"),
    ]


# ==================== Spatial Anchor Fusion ====================

class GaussianBlendFusion:
    """Baseline spatial fusion: in-hull Gaussian blend(Delaunay, Visual), out-hull pure Visual."""

    def __init__(self, sigma_mm: float = 250.0) -> None:
        self.sigma_mm = float(sigma_mm)

    def fuse_frame(
        self,
        xy_anc: np.ndarray,
        z_anc: np.ndarray,
        xy_qry: np.ndarray,
        z_vis_qry: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (fused_pred, delaunay_nn_fallback, in_hull_mask)."""
        n_q = len(xy_qry)
        in_hull = np.zeros(n_q, dtype=bool)
        pred_del = np.full(n_q, np.nan, dtype=np.float64)
        if not len(xy_anc):
            return np.asarray(z_vis_qry).copy(), pred_del, in_hull
        dist_nn, ii = cKDTree(xy_anc).query(xy_qry, k=1)
        pred_nn = z_anc[ii]
        if len(xy_anc) >= 3:
            try:
                vals = LinearNDInterpolator(xy_anc, z_anc)(xy_qry)
                ok = np.isfinite(vals)
                pred_del[ok] = vals[ok]
                in_hull[ok] = True
            except QhullError:
                pass  # Collinear/coincident points admit nearest-neighbour support only.

        del_fb = np.where(in_hull, pred_del, pred_nn)
        w_anc = np.where(in_hull, np.exp(-((dist_nn / self.sigma_mm) ** 2)), 0.0)
        fused = w_anc * del_fb + (1.0 - w_anc) * z_vis_qry
        return fused, del_fb, in_hull


class ResidualAnchorFusion:
    """Simple-Kriging residual anchor fusion over visual prior field.

    Computes anchor residuals ``r_i = eta_i - eta_vis(x_i)`` and adds a smooth
    Gaussian-kernel GP posterior residual ``k(x)^T (K + noise I)^-1 r`` onto the
    dense visual prediction. Strictly honors anchors up to measurement noise and
    decays smoothly back to the visual prior outside the convex hull without jumps.
    """

    def __init__(self, length_scale_mm: float = 260.0, noise_reg: float = 0.05) -> None:
        self.length_scale_mm = float(length_scale_mm)
        self.noise_reg = float(noise_reg)

    def fuse_frame(
        self,
        xy_anc: np.ndarray,
        z_anc: np.ndarray,
        z_vis_anc: np.ndarray,
        xy_qry: np.ndarray,
        z_vis_qry: np.ndarray,
    ) -> np.ndarray:
        if len(xy_anc) == 0:
            return np.asarray(z_vis_qry, dtype=np.float64).copy()
        res = np.asarray(z_anc, dtype=np.float64) - np.asarray(z_vis_anc, dtype=np.float64)
        inv_2l2 = 0.5 / (self.length_scale_mm ** 2)

        diff_aa = xy_anc[:, None, :] - xy_anc[None, :, :]
        d2_aa = np.sum(diff_aa * diff_aa, axis=-1)
        K = np.exp(-d2_aa * inv_2l2)
        K[np.diag_indices_from(K)] += self.noise_reg
        alpha = np.linalg.solve(K, res)

        # Evaluate query kernel in chunks to stay tiny in memory for dense 20k+ grids
        n_q = len(xy_qry)
        corr = np.empty(n_q, dtype=np.float64)
        chunk = 4096
        for i in range(0, n_q, chunk):
            q = xy_qry[i:i + chunk]
            diff_qa = q[:, None, :] - xy_anc[None, :, :]
            d2_qa = np.sum(diff_qa * diff_qa, axis=-1)
            corr[i:i + chunk] = np.exp(-d2_qa * inv_2l2) @ alpha
        return np.asarray(z_vis_qry, dtype=np.float64) + corr
