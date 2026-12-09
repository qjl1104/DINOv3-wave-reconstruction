"""Low-memory streaming frozen DINOv3 feature extractor and pixel-delta baseline.

Supports two execution modes sharing one frozen ViT forward pass:
  1. Sparse point streaming: runs DINOv3 in mini-batches, immediately bilinearly
     samples ``[center, 3x3_avg_pool]`` at query coordinates on GPU, stores compact
     float16 point arrays, and drops full 4D feature grids to keep peak RAM < 2.5 GB.
  2. Dense full-water-domain inference: runs 1 or 3 frames (t-dt, t, t+dt) and
     samples an entire regular ROI grid in one GPU pass for paper-grade field plots.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DINO_PATH = PROJECT_ROOT / "DINOv3" / "dinov3-base-model"


class StreamingDinoExtractor:
    """Frozen DINOv3-Base feature extractor with standard ImageNet normalization."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_DINO_PATH,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        cfg = json.loads((self.model_path / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean = torch.tensor(cfg["image_mean"], device=self.device, dtype=torch.float32)[None, :, None, None]
        self.std = torch.tensor(cfg["image_std"], device=self.device, dtype=torch.float32)[None, :, None, None]
        self.model = AutoModel.from_pretrained(str(self.model_path), local_files_only=True).to(self.device).eval()
        self.embed_dim = int(getattr(self.model.config, "hidden_size", 768))

    @torch.inference_mode()
    def _forward_batch(
        self, batch_u8: np.ndarray, layers: Sequence[str]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Run one uint8 grayscale batch (B, H, W) and return GPU (grid, grid_avg) per layer."""
        _, H, W = batch_u8.shape
        gh, gw = H // 16, W // 16
        x = torch.from_numpy(batch_u8).to(self.device, dtype=torch.float32) / 255.0
        x = x[:, None, :, :].expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std

        use_amp = self.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = self.model(x, output_hidden_states=True)

        grids: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for lname in layers:
            if lname == "L12":
                hs = out.last_hidden_state
            elif lname.startswith("L"):
                idx = int(lname[1:])
                hs = out.hidden_states[idx]
            else:
                raise ValueError(f"Unsupported layer name: {lname}")
            tok = hs[:, -(gh * gw):, :].float()
            grid = tok.transpose(1, 2).reshape(-1, self.embed_dim, gh, gw)
            grid_avg = F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1)
            grids[lname] = (grid, grid_avg)
        return grids

    @torch.inference_mode()
    def extract_and_sample_streaming(
        self,
        imgs_u8: np.ndarray,
        query_sets: Mapping[str, tuple[np.ndarray, np.ndarray]],
        layers: Sequence[str] = ("L6", "L12"),
        batch_size: int = 16,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Stream through needed frames in GPU mini-batches and sample point features.

        Args:
            imgs_u8: (T, H, W) uint8 image stack (H, W divisible by 16).
            query_sets: ``{split_key: (frame_indices [N], uv_norm [N, 2] in [-1, 1])}``.
            layers: transformer layers to extract, e.g. ``("L6", "L12")``.
            batch_size: frames per GPU forward pass.

        Returns:
            ``{split_key: {layer: (N, 2 * C) float16}}``.
        """
        C = self.embed_dim
        results = {
            k: {lay: np.zeros((len(v[0]), 2 * C), dtype=np.float16) for lay in layers}
            for k, v in query_sets.items()
        }
        per_frame: dict[str, dict[int, tuple[np.ndarray, torch.Tensor]]] = {k: {} for k in query_sets}
        for k, (fidx, uv) in query_sets.items():
            for fr_u in np.unique(fidx):
                rows = np.where(fidx == fr_u)[0]
                per_frame[k][int(fr_u)] = (rows, torch.from_numpy(uv[rows].astype(np.float32)))

        needed = sorted({fr for d in per_frame.values() for fr in d.keys()})
        for i in range(0, len(needed), batch_size):
            f_batch = needed[i:i + batch_size]
            grids = self._forward_batch(imgs_u8[f_batch], layers)
            for lay in layers:
                grid, grid_avg = grids[lay]
                for bi, fr_i in enumerate(f_batch):
                    for k in query_sets:
                        if fr_i in per_frame[k]:
                            rows, pts_cpu = per_frame[k][fr_i]
                            pts = pts_cpu.to(self.device)[None, None]
                            f0 = F.grid_sample(grid[bi:bi + 1], pts, mode="bilinear", align_corners=False)[0, :, 0, :].T
                            f1 = F.grid_sample(grid_avg[bi:bi + 1], pts, mode="bilinear", align_corners=False)[0, :, 0, :].T
                            results[k][lay][rows] = torch.cat([f0, f1], dim=1).to(torch.float16).cpu().numpy()
            del grids
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return results

    @torch.inference_mode()
    def extract_dense_frame_points(
        self,
        side_triplets_u8: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        side_uv_norm: Mapping[str, np.ndarray],
        sides: Sequence[str],
        layers: Sequence[str] = ("L6", "L12"),
        temporal: str = "3f_diff",
    ) -> np.ndarray:
        """Extract dense query-grid features for a single target timestamp.

        Args:
            side_triplets_u8: ``{side: (img_m, img_0, img_p)}``, each ``(H, W) uint8``.
            side_uv_norm: ``{side: (M, 2) float32}`` normalized coordinates in ``[-1, 1]``.
            sides: ordered side names, e.g. ``("L", "R")`` or ``("R",)``.
            layers: e.g. ``("L6",)`` or ``("L6", "L12")``.
            temporal: ``"1f"``, ``"3f_diff"``, or ``"3f_stack"``.

        Returns:
            ``(M, D)`` float32 feature matrix ready for decoder inference.
        """
        per_off = {"m": [], "0": [], "p": []}
        if temporal == "1f":
            offsets = ("0",)
        elif temporal == "2f_causal":
            offsets = ("m", "0")
        else:
            offsets = ("m", "0", "p")

        for side in sides:
            img_m, img_0, img_p = side_triplets_u8[side]
            if temporal == "1f":
                batch = img_0[None, :, :]
            elif temporal == "2f_causal":
                batch = np.stack([img_m, img_0], axis=0)
            else:
                batch = np.stack([img_m, img_0, img_p], axis=0)
            grids = self._forward_batch(batch, layers)
            pts = torch.from_numpy(side_uv_norm[side].astype(np.float32)).to(self.device)[None, None]
            for lay in layers:
                grid, grid_avg = grids[lay]
                for bi, otag in enumerate(offsets):
                    f0 = F.grid_sample(grid[bi:bi + 1], pts, mode="bilinear", align_corners=False)[0, :, 0, :].T
                    f1 = F.grid_sample(grid_avg[bi:bi + 1], pts, mode="bilinear", align_corners=False)[0, :, 0, :].T
                    # Match the point-feature quantization used to fit the decoder.
                    per_off[otag].append(torch.cat([f0, f1], dim=1).to(torch.float16).cpu().numpy())
            del grids

        f_0 = np.hstack(per_off["0"]).astype(np.float32)
        if temporal == "1f":
            return f_0
        f_m = np.hstack(per_off["m"]).astype(np.float32)
        if temporal == "2f_causal":
            return np.hstack([f_0, f_0 - f_m])
        f_p = np.hstack(per_off["p"]).astype(np.float32)
        if temporal == "3f_diff":
            return np.hstack([f_0, f_p - f_m])
        return np.hstack([f_m, f_0, f_p])


def sample_pixel_stats_streaming(
    imgs_u8: np.ndarray,
    query_sets: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ksizes: Sequence[int] = (9, 21, 41),
) -> dict[str, np.ndarray]:
    """Multi-scale hand-crafted pixel delta baseline (mean, std, Sobel gx, gy)."""
    _, H, W = imgs_u8.shape
    dim = 4 * len(ksizes)
    results = {k: np.zeros((len(v[0]), dim), dtype=np.float32) for k, v in query_sets.items()}
    per_frame: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {k: {} for k in query_sets}

    for k, (fidx, uv_px) in query_sets.items():
        ux = np.clip(np.round(uv_px[:, 0]).astype(int), 0, W - 1)
        uy = np.clip(np.round(uv_px[:, 1]).astype(int), 0, H - 1)
        for fr_u in np.unique(fidx):
            rows = np.where(fidx == fr_u)[0]
            per_frame[k][int(fr_u)] = (rows, uy[rows], ux[rows])

    needed = sorted({fr for d in per_frame.values() for fr in d.keys()})
    for fr_i in needed:
        g = imgs_u8[fr_i].astype(np.float32)
        feats = []
        for ksz in ksizes:
            sm = cv2.GaussianBlur(g, (ksz, ksz), 0)
            sq = cv2.GaussianBlur(g * g, (ksz, ksz), 0)
            sd = np.sqrt(np.maximum(sq - sm * sm, 0.0))
            gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
            feats.extend([sm, sd, gx, gy])
        stack = np.stack(feats, axis=0)
        for k in query_sets:
            if fr_i in per_frame[k]:
                rows, uy_m, ux_m = per_frame[k][fr_i]
                results[k][rows] = stack[:, uy_m, ux_m].T
    return results


def assemble_features(
    sampled_dino: Mapping[tuple[str, str], Mapping[str, Mapping[str, np.ndarray]]],
    sampled_pix: Mapping[str, Mapping[str, np.ndarray]],
    sides: Sequence[str],
    kind: str,
    mode: str,
    layers: Sequence[str],
    temporal: str,
    split_name: str,
) -> np.ndarray:
    """Assemble compact cached point features into (N, D) float32 design matrix."""
    def _one_offset(otag: str) -> np.ndarray:
        parts = []
        for side in sides:
            if kind == "pixel":
                parts.append(sampled_pix[side][f"{split_name}_{otag}"].astype(np.float32))
            else:
                for lay in layers:
                    parts.append(sampled_dino[(mode, side)][f"{split_name}_{otag}"][lay].astype(np.float32))
        return np.hstack(parts)

    f0 = _one_offset("0")
    if temporal == "1f":
        return f0
    fm = _one_offset("m")
    if temporal == "2f_causal":
        # Strictly online-causal backward difference [f(t), f(t) - f(t-dt)] (zero future frames)
        return np.hstack([f0, f0 - fm])
    fp = _one_offset("p")
    if temporal == "3f_diff":
        return np.hstack([f0, fp - fm])
    return np.hstack([fm, f0, fp])
