"""Visual wave-surface reconstruction module built on frozen DINOv3 + dynamic surface shading.

Standalone module under ``wave_modeling/visual_wave/`` that does NOT modify any
canonical stereo-tracking or PINN production pipeline files.

Geometric leakage audit (2026-12-09, ``audit_geometric_leak.py``, production and reviewed trajectories):
    In all three datasets (SUSTech, ForLiu, SJTU), ground-truth wave elevation exists only at
    visible floating markers. Querying image features at the marker's mean-plane footprint
    ``proj(xyz_p)`` introduces an **implicit-stereo geometric leak**: the marker/mask hole in the
    image sits at ``proj(xyz)``, displaced from the query point by an offset proportional to ``eta``.
    A zero-appearance ``Offset_oracle`` (using only nearest mask-centroid ``(dx, dy, dist)`` + query UV)
    achieves ``R^2 = 0.879`` on SUSTech (same 14.1–20 s train / 26–36.2 s test as DINO’s ``0.603``),
    ``0.699`` on the 37,460-point SJTU production input and ``0.696`` on the reviewed 37,498 points
    (``wave_modeling/real_run/review_20261209/visual_sjtu/geometric_leak_audit.csv``), and ``0.251``
    on ForLiu, while ``0.00%`` of test points lie ``>= 1`` ViT patch away from a mask.
    Consequently, current benchmark scores CANNOT be claimed in a thesis/paper as "pure dark-water
    appearance regression" without marker-independent ground truth (e.g. wave gauges / laser array).
"""
from .preprocess import (
    MaskConfig,
    SUSTECH_1123_MASK,
    FORLIU_MASK,
    SJTU_RIGHT_MASK,
    CausalBackgroundModel,
    mask_and_downscale,
)
from .features import (
    StreamingDinoExtractor,
    sample_pixel_stats_streaming,
    assemble_features,
)
from .decoders import (
    DecoderResult,
    compute_metrics,
    RidgeDecoder,
    PCARidgeDecoder,
    PCAMLPDecoder,
    ValCalWrapper,
    UVAugmentWrapper,
    GaussianBlendFusion,
    ResidualAnchorFusion,
    build_decoder_suite,
)

__all__ = [
    "MaskConfig",
    "SUSTECH_1123_MASK",
    "FORLIU_MASK",
    "SJTU_RIGHT_MASK",
    "CausalBackgroundModel",
    "mask_and_downscale",
    "StreamingDinoExtractor",
    "sample_pixel_stats_streaming",
    "assemble_features",
    "DecoderResult",
    "compute_metrics",
    "RidgeDecoder",
    "PCARidgeDecoder",
    "PCAMLPDecoder",
    "ValCalWrapper",
    "UVAugmentWrapper",
    "GaussianBlendFusion",
    "ResidualAnchorFusion",
    "build_decoder_suite",
]
