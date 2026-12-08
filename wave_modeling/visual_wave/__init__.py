"""Visual wave-surface reconstruction module built on frozen DINOv3 + dynamic surface shading.

Standalone module under ``wave_modeling/visual_wave/`` that does NOT modify any
canonical stereo-tracking or PINN production pipeline files.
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
