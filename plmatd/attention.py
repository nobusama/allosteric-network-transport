"""Build a residue network W from attention maps.

Attention averaged over layers and heads is the representation used by one-step
scoring methods, and it is included here so that the same transport readouts can
be computed on it. Attention is not symmetric, so it is symmetrised before it is
used as an edge weight, exactly as the other sources are.

In the analyses reported in the paper this row behaves largely as a positional
null: its edges are concentrated at small sequence separations, and the readouts
computed on it track a graph built from sequence separation alone.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .jacobian import _exclusion_mask, add_backbone, apc_correct

__all__ = ["attention_to_W"]


def attention_to_W(attn: np.ndarray, cfg: Config | None = None) -> np.ndarray:
    """Turn a (layers, heads, L, L) attention tensor into W: average over layers
    and heads, then symmetrise."""
    cfg = cfg or Config()
    A = np.asarray(attn, dtype=float)
    while A.ndim > 2:
        A = A.mean(axis=0)
    C = 0.5 * (A + A.T)
    np.fill_diagonal(C, 0.0)
    if cfg.apc:
        C = apc_correct(C, mask=_exclusion_mask(C.shape[0], cfg.backbone_exclude))
    W = np.maximum(C, 0.0) ** cfg.exponent
    return add_backbone(W, cfg.backbone_exclude, cfg.backbone_weight)
