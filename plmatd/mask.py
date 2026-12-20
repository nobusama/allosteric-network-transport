"""A network from masking one position at a time: W^mask.

    C^mask_{i->j} = d( h_j(x), h_j(x_{i-><mask>}) )
    W^mask_ij = (1/2) ( C^mask_{i->j} + C^mask_{j->i} )

This is a secondary construction. It asks whether what the Jacobian network does
comes from its correspondence with a Potts model, or simply from reading the
model by perturbing it: masking a position is a perturbation too, but what it
reads are hidden states, which correspond to no coupling and for which gauge
fixing has no meaning. Two settings appear that the Jacobian does not have, the
layer and the distance. It costs L forward passes, a twentieth of the Jacobian.

Only the final layer is available: the forward pass of `esm` 3.5.0 does not
return hidden states for intermediate layers, so `Config.mask_layer` accepts
nothing but -1.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import Config
from .jacobian import _exclusion_mask, add_backbone, apc_correct

__all__ = ["mask_coupling", "mask_to_W"]


def _distance(h0: np.ndarray, h1: np.ndarray, metric: str) -> np.ndarray:
    """Per-position distance. `h0` and `h1` are (L, d); the result is (L,)."""
    if metric == "cosine":
        num = (h0 * h1).sum(axis=-1)
        den = np.linalg.norm(h0, axis=-1) * np.linalg.norm(h1, axis=-1)
        if not np.all(den > 0):
            raise ValueError(
                "a hidden state has zero norm; refusing to report that as a distance of 0"
            )
        # Clip to [-1, 1]. For nearly identical vectors, rounding can put the
        # cosine above 1 and make the distance negative; a few tiny negative
        # values spread over many positions skew the row means, and with them
        # the APC background.
        cos = np.clip(num / den, -1.0, 1.0)
        return 1.0 - cos
    if metric == "l2":
        return np.linalg.norm(h0 - h1, axis=-1)
    raise ValueError(f"unknown metric: {metric!r} (cosine or l2)")


def mask_coupling(
    backend,
    sequence: str,
    metric: str = "cosine",
    layer: int = -1,
    batch_size: int = 16,
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    """The asymmetric C^mask: `C[i, j]` is how much j moves when i is masked.

    Returned before symmetrisation, so the asymmetry itself can be looked at, as
    with the Jacobian.
    """
    if layer != -1:
        raise NotImplementedError(
            "intermediate layers are unavailable: the forward pass of esm 3.5.0 does "
            "not return hidden_states"
        )
    h_base = backend.hidden(sequence, layer=layer)  # (L, d)
    H = backend.hidden_masked(
        sequence, batch_size=batch_size, progress=progress
    )  # (L, L, d)
    n = len(sequence)
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        C[i, :] = _distance(h_base, H[i], metric)
    # The masked position moves most, trivially, so drop the diagonal.
    np.fill_diagonal(C, 0.0)
    return C


def mask_to_W(
    backend,
    sequence: str,
    cfg: Config | None = None,
    batch_size: int = 16,
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    """The whole pipeline: mask, symmetrise, APC, exponent, chain term, W.

    The post-processing is the same as in `jacobian_to_W`, which is what makes
    the networks comparable.
    """
    cfg = cfg or Config()
    C = mask_coupling(
        backend,
        sequence,
        metric=cfg.mask_metric,
        layer=cfg.mask_layer,
        batch_size=batch_size,
        progress=progress,
    )
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)
    if cfg.apc:
        C = apc_correct(C, mask=_exclusion_mask(C.shape[0], cfg.backbone_exclude))
    W = np.maximum(C, 0.0) ** cfg.exponent
    return add_backbone(W, cfg.backbone_exclude, cfg.backbone_weight)
