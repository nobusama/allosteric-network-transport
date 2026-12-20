"""From the categorical Jacobian to a weighted network.

    J[i,a,j,b] = l_jb(x_{i->a}) - l_jb(x)

is the change in the model's prediction at position j for amino acid b when
position i is substituted by a. Read as a Potts model, and up to the gauge
freedom, each 20x20 block of J is a coupling block; the assumption that makes
that reading possible is that the model's output is well approximated by
pairwise conditional distributions.

The scores are substitution responses. They are not interaction energies, and
the quantities computed from them are properties of the resulting graph.

Nothing in this module depends on which model produced J; building J is in
`esmc.py`.
"""

from __future__ import annotations

import numpy as np

from .config import Config

__all__ = ["gauge_fix", "contract", "apc_correct", "add_backbone", "jacobian_to_W"]


def gauge_fix(J: np.ndarray) -> np.ndarray:
    """The zero-sum gauge, by double centring:

        Jt[i,a,j,b] = J - <J>_a - <J>_b + <J>_ab

    This removes the part that shifts the distribution at j uniformly, whatever
    amino acid i was changed to - a field term - and keeps only the part that
    depends on the pair of amino acids.
    """
    J = np.asarray(J, dtype=float)
    if J.ndim != 4:
        raise ValueError(f"J must have shape (n, 20, n, 20): {J.shape}")
    ma = J.mean(axis=1, keepdims=True)
    mb = J.mean(axis=3, keepdims=True)
    mab = J.mean(axis=(1, 3), keepdims=True)
    return J - ma - mb + mab


def contract(J: np.ndarray) -> np.ndarray:
    """Contract each 20x20 block to one number and symmetrise:

        C_ij = (1/2) ( ||Jt[i,:,j,:]||_F + ||Jt[j,:,i,:]||_F )

    A norm is used because the Laplacian requires W >= 0, which means the signs
    are discarded. The asymmetry that is averaged away is the part where the
    model departs from a Potts approximation; diffusion on a directed graph is
    left as an extension.
    """
    J = np.asarray(J, dtype=float)
    F = np.sqrt((J**2).sum(axis=(1, 3)))  # (n, n)
    C = 0.5 * (F + F.T)
    np.fill_diagonal(C, 0.0)
    return C


def apc_correct(C: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """The average product correction:

        C'_ij = C_ij - C_i. C_.j / C_..

    This removes a rank-1 background, the effect by which a well conserved
    position appears strongly coupled to everything. A conserved core could
    itself sit in that background, which is why the setting is exposed rather
    than hard-wired.

    Elements where `mask` is True are left out of the background estimate.
    Including edges that are discarded later, such as the ones near the chain,
    lets their large values push down the corrected value of every long-range
    edge, far enough that a real coupling can go negative and be zeroed.
    """
    C = np.asarray(C, dtype=float)
    if mask is None:
        row = C.mean(axis=1)
        col = C.mean(axis=0)
        total = C.mean()
    else:
        keep = ~np.asarray(mask, dtype=bool)
        cnt_r = keep.sum(axis=1)
        cnt_c = keep.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            row = np.where(cnt_r > 0, (C * keep).sum(axis=1) / np.maximum(cnt_r, 1), 0.0)
            col = np.where(cnt_c > 0, (C * keep).sum(axis=0) / np.maximum(cnt_c, 1), 0.0)
        total = (C * keep).sum() / max(keep.sum(), 1)
    if total == 0:
        return C.copy()
    out = C - np.outer(row, col) / total
    np.fill_diagonal(out, 0.0)
    return out


def add_backbone(
    W: np.ndarray, exclude: int = 2, weight: float = 0.0
) -> np.ndarray:
    """Handle the edges near the chain.

    Pairs with |i - j| <= exclude are dropped, and a constant `weight` may be
    placed on the sequence neighbours instead, which also guarantees that the
    graph is connected. See `_exclusion_mask` for why the comparison is `<=`.
    """
    W = np.asarray(W, dtype=float).copy()
    n = W.shape[0]
    if exclude > 0:
        i, j = np.indices((n, n))
        W[np.abs(i - j) <= exclude] = 0.0
    if weight > 0:
        idx = np.arange(n - 1)
        W[idx, idx + 1] = np.maximum(W[idx, idx + 1], weight)
        W[idx + 1, idx] = np.maximum(W[idx + 1, idx], weight)
    np.fill_diagonal(W, 0.0)
    return W


def _exclusion_mask(n: int, exclude: int) -> np.ndarray | None:
    """The band |i - j| <= exclude: the edges that are discarded.

    The comparison was once `<`, which with `backbone_exclude = 2` dropped only
    the immediate neighbours and left pairs at separation 2 in place, while the
    exclusion applied to the structural and force-field networks was `|i - j| <=
    k`. Of the 267 edges in the density-matched Jacobian, 74 (28%) sat at
    separation 2, where the structural network can have none by construction, so
    the comparison that was meant to be matched was not. The frozen value (2) is
    unchanged; only the comparison was corrected.
    """
    if exclude <= 0:
        return None
    i, j = np.indices((n, n))
    return np.abs(i - j) <= exclude


def jacobian_to_W(J: np.ndarray, cfg: Config | None = None) -> np.ndarray:
    """The whole pipeline: double centring, contraction, APC with the chain band
    held out of the background, the exponent, the chain term, and W.

    The order matters. The edges that are excluded are kept out of the APC
    background; correcting first and excluding afterwards let the large values
    of discarded edges act on the corrected values of the ones that remain.
    """
    cfg = cfg or Config()
    C = contract(gauge_fix(J))
    if cfg.apc:
        C = apc_correct(C, mask=_exclusion_mask(C.shape[0], cfg.backbone_exclude))
    W = np.maximum(C, 0.0) ** cfg.exponent
    return add_backbone(W, cfg.backbone_exclude, cfg.backbone_weight)
