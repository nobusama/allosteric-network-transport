"""Scores, and the regression every claim in the paper is made through.

What has to be shown is not that a transport readout correlates with an
experimental measurement. Raw correlations here are large and are accounted for
by things that are not transport: how far a residue is from the source, how
conserved it is, how tightly it is packed, how buried it is, and what a mutation
does to folding. The claim takes the form of a nested comparison in which those
covariates are held fixed and the score is asked to add something detectable on
top of them.

The readouts are also kept apart. The potential measures proximity to the
source; the current measures lying on the way through. Only by scoring them
separately can one say which of the two a result is about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "auroc",
    "auprc",
    "spearman",
    "topk_enrichment",
    "partial_spearman",
    "ControlledResult",
    "controlled_regression",
    "stratified_compare",
]


def _finite(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    arrs = [np.asarray(a, dtype=float) for a in arrays]
    mask = np.ones(arrs[0].shape[0], dtype=bool)
    for a in arrs:
        mask &= np.isfinite(a) if a.ndim == 1 else np.isfinite(a).all(axis=1)
    return tuple(a[mask] for a in arrs)


# --------------------------------------------------------------------------
# Basic scores
# --------------------------------------------------------------------------


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    s, y = _finite(np.asarray(scores), np.asarray(labels, dtype=float))
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Always reported next to AUROC, because the labels are imbalanced."""
    from sklearn.metrics import average_precision_score

    s, y = _finite(np.asarray(scores), np.asarray(labels, dtype=float))
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def spearman(scores: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    s, v = _finite(np.asarray(scores), np.asarray(values))
    r = stats.spearmanr(s, v)
    return float(r.statistic), float(r.pvalue)


def topk_enrichment(
    scores: np.ndarray, labels: np.ndarray, k: int = 10
) -> dict[str, float]:
    """Enrichment among the top k residues, by a hypergeometric test."""
    s, y = _finite(np.asarray(scores), np.asarray(labels, dtype=float))
    n, K = len(s), int(y.sum())
    k = min(k, n)
    hits = int(y[np.argsort(-s)[:k]].sum())
    p = float(stats.hypergeom.sf(hits - 1, n, K, k)) if K else float("nan")
    expected = k * K / n if n else float("nan")
    return {
        "hits": float(hits),
        "expected": float(expected),
        "fold": float(hits / expected) if expected else float("nan"),
        "p": p,
    }


# --------------------------------------------------------------------------
# The regression with covariates held fixed
# --------------------------------------------------------------------------


def partial_spearman(
    x: np.ndarray, y: np.ndarray, controls: np.ndarray
) -> tuple[float, float]:
    """Rank correlation between x and y once the controls are removed.

    Each variable is converted to ranks, regressed on the controls, and the
    residuals are correlated.
    """
    x, y, C = _finite(np.asarray(x), np.asarray(y), np.atleast_2d(np.asarray(controls)).T
                      if np.asarray(controls).ndim == 1 else np.asarray(controls))
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    RC = np.column_stack([stats.rankdata(C[:, j]) for j in range(C.shape[1])])
    D = np.column_stack([np.ones(len(rx)), RC])
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    r = stats.spearmanr(ex, ey)
    return float(r.statistic), float(r.pvalue)


@dataclass
class ControlledResult:
    """How much the score adds to a model that already has the controls."""

    r2_controls: float
    r2_full: float
    delta_r2: float
    f_stat: float
    p_value: float
    coef: float
    n: int

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"ControlledResult(ΔR²={self.delta_r2:.4f}, p={self.p_value:.3g}, "
            f"coef={self.coef:+.3g}, n={self.n})"
        )


def controlled_regression(
    score: np.ndarray, target: np.ndarray, controls: dict[str, np.ndarray]
) -> ControlledResult:
    """The nested comparison:

        target ~ controls            (the model without the score)
        target ~ controls + score    (with it)

    The form a claim takes is this call with every covariate in `controls` at
    once - distance, conservation, folding stability, packing and burial - and
    not one at a time.
    """
    names = list(controls)
    cols = [np.asarray(controls[k], dtype=float) for k in names]
    arrs = _finite(np.asarray(score), np.asarray(target), *cols)
    s, t, ctrl = arrs[0], arrs[1], np.column_stack(arrs[2:]) if len(arrs) > 2 else None

    # Regress on ranks, so a monotone but non-linear relation still counts.
    s = stats.rankdata(s)
    t = stats.rankdata(t)
    if ctrl is not None:
        ctrl = np.column_stack([stats.rankdata(ctrl[:, j]) for j in range(ctrl.shape[1])])

    n = len(t)
    X0 = np.ones((n, 1)) if ctrl is None else np.column_stack([np.ones(n), ctrl])
    X1 = np.column_stack([X0, s])

    def _fit(X):
        beta, *_ = np.linalg.lstsq(X, t, rcond=None)
        resid = t - X @ beta
        ss_res = float(resid @ resid)
        ss_tot = float(((t - t.mean()) ** 2).sum())
        return beta, ss_res, 1.0 - ss_res / ss_tot if ss_tot else float("nan")

    _, rss0, r2_0 = _fit(X0)
    beta1, rss1, r2_1 = _fit(X1)

    df = n - X1.shape[1]
    f = ((rss0 - rss1) / 1) / (rss1 / df) if df > 0 and rss1 > 0 else float("nan")
    p = float(stats.f.sf(f, 1, df)) if np.isfinite(f) else float("nan")

    return ControlledResult(
        r2_controls=r2_0,
        r2_full=r2_1,
        delta_r2=r2_1 - r2_0,
        f_stat=float(f),
        p_value=p,
        coef=float(beta1[-1]),
        n=n,
    )


def stratified_compare(
    scores: dict[str, np.ndarray],
    labels: np.ndarray,
    distance: np.ndarray,
    bins: tuple[float, ...] = (0, 8, 12, np.inf),
) -> dict:
    """Compare methods in bins of distance.

    Many residues that measure as allosteric sit close to the binding site,
    where a single step already reaches them. Pooling every residue dilutes the
    difference, so whatever diffusion adds should appear in the far bins.
    """
    d = np.asarray(distance, dtype=float)
    out: dict[str, dict] = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d < hi)
        key = f"{lo:g}-{hi:g}A"
        out[key] = {"n": int(m.sum()), "n_pos": int(np.asarray(labels)[m].sum())}
        for name, s in scores.items():
            out[key][name] = {
                "auroc": auroc(np.asarray(s)[m], np.asarray(labels)[m]),
                "auprc": auprc(np.asarray(s)[m], np.asarray(labels)[m]),
            }
    return out
