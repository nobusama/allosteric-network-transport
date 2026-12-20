"""The null models and the controls, and what each of them denies.

Two kinds live here. The covariates are per-residue quantities that go into the
regression: distance to the site, conservation, folding stability. The graph
nulls are whole networks, built by breaking one property of the real one and
leaving the rest alone, and the readout is recomputed on each.

| control | what it is | the explanation it rules out |
|---|---|---|
| distance | shortest distance to the site | "the residue is simply close to it" |
| conservation | model entropy, alignment entropy, or a motif label | "conserved residues are being named" |
| folding | the change in folding free energy | "the protein came apart and there is less of it" |

| graph null | what is broken | the explanation it rules out |
|---|---|---|
| shuffled weights | the weights move between existing edges | "the weights on the edges decide the order" |
| rewiring | which residues are connected, at fixed degree | "the degree of each residue decides it" |
| edge count only | the topology, keeping the number of edges | reported for completeness, not as a test |
| sequence separation | everything except position along the chain | "position along the sequence is enough" |

The nulls that break a single property are the ones a conclusion can rest on: if
a null fixes only the number of edges, then degree, connectivity and the
diffusion all move at once and nothing can be attributed.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "distance_to_site",
    "entropy_from_logits",
    "entropy_from_msa",
    "motif_label",
    "shuffle_edge_weights",
    "strength_preserving_null",
    "degree_preserving_rewire",
    "strength_preserving_rewire",
    "restore_strength",
]


# --------------------------------------------------------------------------
# Distance
# --------------------------------------------------------------------------


def distance_to_site(
    coords: np.ndarray, site: list[int] | np.ndarray
) -> np.ndarray:
    """Shortest distance from each residue to the site.

    `coords` is one representative point per residue, (n, 3). To match the
    definition the binding interface uses, pass side-chain heavy atoms, CA for
    glycine.
    """
    coords = np.asarray(coords, dtype=float)
    site = np.atleast_1d(np.asarray(site, dtype=int))
    d = np.linalg.norm(coords[:, None, :] - coords[None, site, :], axis=-1)
    return d.min(axis=1)


# --------------------------------------------------------------------------
# Conservation, three ways
# --------------------------------------------------------------------------


def entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    """Per-position entropy of the model's own distribution; logits are (n, 20).

    The smaller it is, the more conserved the position.
    """
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def entropy_from_msa(msa: list[str], pseudocount: float = 0.1) -> np.ndarray:
    """Per-position entropy of an alignment column."""
    if not msa:
        raise ValueError("msa is empty")
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    idx = {a: i for i, a in enumerate(alphabet)}
    L = len(msa[0])
    counts = np.full((L, 20), pseudocount)
    for seq in msa:
        if len(seq) != L:
            raise ValueError("the sequences in the MSA are not the same length")
        for j, ch in enumerate(seq):
            if (i := idx.get(ch.upper())) is not None:
                counts[j, i] += 1.0
    p = counts / counts.sum(axis=1, keepdims=True)
    return -(p * np.log(p)).sum(axis=1)


def motif_label(n: int, motif_positions: dict[str, list[int]]) -> np.ndarray:
    """A binary label for membership of a motif conserved across the family.

    The microswitches of a class A GPCR, for instance. This is the sharpest form
    of the conservation control: when a method names residues that are mostly
    motif members, the label asks directly whether conservation alone accounts
    for that.
    """
    y = np.zeros(n, dtype=bool)
    for positions in motif_positions.values():
        y[np.asarray(positions, dtype=int)] = True
    return y


# --------------------------------------------------------------------------
# Shuffled weights, and configuration models
# --------------------------------------------------------------------------


def shuffle_edge_weights(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute the weights among the edges that exist.

    Which pairs are connected is kept; only where each weight sits is broken.
    Note that a binary network is unchanged by this, so for one of those the
    rewiring null is the only test available.
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    w = W[iu].copy()
    nz = np.nonzero(w > 0)[0]
    w[nz] = rng.permutation(w[nz])
    out = np.zeros_like(W)
    out[iu] = w
    return out + out.T


def strength_preserving_null(W: np.ndarray) -> np.ndarray:
    """A configuration model that preserves each node's strength s_i = sum_j W_ij:

        W_null[i,j] = s_i s_j / sum s

    Read with care. The strengths are preserved in this dense matrix only. Once
    the edge count is matched to the real network for comparison, they are not:
    in practice 17% of the total strength survives, about 70 residues end with a
    strength of zero, and the rank correlation with the original strengths falls
    from 0.999 to 0.88. It is therefore a density-matched product-of-strengths
    null and not a degree-preserving control, which is also why the source can
    end up isolated and the readout undefined. For a degree-preserving control
    use `degree_preserving_rewire`.
    """
    W = np.asarray(W, dtype=float)
    s = W.sum(axis=1)
    total = s.sum()
    if total <= 0:
        return np.zeros_like(W)
    out = np.outer(s, s) / total
    np.fill_diagonal(out, 0.0)
    return out


# --------------------------------------------------------------------------
# Rewiring at fixed degree or fixed strength
# --------------------------------------------------------------------------
#
# Why these exist. The product-of-strengths null above was meant to ask whether
# degree alone accounts for a result, but matching its density keeps only the
# largest products, which breaks the graph apart and can leave the source
# isolated. A result from it cannot distinguish "the topology was lost" from
# "the graph was disconnected and nothing could be measured". A null that keeps
# only the number of edges does not preserve the degrees either.
#
# The two below keep the degrees, or the strengths, and change nothing but which
# residues are connected to which. The caller counts the components, so a
# conditional distribution over draws with the same number of components as the
# real graph can be formed as well.


def degree_preserving_rewire(
    W: np.ndarray,
    rng: np.random.Generator,
    *,
    allowed: np.ndarray | None = None,
    swaps_per_edge: int = 20,
    attempt_factor: int = 40,
) -> tuple[np.ndarray, float]:
    """Rewire at fixed degree, by double-edge swaps.

    Edges (i,j) and (k,l) become (i,l) and (k,j). Each residue's degree, the
    number of edges and the multiset of weights are preserved exactly; what
    changes is which pairs are connected. The weights travel with the edge
    slots, so the strengths are not preserved - for that see
    `strength_preserving_rewire`.

    `allowed` is a boolean matrix of admissible pairs, and it matters: pass the
    same sequence-separation exclusion the real graph was built with. Without
    it, only the null can place edges at |i - j| <= 2, which confounds the test
    with position along the chain.

    Returns the rewired network and the fraction of the intended swaps that
    actually succeeded.
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = W[iu]
    nz = vals > 0
    edges = [[int(a), int(b)] for a, b in zip(iu[0][nz], iu[1][nz])]
    weights = [float(v) for v in vals[nz]]
    m = len(edges)
    if m < 2:
        return W.copy(), 0.0
    present = {(min(a, b), max(a, b)) for a, b in edges}
    target = swaps_per_edge * m
    done = 0
    for _ in range(attempt_factor * target):
        if done >= target:
            break
        e1, e2 = (int(x) for x in rng.integers(m, size=2))
        if e1 == e2:
            continue
        a, b = edges[e1]
        c, d = edges[e2]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        p1 = (min(a, d), max(a, d))
        p2 = (min(c, b), max(c, b))
        if p1 == p2 or p1 in present or p2 in present:
            continue
        if allowed is not None and not (allowed[p1] and allowed[p2]):
            continue
        present.discard((min(a, b), max(a, b)))
        present.discard((min(c, d), max(c, d)))
        present.add(p1)
        present.add(p2)
        edges[e1] = [a, d]
        edges[e2] = [c, b]
        done += 1
    out = np.zeros_like(W)
    for (a, b), w in zip(edges, weights):
        out[a, b] = out[b, a] = w
    return out, done / target


def restore_strength(
    W: np.ndarray, s_target: np.ndarray, iters: int = 400
) -> np.ndarray:
    """Redistribute the weights over the existing edges towards strengths s_target.

    Iterated symmetric scaling, w_ij <- w_ij sqrt((s_i^t/s_i)(s_j^t/s_j)). An
    arbitrary topology need not admit an exact solution, so how closely the
    target was met is for the caller to report.
    """
    out = np.asarray(W, dtype=float).copy()
    mask = out > 0
    s_target = np.asarray(s_target, dtype=float)
    for _ in range(iters):
        s = out.sum(axis=1)
        f = np.where(s > 0, s_target / np.where(s > 0, s, 1.0), 1.0)
        out = np.where(mask, out * np.sqrt(np.outer(f, f)), 0.0)
    return out


def strength_preserving_rewire(
    W: np.ndarray,
    rng: np.random.Generator,
    *,
    allowed: np.ndarray | None = None,
    swaps_per_edge: int = 20,
) -> tuple[np.ndarray, float]:
    """Rewire at fixed degree, then restore the strengths.

    The question it asks: does which residues are connected carry anything
    beyond each residue's total coupling strength?
    """
    out, frac = degree_preserving_rewire(
        W, rng, allowed=allowed, swaps_per_edge=swaps_per_edge
    )
    s = np.asarray(W, dtype=float).sum(axis=1)
    return restore_strength(out, s), frac
