"""Diffusion on a weighted graph, and the quantities read from it.

Everything here needs only `W`. Nothing in this module knows about protein
language models, structures or force fields, so the same readouts are computed
on every network the paper compares.

The identity the stationary readouts rest on: integrating the transient
solution over all time gives the stationary current of a resistor network whose
conductances are the edge weights,

    int_0^inf (exp(-tL) - 11^T/n) dt = L^+
    phi = L^+ b,   F_ij = W_ij (phi_i - phi_j)

and a score that reads a single step is the short-time limit of the same
expression on the same graph,

    [exp(-tL)]_js = t W_js + O(t^2).

See S1 Appendix of the paper for the derivation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

__all__ = [
    "laplacian",
    "pinv_laplacian",
    "n_components",
    "component_labels",
    "potential",
    "edge_currents",
    "node_currents",
    "effective_resistance",
    "heat_kernel",
    "one_hop",
    "decompose_flow",
    "FlowPath",
]


# --------------------------------------------------------------------------
# The Laplacian and its pseudoinverse
# --------------------------------------------------------------------------


def laplacian(W: np.ndarray) -> np.ndarray:
    """L = D - W, for a symmetric non-negative W with a zero diagonal."""
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"W must be square: {W.shape}")
    if not np.allclose(W, W.T, atol=1e-8):
        raise ValueError("W is not symmetric; symmetrise it first")
    if (W < -1e-12).any():
        raise ValueError("W has negative entries; the Laplacian requires W >= 0")
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    return np.diag(W.sum(axis=1)) - W


def pinv_laplacian(L: np.ndarray, tol: float | None = None) -> np.ndarray:
    """The Moore-Penrose pseudoinverse L^+.

    L is symmetric positive semidefinite with L 1 = 0, so it is enough to
    diagonalise it and drop the null space. A disconnected graph shows up as
    more than one zero eigenvalue, which `n_components` reports.
    """
    L = np.asarray(L, dtype=float)
    vals, vecs = np.linalg.eigh(L)
    if tol is None:
        tol = max(L.shape) * np.finfo(float).eps * max(abs(vals).max(), 1.0)
    inv = np.where(vals > tol, 1.0 / np.where(vals > tol, vals, 1.0), 0.0)
    return (vecs * inv) @ vecs.T


def n_components(L: np.ndarray, tol: float = 1e-8) -> int:
    """The number of zero eigenvalues, which is the number of components."""
    vals = np.linalg.eigvalsh(np.asarray(L, dtype=float))
    return int((vals < tol).sum())


def component_labels(M: np.ndarray) -> np.ndarray:
    """Label every node with the index of the component it belongs to.

    Takes either a weight matrix or a Laplacian: only which off-diagonal entries
    are nonzero is used. A node with no edges is its own component, which is
    what excluding sequence neighbours can leave behind.
    """
    M = np.asarray(M, dtype=float)
    adj = np.abs(M) > 0
    np.fill_diagonal(adj, False)
    n = adj.shape[0]
    label = np.full(n, -1, dtype=int)
    current = 0
    for start in range(n):
        if label[start] >= 0:
            continue
        stack = [start]
        label[start] = current
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u])[0]:
                if label[v] < 0:
                    label[v] = current
                    stack.append(v)
        current += 1
    return label


def _unbalanced_components(
    label: np.ndarray, b: np.ndarray, tol: float = 1e-9
) -> list[int]:
    """Components whose share of the injection does not sum to zero.

    Current can only be conserved inside a component, so an injection that does
    not balance within each one has no solution: the current asked for cannot
    flow. The pseudoinverse does not say so. It silently returns the solution of
    the balanced problem obtained by projecting the injection onto its range,
    which is why the check has to be made before the readout is believed.
    """
    return [
        int(c)
        for c in np.unique(label)
        if abs(float(b[label == c].sum())) > tol
    ]


# --------------------------------------------------------------------------
# Source-to-target readouts
# --------------------------------------------------------------------------


def _injection(
    n: int,
    source: int | list[int] | np.ndarray,
    sink: int | list[int] | np.ndarray | None,
    source_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build the injection vector b, which must sum to zero."""
    src = np.atleast_1d(np.asarray(source, dtype=int))
    if len(set(src.tolist())) != len(src):
        # Fancy-index assignment does not accumulate over repeated indices, so a
        # duplicate would silently inject less than one unit of current and b
        # would no longer sum to zero. Refuse it instead.
        raise ValueError("source contains the same node more than once")
    b = np.zeros(n)
    if source_weights is None:
        b[src] += 1.0 / len(src)
    else:
        w = np.asarray(source_weights, dtype=float)
        if w.shape != src.shape:
            raise ValueError("source_weights does not have the same length as source")
        if w.sum() <= 0:
            raise ValueError("source_weights does not sum to a positive number")
        b[src] += w / w.sum()

    if sink is None:
        # Draw the current out uniformly over every node: the uniform reference.
        b -= 1.0 / n
    else:
        snk = np.atleast_1d(np.asarray(sink, dtype=int))
        if len(set(snk.tolist())) != len(snk):
            raise ValueError("sink contains the same node more than once")
        if set(src.tolist()) & set(snk.tolist()):
            raise ValueError("source and sink overlap")
        b[snk] -= 1.0 / len(snk)
    return b


def potential(
    Lpinv: np.ndarray,
    source: int | list[int] | np.ndarray,
    sink: int | list[int] | np.ndarray | None = None,
    source_weights: np.ndarray | None = None,
    W: np.ndarray | None = None,
) -> np.ndarray:
    """phi = L^+ b.

    With `sink=None` the reference is uniform, phi = L^+(e_S/|S| - 1/n); this is
    the injection used for the conduit score and for the comparisons with
    double-mutant cycles. Naming a sink gives the two-terminal injection,
    phi = L^+(e_S/|S| - e_K/|K|), used for the flow decomposition and the
    effective resistance.

    Diffusion is linear, so potentials superpose: phi_S = sum_s w_s phi_s.

    Pass `W`, or the Laplacian, to have the components checked. If the graph is
    not connected, the injection may ask for current the graph cannot carry: a
    source with no edges cannot supply anything, and current cannot cross from
    one component to another. The pseudoinverse does not refuse. It projects the
    injection onto its range and solves the balanced problem that results, which
    on each component amounts to injecting that component's shortfall uniformly
    over its own nodes. The potentials returned are then those of a different
    boundary condition than the one asked for. With `W` given, that case is
    reported as a warning naming the nodes; nodes outside the source's component
    come back as zero either way, and are not comparable with the rest.
    """
    b = _injection(Lpinv.shape[0], source, sink, source_weights)
    if W is not None:
        label = component_labels(W)
        bad = _unbalanced_components(label, b)
        if bad:
            nodes = [int(i) for i in np.nonzero(np.isin(label, bad) & (b != 0))[0]]
            warnings.warn(
                "the injection does not balance within every component of the "
                f"graph, at nodes {nodes}; the potentials returned solve a "
                "projected problem and not the one requested",
                RuntimeWarning,
                stacklevel=2,
            )
    return Lpinv @ b


def edge_currents(W: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """F_ij = W_ij (phi_i - phi_j), Ohm's law. Returns an antisymmetric matrix."""
    W = np.asarray(W, dtype=float)
    phi = np.asarray(phi, dtype=float)
    F = W * (phi[:, None] - phi[None, :])
    np.fill_diagonal(F, 0.0)
    return F


def node_currents(
    F: np.ndarray,
    source: int | list[int] | np.ndarray | None = None,
    sink: int | list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """I_m = (1/2) sum_j |F_mj|, the current through residue m.

    Defined on every node, but at a source or a sink the injected or extracted
    unit crosses no edge, so the sum runs over one side only and the factor of
    one half no longer returns a throughput: a unit injected at a single source
    gives I_s = 1/2 rather than 1. Terminals are therefore left out of the
    residue sets that are compared or correlated.
    """
    I = 0.5 * np.abs(np.asarray(F, dtype=float)).sum(axis=1)
    return I


def effective_resistance(
    Lpinv: np.ndarray,
    source: int | list[int] | np.ndarray,
    sink: int | list[int] | np.ndarray,
    source_weights: np.ndarray | None = None,
    W: np.ndarray | None = None,
) -> float:
    """R = b^T L^+ b. The smaller it is, the more transmission there is.

    Unlike a shortest path it counts every parallel route. On a Gaussian
    network model it is proportional to the mean square fluctuation of the
    distance between the two sites.

    Pass `W`, or the Laplacian, to have the components checked. Without a path
    between the two sites the resistance is infinite and the transmission is
    zero, but `b^T L^+ b` alone returns a finite number instead: the
    pseudoinverse drops the part of the injection it cannot satisfy and answers
    a different, balanced problem. With `W` given, `inf` is returned in that
    case; without it, the caller is responsible for knowing that a path exists.
    """
    b = _injection(Lpinv.shape[0], source, sink, source_weights)
    if W is not None:
        label = component_labels(W)
        if _unbalanced_components(label, b):
            return float("inf")
    return float(b @ Lpinv @ b)


# --------------------------------------------------------------------------
# Time evolution, which is what the arrival order is read from
# --------------------------------------------------------------------------


@dataclass
class HeatKernel:
    """Caches the eigendecomposition of L so exp(-tL) is cheap at any t."""

    vals: np.ndarray
    vecs: np.ndarray

    @classmethod
    def from_laplacian(cls, L: np.ndarray) -> "HeatKernel":
        vals, vecs = np.linalg.eigh(np.asarray(L, dtype=float))
        return cls(vals=vals, vecs=vecs)

    @property
    def lambda2(self) -> float:
        """The smallest non-zero eigenvalue, used to form dimensionless time."""
        positive = self.vals[self.vals > 1e-10]
        return float(positive.min()) if positive.size else float("nan")

    def evolve(self, t: float, T0: np.ndarray) -> np.ndarray:
        """T(t) = exp(-tL) T(0)."""
        c = self.vecs.T @ np.asarray(T0, dtype=float)
        return self.vecs @ (np.exp(-t * self.vals) * c)


def heat_kernel(
    W: np.ndarray, t: float, source: int | list[int] | np.ndarray
) -> np.ndarray:
    """T(t) = exp(-tL) e_S, for a single evaluation."""
    L = laplacian(W)
    n = L.shape[0]
    src = np.atleast_1d(np.asarray(source, dtype=int))
    T0 = np.zeros(n)
    T0[src] = 1.0 / len(src)
    return HeatKernel.from_laplacian(L).evolve(t, T0)


def one_hop(W: np.ndarray, source: int | list[int] | np.ndarray) -> np.ndarray:
    """The single-step score, which is the leading term as t -> 0:

        [exp(-tL)]_js = t W_js + O(t^2)

    Summing a model's scores over a set of sites, as published single-hop
    methods do, is this term. The factor t is an overall scale and does not
    change the ranking, so the weights themselves are returned.
    """
    W = np.asarray(W, dtype=float)
    src = np.atleast_1d(np.asarray(source, dtype=int))
    return W[:, src].mean(axis=1)


# --------------------------------------------------------------------------
# Decomposition of the flow into routes
# --------------------------------------------------------------------------


@dataclass
class FlowPath:
    """One source-to-sink route and the current it carries."""

    nodes: list[int]
    flow: float

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"FlowPath({'→'.join(map(str, self.nodes))}, flow={self.flow:.4g})"


def decompose_flow(
    F: np.ndarray,
    phi: np.ndarray,
    source: int | list[int] | np.ndarray,
    sink: int | list[int] | np.ndarray,
    min_fraction: float = 1e-4,
    max_paths: int = 1000,
    source_weights: np.ndarray | None = None,
) -> list[FlowPath]:
    """Write the current as a sum of source-to-sink routes, each with a flow.

    The potential falls monotonically from source to sink, so the current does
    not circulate and the oriented edges form a directed acyclic graph, which is
    what makes a decomposition into routes possible. The decomposition is not
    unique, and it is truncated at `min_fraction`, so the routes are an
    extraction procedure and not a set of uniquely determined pathways; the
    share each one carries is reported together with that procedure.

    Each sink absorbs only the current the boundary condition extracts there,
    one unit divided by the number of sinks, but when the sink set contains
    interior residues the field sends more current into them than that: it
    arrives and carries on downstream. A route may therefore pass through a
    sink and end at another one, and it has to be allowed to, or that onward
    current belongs to no route and the shares fall short of the injected
    current for a reason that is an artefact of the extraction and not a
    property of the flow. Because the oriented flow is acyclic, a residual
    flow with current still to leave a source necessarily contains a route to
    a sink that can still absorb it, so the shares sum to the injected current
    provided each component balances, up to numerical precision and
    truncation by `min_fraction` or `max_paths`.

    Returned in decreasing order of flow.
    """
    F = np.asarray(F, dtype=float)
    phi = np.asarray(phi, dtype=float)
    n = F.shape[0]
    src = set(np.atleast_1d(np.asarray(source, dtype=int)).tolist())
    snk = set(np.atleast_1d(np.asarray(sink, dtype=int)).tolist())

    # Residual capacity: keep only the direction in which the potential falls.
    cap = np.where((F > 0) & (phi[:, None] > phi[None, :]), F, 0.0)

    # Each terminal carries its own share of the injection and no more. This
    # matters once there is more than one source: a source need not hold the
    # highest potential, so current can enter it from outside and leave again,
    # and a route allowed to start there with unlimited capacity would count
    # that passing current as though the source had supplied it. The shares
    # then sum to more than the current injected. Capping each source at what
    # it injects, and each sink at what it extracts, removes both errors, and
    # makes the injected current the denominator the shares are taken against.
    inj = _injection(n, source, sink, source_weights)
    remaining_src = {s: float(inj[s]) for s in src}
    remaining_snk = {k: float(-inj[k]) for k in snk}
    total = float(sum(remaining_src.values()))
    if total <= 0:
        return []
    threshold = total * min_fraction

    # Sorting by decreasing potential is a topological order of the DAG.
    order = np.argsort(-phi)
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)

    paths: list[FlowPath] = []
    for _ in range(max_paths):
        # Widest-bottleneck route, by dynamic programming over the DAG.
        best = np.zeros(n)
        prev = np.full(n, -1, dtype=int)
        for s in src:
            best[s] = remaining_src[s]
        for node in order:
            if best[node] <= 0:
                continue
            nxt = np.nonzero(cap[node] > 0)[0]
            for j in nxt:
                val = min(best[node], cap[node, j])
                if val > best[j]:
                    best[j] = val
                    prev[j] = node

        # A route can carry no more than the sink at its end can still absorb.
        # Sinks with nothing left to absorb score zero here and so are passed
        # through rather than ended at.
        end = max(snk, key=lambda k: min(best[k], remaining_snk[k]))
        bottleneck = min(best[end], remaining_snk[end])
        if not np.isfinite(bottleneck) or bottleneck <= threshold:
            break

        # Recover the route and subtract its capacity.
        path = [end]
        while prev[path[-1]] != -1:
            path.append(prev[path[-1]])
        path.reverse()
        for a, c in zip(path[:-1], path[1:]):
            cap[a, c] -= bottleneck
        remaining_src[path[0]] -= bottleneck
        remaining_snk[end] -= bottleneck
        paths.append(FlowPath(nodes=path, flow=float(bottleneck)))

    paths.sort(key=lambda p: -p.flow)
    return paths
