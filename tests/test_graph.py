"""Tests for graph.py.

No model is needed to run these. Each one checks the implementation against a
small system whose answer is known in closed form.
"""

import numpy as np
import pytest

from plmatd import graph as g


def path_graph(n: int, w: float = 1.0) -> np.ndarray:
    """A path graph, whose effective resistance is a sum of series resistances."""
    W = np.zeros((n, n))
    idx = np.arange(n - 1)
    W[idx, idx + 1] = w
    W[idx + 1, idx] = w
    return W


# --------------------------------------------------------------------------
# Basic properties of the Laplacian
# --------------------------------------------------------------------------


def test_laplacian_rows_sum_to_zero():
    L = g.laplacian(path_graph(5))
    assert np.allclose(L.sum(axis=1), 0.0)
    assert np.allclose(L, L.T)
    assert np.linalg.eigvalsh(L).min() > -1e-10  # positive semidefinite


def test_laplacian_rejects_asymmetric():
    W = np.array([[0.0, 1.0], [2.0, 0.0]])
    with pytest.raises(ValueError, match="not symmetric"):
        g.laplacian(W)


def test_laplacian_rejects_negative():
    W = np.array([[0.0, -1.0], [-1.0, 0.0]])
    with pytest.raises(ValueError, match="negative entries"):
        g.laplacian(W)


def test_pinv_satisfies_moore_penrose():
    L = g.laplacian(path_graph(6))
    P = g.pinv_laplacian(L)
    assert np.allclose(L @ P @ L, L, atol=1e-8)
    assert np.allclose(P @ L @ P, P, atol=1e-8)
    assert np.allclose(P @ np.ones(6), 0.0, atol=1e-8)  # the null space is the constant vector


# --------------------------------------------------------------------------
# Effective resistance, against the closed form
# --------------------------------------------------------------------------


def test_effective_resistance_series():
    """On a path graph R(0, k) = k / w, a sum of series resistances."""
    n, w = 6, 2.0
    P = g.pinv_laplacian(g.laplacian(path_graph(n, w)))
    for k in range(1, n):
        assert g.effective_resistance(P, 0, k) == pytest.approx(k / w, rel=1e-8)


def test_effective_resistance_parallel():
    """Two edges in parallel halve the resistance."""
    W1 = np.array([[0.0, 1.0], [1.0, 0.0]])
    W2 = np.array([[0.0, 2.0], [2.0, 0.0]])
    r1 = g.effective_resistance(g.pinv_laplacian(g.laplacian(W1)), 0, 1)
    r2 = g.effective_resistance(g.pinv_laplacian(g.laplacian(W2)), 0, 1)
    assert r2 == pytest.approx(r1 / 2, rel=1e-8)


# --------------------------------------------------------------------------
# Kirchhoff's law and the currents
# --------------------------------------------------------------------------


def test_kirchhoff_current_law():
    """L phi = b: the injected current is conserved."""
    W = path_graph(5)
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, source=0, sink=4)
    b = g.laplacian(W) @ phi
    expected = np.zeros(5)
    expected[0], expected[4] = 1.0, -1.0
    assert np.allclose(b, expected, atol=1e-8)


def test_edge_currents_are_antisymmetric():
    W = path_graph(5)
    P = g.pinv_laplacian(g.laplacian(W))
    F = g.edge_currents(W, g.potential(P, 0, 4))
    assert np.allclose(F, -F.T)


def test_series_path_carries_unit_current():
    """On a path the same unit current crosses every edge."""
    W = path_graph(5)
    P = g.pinv_laplacian(g.laplacian(W))
    F = g.edge_currents(W, g.potential(P, 0, 4))
    for i in range(4):
        assert F[i, i + 1] == pytest.approx(1.0, rel=1e-8)
    # An interior node also carries 1: one unit in and one out, so (1/2)(1+1).
    I = g.node_currents(F)
    assert np.allclose(I[1:4], 1.0)


def test_superposition_of_sources():
    """Diffusion is linear, so phi_S = sum_s w_s phi_s."""
    W = path_graph(6)
    P = g.pinv_laplacian(g.laplacian(W))
    phi_set = g.potential(P, source=[0, 1], sink=5)
    phi_mix = 0.5 * (g.potential(P, 0, 5) + g.potential(P, 1, 5))
    assert np.allclose(phi_set, phi_mix, atol=1e-10)


# --------------------------------------------------------------------------
# The single-step score as the short-time limit
# --------------------------------------------------------------------------


def test_one_hop_is_short_time_limit():
    """T_j(t)/t → W_js as t → 0。"""
    rng = np.random.default_rng(0)
    A = rng.random((7, 7))
    W = np.triu(A, 1)
    W = W + W.T
    src = 0
    t = 1e-7
    T = g.heat_kernel(W, t, src)
    ratio = T / t
    expected = g.one_hop(W, src)
    off = [j for j in range(7) if j != src]
    assert np.allclose(ratio[off], expected[off], rtol=1e-3)


def test_heat_relaxes_to_uniform():
    """On a connected graph T relaxes to 1/n, conserving the total."""
    W = path_graph(5)
    T = g.heat_kernel(W, t=1e4, source=0)
    assert np.allclose(T, 1 / 5, atol=1e-6)
    assert g.heat_kernel(W, t=0.3, source=0).sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Decomposition of the flow into routes
# --------------------------------------------------------------------------


def test_flow_decomposition_single_path():
    W = path_graph(5)
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, 0, 4)
    paths = g.decompose_flow(g.edge_currents(W, phi), phi, 0, 4)
    assert len(paths) == 1
    assert paths[0].nodes == [0, 1, 2, 3, 4]
    assert paths[0].flow == pytest.approx(1.0, rel=1e-6)


def test_flow_decomposition_two_parallel_paths():
    """The flow splits over two parallel routes and sums to what was injected."""
    #   1       3
    # 0   4   0   4   <- two routes; the upper one is wider
    W = np.zeros((5, 5))
    for a, b, w in [(0, 1, 2.0), (1, 4, 2.0), (0, 3, 1.0), (3, 4, 1.0)]:
        W[a, b] = W[b, a] = w
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, 0, 4)
    paths = g.decompose_flow(g.edge_currents(W, phi), phi, 0, 4)
    assert len(paths) == 2
    assert sum(p.flow for p in paths) == pytest.approx(1.0, rel=1e-6)
    # The wider route carries more, in a 2:1 split.
    assert paths[0].nodes == [0, 1, 4]
    assert paths[0].flow == pytest.approx(2 / 3, rel=1e-6)
