"""Regression tests for the cases a disconnected graph used to get wrong.

Each test here corresponds to a defect found in an independent audit of the
release. On a graph that is not connected, current cannot cross from one
component to another, and a node with no edges can supply nothing. The
pseudoinverse does not refuse such a request: it projects the injection onto its
range and answers the balanced problem that results, so the readouts come back
finite and positive, and nothing says that they answer a different question.
"""

import warnings

import numpy as np
import pytest

from plmatd import graph as g


def two_triangles() -> np.ndarray:
    """Two disjoint triangles: nodes 0-1-2 and 3-4-5, with no edge between."""
    W = np.zeros((6, 6))
    for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        W[a, b] = W[b, a] = 1.0
    return W


def test_component_labels_separates_the_two_triangles():
    label = g.component_labels(two_triangles())
    assert len(set(label.tolist())) == 2
    assert label[0] == label[1] == label[2]
    assert label[3] == label[4] == label[5]
    assert label[0] != label[3]


def test_component_labels_counts_an_edgeless_node_as_its_own_component():
    W = np.zeros((3, 3))
    W[0, 1] = W[1, 0] = 1.0
    label = g.component_labels(W)
    assert label[0] == label[1]
    assert label[2] != label[0]
    assert g.n_components(g.laplacian(W)) == 2


def test_resistance_between_components_is_infinite():
    """It used to come back finite, which reads as a positive transmission."""
    W = two_triangles()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    assert np.isfinite(g.effective_resistance(Lpinv, 0, 4))  # the old answer
    assert g.effective_resistance(Lpinv, 0, 4, W=W) == float("inf")


def test_resistance_within_a_component_is_unchanged_by_the_check():
    W = two_triangles()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    assert g.effective_resistance(Lpinv, 0, 1, W=W) == pytest.approx(
        g.effective_resistance(Lpinv, 0, 1)
    )


def test_potential_warns_when_the_injection_cannot_balance():
    W = two_triangles()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    with pytest.warns(RuntimeWarning, match="does not balance"):
        g.potential(Lpinv, 0, 4, W=W)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g.potential(Lpinv, 0, 1, W=W)


def test_an_isolated_source_is_reported():
    """The case met in practice: one member of a source set has no edges."""
    W = np.zeros((5, 5))
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        W[a, b] = W[b, a] = 1.0
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    # Stranding one source leaves both components unbalanced: the one holding
    # it has current to give and nowhere to send it, and the one holding the
    # rest is short by that source's share. Every terminal involved is named.
    with pytest.warns(RuntimeWarning, match=r"at nodes \[0, 3, 4\]"):
        g.potential(Lpinv, [0, 4], 3, W=W)


def test_a_node_outside_the_source_component_has_zero_potential():
    W = two_triangles()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(Lpinv, 0, 1)
    assert phi[3:].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_cli_rejects_unbalanced_mixed_sources(tmp_path, monkeypatch):
    """One isolated source makes the prescribed two-terminal flow infeasible."""
    import sys
    import quickstart as cli

    W = np.zeros((6, 6))
    W[0, 3] = W[3, 0] = 1.0
    monkeypatch.setattr(cli, "build_W", lambda *args: W)
    monkeypatch.setattr(sys, "argv", [
        "quickstart.py", "--sequence", "ACDEFG", "--source", "1,2",
        "--targets", "4", "--out", str(tmp_path),
    ])
    (tmp_path / "routes.tsv").write_text("stale")
    with pytest.raises(SystemExit, match="does not balance"):
        cli.main()
    assert not (tmp_path / "routes.tsv").exists()
    assert (tmp_path / "transport.tsv").is_file()
