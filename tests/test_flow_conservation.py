"""Regression tests for the flow decomposition with more than one terminal.

The defect these cover: every source was allowed to start a route with unlimited
capacity. A source need not hold the highest potential, so current can enter it
from outside and leave again, and a route starting there counted that passing
current as though the source had supplied it. The shares then summed to more
than the current injected, which was observed at 106.9% in an audit and is
reproduced below.

What is asserted here is conservation, not a particular number of routes: the
decomposition is greedy and is truncated, so the shares need not sum to one. The
invariants are that no terminal carries more than its share of the injection,
and that the shares never sum to more than the injected current.
"""

import numpy as np
import pytest

from plmatd import graph as g


def fan() -> np.ndarray:
    """A graph where a source does not hold the highest potential.

    Node 0 feeds node 1 and node 2; node 1 is also named as a source, so current
    arrives at it from 0 as well as being injected there.
    """
    W = np.zeros((6, 6))
    for a, b, w in [(0, 1, 3.0), (0, 2, 1.0), (1, 3, 2.0), (2, 3, 1.0),
                    (1, 4, 1.0), (3, 5, 2.0), (4, 5, 1.0)]:
        W[a, b] = W[b, a] = w
    return W


def decompose(W, source, sink, min_fraction=1e-4):
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(Lpinv, source, sink)
    F = g.edge_currents(W, phi)
    return phi, F, g.decompose_flow(F, phi, source, sink, min_fraction=min_fraction)


def test_shares_never_exceed_the_injected_current():
    W = fan()
    for source, sink in [([0], [5]), ([0, 1], [5]), ([0, 1], [3, 5]), ([0, 2], [4, 5])]:
        _, _, paths = decompose(W, source, sink)
        total = sum(p.flow for p in paths)
        assert total <= 1.0 + 1e-9, (source, sink, total)


def test_no_source_supplies_more_than_its_share():
    W = fan()
    source, sink = [0, 1], [3, 5]
    _, _, paths = decompose(W, source, sink)
    per = {s: 0.0 for s in source}
    for p in paths:
        assert p.nodes[0] in per, "a route starts somewhere other than a source"
        per[p.nodes[0]] += p.flow
    for s, carried in per.items():
        assert carried <= 1.0 / len(source) + 1e-9, (s, carried)


def test_no_sink_absorbs_more_than_its_share():
    W = fan()
    source, sink = [0], [3, 5]
    _, _, paths = decompose(W, source, sink)
    per = {k: 0.0 for k in sink}
    for p in paths:
        assert p.nodes[-1] in per, "a route ends somewhere other than a sink"
        per[p.nodes[-1]] += p.flow
    for k, carried in per.items():
        assert carried <= 1.0 / len(sink) + 1e-9, (k, carried)


def test_routes_run_downhill_and_use_existing_edges():
    W = fan()
    source, sink = [0, 1], [3, 5]
    phi, _, paths = decompose(W, source, sink)
    for p in paths:
        for a, b in zip(p.nodes[:-1], p.nodes[1:]):
            assert W[a, b] > 0, (a, b)
            assert phi[a] > phi[b], (a, b)


def test_a_single_terminal_pair_is_unaffected():
    """The setting the paper reports: capping the source is not binding there.

    With one source the potential is highest there, so no current enters it and
    the sum of the shares is bounded by one for the same reason as before.
    """
    W = fan()
    _, _, paths = decompose(W, [0], [5], min_fraction=0.0)
    total = sum(p.flow for p in paths)
    assert total == pytest.approx(1.0, abs=1e-9)


def test_duplicate_terminals_are_refused():
    """A repeated index would silently inject less than one unit of current."""
    W = fan()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    with pytest.raises(ValueError, match="more than once"):
        g.potential(Lpinv, [0, 0], 5)
    with pytest.raises(ValueError, match="more than once"):
        g.potential(Lpinv, 0, [5, 5])


def test_the_injection_sums_to_zero_for_every_terminal_set():
    W = fan()
    n = len(W)
    for source, sink in [([0], [5]), ([0, 1], [3, 5])]:
        b = g._injection(n, source, sink)
        assert b.sum() == pytest.approx(0.0, abs=1e-12)
        assert b[np.asarray(source)].sum() == pytest.approx(1.0, abs=1e-12)
    # With the uniform reference the current is drawn out over every node, the
    # sources included, so their share is 1 - |S|/n rather than 1.
    b = g._injection(n, [0], None)
    assert b.sum() == pytest.approx(0.0, abs=1e-12)
    assert b[0] == pytest.approx(1.0 - 1.0 / n, abs=1e-12)


def widest_remaining(W, phi, F, paths, source, sink):
    """The widest route still feasible once the extracted ones are removed.

    A sink may be crossed, exactly as `decompose_flow` crosses it, so this is
    the real question of whether anything assignable is left, and not the
    question of whether this particular procedure can reach it.
    """
    inj = g._injection(len(W), source, sink)
    cap = np.where((F > 0) & (phi[:, None] > phi[None, :]), F, 0.0)
    rem_s = {s: float(inj[s]) for s in source}
    rem_k = {k: float(-inj[k]) for k in sink}
    for p in paths:
        for a, b in zip(p.nodes[:-1], p.nodes[1:]):
            cap[a, b] -= p.flow
        rem_s[p.nodes[0]] -= p.flow
        rem_k[p.nodes[-1]] -= p.flow
    best = np.zeros(len(W))
    for s in source:
        best[s] = max(rem_s[s], 0.0)
    for node in np.argsort(-phi):
        if best[node] <= 0:
            continue
        for j in np.nonzero(cap[node] > 1e-15)[0]:
            best[j] = max(best[j], min(best[node], cap[node, j]))
    widest = max(min(best[k], max(rem_k[k], 0.0)) for k in sink)
    return widest, sum(max(v, 0.0) for v in rem_s.values()), \
        sum(max(v, 0.0) for v in rem_k.values())


def test_several_sinks_decompose_completely():
    """The whole injected current is assigned, not merely at most all of it.

    An earlier version ended every route at the first sink it reached, which
    stranded the current that enters an interior sink and carries on
    downstream: on this graph it reported two thirds of the injection and the
    rest was unreachable by the procedure although the flow itself decomposes.
    """
    W = fan()
    source, sink = [0], [1, 3, 5]      # node 1 is interior and passes current on
    phi, F, paths = decompose(W, source, sink, min_fraction=0.0)
    extracted = sum(p.flow for p in paths)
    widest, left_src, left_snk = widest_remaining(W, phi, F, paths, source, sink)
    assert extracted == pytest.approx(1.0, abs=1e-9)
    assert left_src == pytest.approx(0.0, abs=1e-9)
    assert left_snk == pytest.approx(0.0, abs=1e-9)
    assert widest == pytest.approx(0.0, abs=1e-12)
    # and it got there by crossing the interior sink, not around it
    assert any(1 in p.nodes[1:-1] for p in paths)


def test_a_route_may_end_at_a_later_sink_than_the_first_it_meets():
    """The crossing has to be allowed for the decomposition to complete."""
    W = fan()
    phi, F, paths = decompose(W, [0], [1, 3, 5], min_fraction=0.0)
    crossing = [p for p in paths if 1 in p.nodes[1:-1]]
    assert crossing, "no route crossed the interior sink"
    for p in crossing:
        assert p.nodes[-1] in (3, 5)


def test_an_interior_sink_does_pass_current_on():
    """Why a route has to be allowed through a sink in the first place."""
    W = fan()
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(Lpinv, [0], [1, 3, 5])
    F = g.edge_currents(W, phi)
    inflow = float(F[:, 1][F[:, 1] > 0].sum())
    outflow = float(F[1][F[1] > 0].sum())
    assert outflow > 0
    assert inflow - outflow == pytest.approx(1.0 / 3.0, abs=1e-9)
