"""pwf._igraph_layout must reproduce igraph::layout_with_fr after set.seed() (references: make_reference.R,
sections "IGRAPH FRUCHTERMAN-REINGOLD LAYOUT" and "IGRAPH FRUCHTERMAN-REINGOLD OPTIONS")."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pwf
from pwf._igraph_layout import layout_with_fr, _repulsion_scalar, _repulsion_vector
from pwf._r_random import RRandom

REF = Path(__file__).parent / "reference"
EDGES = pd.read_csv(REF / "igraph_fr_edges.csv")
COORDS = pd.read_csv(REF / "igraph_fr_coordinates.csv", dtype=str)
OPTIONS = pd.read_csv(REF / "igraph_fr_options.csv", dtype=str)
GRAPHS = list(dict.fromkeys(EDGES["graph"]))
SEEDS = [1, 42, 2026]


def _graph(name):
    d = EDGES[EDGES["graph"] == name]
    edges = [(int(a), int(b)) for a, b in zip(d["from"], d["to"]) if not np.isnan(a)]
    return int(d["n"].iloc[0]), edges


def _expected(frame, **key):
    c = frame
    for k, v in key.items():
        c = c[c[k] == str(v)]
    return np.c_[c["x"].astype(float), c["y"].astype(float)], float(c["next_runif"].iloc[0])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", GRAPHS)
def test_layout_matches_igraph(name, seed):
    n, edges = _graph(name)
    expected, next_u = _expected(COORDS, graph=name, seed=seed)
    pwf.set_seed(seed)
    got = layout_with_fr(n, edges, niter=1000)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    # the generator is where R leaves it
    assert pwf.get_rng().runif(1)[0] == next_u


def _options(case, **kw):
    seed = int(OPTIONS[OPTIONS["case"] == case]["seed"].iloc[0])
    expected, next_u = _expected(OPTIONS, case=case)
    pwf.set_seed(seed)
    n = len(expected)
    return n, expected, next_u, kw


def _path5():
    return 5, [(0, 1), (1, 2), (2, 3), (3, 4)]


SAME_SPOT = np.array([[0, 0], [0, 0], [1, 1], [2, 3], [2, 3]], dtype=float)


@pytest.mark.parametrize("case,edges,kw", [
    ("coinciding_connected", _path5()[1], dict(coords=SAME_SPOT, niter=100)),
    ("coinciding_disconnected", [(0, 1), (2, 3)], dict(coords=SAME_SPOT, niter=100)),
    ("weights", _path5()[1], dict(weights=[1, 2, 0.5, 3], niter=300)),
    ("bounds", _path5()[1], dict(minx=[-1] * 5, maxx=[1] * 5, miny=[0] * 5, maxy=[2] * 5, niter=300)),
    ("start_temp_niter", _path5()[1], dict(niter=37, start_temp=2.5)),
])
def test_options_match_igraph(case, edges, kw):
    n, expected, next_u, _ = _options(case)
    got = layout_with_fr(n, edges, **kw)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    assert pwf.get_rng().runif(1)[0] == next_u


def test_larger_graph_matches_igraph():
    n, expected, next_u, _ = _options("ring40")
    ring = [(i, (i + 1) % 40) for i in range(40)] + [(i, 20 + i) for i in range(10)]
    got = layout_with_fr(n, ring, niter=200)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    assert pwf.get_rng().runif(1)[0] == next_u


def test_vectorised_repulsion_equals_the_c_loop():
    """The vectorised sums are the C pair loop's sums to the last bit (connected and disconnected formulas)."""
    rng = np.random.default_rng(3)
    res = rng.normal(size=(15, 2))
    for conn, C in ((True, 0.0), (False, 15 * 15 ** 0.5)):
        vec = _repulsion_vector(res, conn, C)
        loop = _repulsion_scalar(res, conn, C, RRandom(1))
        assert vec[0] == loop[0] and vec[1] == loop[1]


def test_vectorised_repulsion_hands_over_when_vertices_coincide():
    assert _repulsion_vector(SAME_SPOT.copy(), True, 0.0) is None


def test_errors_like_igraph():
    with pytest.raises(ValueError):
        layout_with_fr(3, [(0, 1)], niter=-1)
    with pytest.raises(ValueError):
        layout_with_fr(2, [(0, 1)], weights=[0.0])
    with pytest.raises(NotImplementedError):
        layout_with_fr(1001, [])
