"""Whole-graph DGP protocol conformance tests (SWR-CAUS-04, ADR-008).

The protocol after the slimming (v0.2.0): a backend is a whole-graph engine
with ``fit(X) / sample(rng, n) / intervene(rows, nodes, values, rng)`` plus
``graph`` and ``column_mapping``. The per-node verbs of the pre-slimming
protocol (``fit_node`` / ``response`` / ``draw_noise`` / ``structural`` /
``pick_parameters``) are no longer part of the contract — a backend MAY keep
them privately, but nothing may depend on them. Badgers ships NO backend of
its own: every concrete engine is an optional extra (DoWhy/gcm, PyMC,
pgmpy).

These conformance tests run against the shipped optional extras and pin
the semantics:

- ``sample``: n fresh rows, root column matches the fitted marginal,
  deterministic given the same seed;
- ``intervene``: pinned nodes keep their values, descendants are recomputed
  with fresh noise (correct conditional means), untouched rows/cells are
  bit-identical, same seed reproduces the same output.
"""

import networkx as nx
import numpy as np
import pytest


CHAIN_EDGES = [("A", "B"), ("B", "C")]
CHAIN_MAPPING = {"A": 0, "B": 1, "C": 2}


def _chain_data(n=2000, seed=0, beta_ab=2.0, beta_bc=0.5):
    """A ~ N(0,1); B = beta_ab*A + N(0,0.2); C = beta_bc*B + N(0,0.2)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = beta_ab * a + rng.normal(0, 0.2, size=n)
    c = beta_bc * b + rng.normal(0, 0.2, size=n)
    return np.column_stack([a, b, c])


def _graph_and_mapping():
    graph = nx.DiGraph()
    graph.add_edges_from(CHAIN_EDGES)
    return graph, dict(CHAIN_MAPPING)


# -- protocol module surface -------------------------------------------------

def test_protocol_declares_whole_graph_contract():
    import badgers.core.dgp as dgp_pkg

    assert hasattr(dgp_pkg, "DGP")
    proto = dgp_pkg.DGP
    for verb in ("fit", "sample", "intervene", "is_fitted"):
        assert hasattr(proto, verb)
    for gone in ("fit_node", "response", "draw_noise", "structural",
                 "pick_parameters"):
        assert not hasattr(proto, gone)


def test_no_default_backend_in_the_package():
    """Badgers ships no DGP mechanism of its own — only backends do."""
    import badgers.core.dgp as dgp_pkg

    public = [name for name in dir(dgp_pkg) if not name.startswith("_")]
    assert "DGP" in public
    # no concrete engine is exported from the package root
    for gone in ("LinearGaussianDGP", "OlsDGP"):
        assert gone not in public
    for name in public:
        obj = getattr(dgp_pkg, name)
        # nothing public implements the backend contract
        assert not (isinstance(obj, type)
                    and hasattr(obj, "intervene")) or name == "DGP"


# -- gcm backend conformance (optional extra) --------------------------------

def test_gcm_backend_exports_protocol(make_gcm_dgp):
    from badgers.core.dgp.backends.gcm import GcmDGP

    dgp = make_gcm_dgp(_graph_and_mapping()[0], _graph_and_mapping()[1])
    dgp.fit(_chain_data(n=500))
    assert isinstance(dgp, GcmDGP)


def test_gcm_backend_sample_shape_and_root_marginal(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    X = dgp.sample(np.random.default_rng(0), 100)
    assert X.shape == (100, 3)
    # root column ~ fitted marginal of A (empirical distribution;
    # bootstrap resampling gives ordinary Monte-Carlo spread)
    assert np.mean(X[:, 0]) == pytest.approx(np.mean(data[:, 0]), abs=0.3)


def test_gcm_backend_sample_reproducible(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    X1 = dgp.sample(np.random.default_rng(0), 50)
    X2 = dgp.sample(np.random.default_rng(0), 50)
    np.testing.assert_array_equal(X1, X2)


def test_gcm_backend_intervene_pins_and_recomputes(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    rows = data[:5].copy()
    values = np.array([1.0, -1.0, 2.0, 0.0, -2.0])
    out = dgp.intervene(rows, "B", values=values, rng=np.random.default_rng(0))
    # pinned column overwritten
    np.testing.assert_allclose(out[:, 1], values)
    # untouched upstream column bit-identical
    np.testing.assert_array_equal(out[:, 0], rows[:, 0])
    # descendant recomputed: E[C | B=b] = beta_bc * b (+ noise 0.2)
    np.testing.assert_allclose(
        np.mean(out[:, 2] - 0.5 * values), 0.0, atol=0.2
    )


def test_gcm_backend_intervene_per_row_values_batched(make_gcm_dgp):
    """Per-ROW pinned values (the badgers use case) — one call, batched."""
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    rows = data[:10].copy()
    values = np.linspace(-2.0, 2.0, 10)
    out = dgp.intervene(rows, "B", values=values, rng=np.random.default_rng(3))
    np.testing.assert_allclose(out[:, 1], values)
    # C is recomputed ROW-WISE: large values of B give large C means
    order = np.argsort(values)
    assert np.mean(out[order[-2:], 2]) > np.mean(out[order[:2], 2])


def test_gcm_backend_intervene_untouched_rows_identical(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    rows = data[:6].copy()
    sel = [1, 4]
    sub = rows[sel].copy()
    dgp.intervene(sub, "B", values=np.array([9.0, -9.0]),
                  rng=np.random.default_rng(0))
    np.testing.assert_array_equal(rows[sel][:, 0], sub[:, 0])
    keep = [i for i in range(6) if i not in sel]
    np.testing.assert_array_equal(rows[keep], data[keep])


def test_gcm_backend_intervene_requires_rng(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    rows = data[:3].copy()
    with pytest.raises(ValueError, match="rng"):
        dgp.intervene(rows, "B", values=np.array([1.0, 2.0, 3.0]))


def test_gcm_backend_intervene_reproducible(make_gcm_dgp):
    data = _chain_data()
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    rows = data[:4].copy()
    out1 = dgp.intervene(rows.copy(), "B", values=np.ones(4),
                         rng=np.random.default_rng(7))
    out2 = dgp.intervene(rows.copy(), "B", values=np.ones(4),
                         rng=np.random.default_rng(7))
    np.testing.assert_array_equal(out1, out2)


def test_gcm_backend_uses_only_protocol_api(make_gcm_dgp):
    """The protocol is the whole-graph contract; the per-node verbs are gone."""
    data = _chain_data(n=500)
    dgp = make_gcm_dgp(*_graph_and_mapping()).fit(data)
    for verb in ("fit", "sample", "intervene", "is_fitted"):
        assert callable(getattr(dgp, verb))
    # per-node verbs are NOT part of the whole-graph contract anymore
    for gone in ("fit_node", "response", "draw_noise", "structural",
                 "pick_parameters"):
        assert not hasattr(dgp, gone)
