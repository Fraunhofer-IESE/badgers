"""Tests for the value-level intervention (Pearl surgery on given rows).

Uses a test-local linear-chain DGP (``_ChainDGP``) so the expected values
are near-exact without shipping any causal mechanism in the library
(badgers owns no DGP mechanism — only backends do; ADR-008).
``intervene`` semantics (ADR-008): fix the nodes at ``values``, recompute
ALL their descendants with fresh noise; upstream and non-descendant columns
and rows untouched; intervened nodes stay pinned even if one is a
descendant of another. The ordered-descendants helper is pinned too.
"""

import networkx as nx
import numpy as np
import pytest

from badgers.core.dgp import ordered_descendants
from badgers.core.dgp.base import DGP


class _ChainDGP(DGP):
    """Test-local X -> Y -> Z engine: Y = 2X, Z = 0.5Y, Gaussian noise."""

    def __init__(self, noise=0.05):
        graph = nx.DiGraph()
        graph.add_edges_from([("X", "Y"), ("Y", "Z")])
        self.graph = graph
        self.column_mapping = {"X": 0, "Y": 1, "Z": 2}
        self._noise = noise

    def is_fitted(self):
        return True

    def _response(self, node, parent_values):
        betas = {"X": 0.0, "Y": 2.0, "Z": 0.5}[node]
        return betas * parent_values.ravel()

    def _draw_noise(self, node, rng, n):
        std = self._noise
        return rng.normal(0.0, std, size=n) if std > 0 else np.zeros(n)

    def _structural(self, node, parent_values, rng, n):
        return self._response(node, parent_values) \
            + self._draw_noise(node, rng, n)


def _chain_data(n=400, seed=0):
    """X -> Y -> Z with Y = 2X + N(0,0.05), Z = 0.5Y + N(0,0.05)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(0, 0.05, size=n)
    z = 0.5 * y + rng.normal(0, 0.05, size=n)
    return np.column_stack([x, y, z])


def _chain_dgp(noise=0.05):
    return _ChainDGP(noise=noise), _chain_data()


def test_ordered_descendants_topological_order():
    graph = nx.DiGraph()
    graph.add_edges_from([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")])
    assert ordered_descendants(graph, ["A"]) == ["B", "C", "D"]
    # a leaf has no descendants
    assert ordered_descendants(graph, ["D"]) == []


def test_intervene_requires_rng():
    dgp, rows = _chain_dgp()
    with pytest.raises(ValueError, match="rng"):
        dgp.intervene(rows.copy(), ["X"])


def test_intervene_noise_free_is_deterministic():
    # With noise-free mechanisms the recomputation is exact: the whole
    # downstream chain is re-derived from the intervened value.
    dgp, rows = _chain_dgp(noise=0.0)
    before = rows.copy()
    out = dgp.intervene(rows, "X", values=rows[:, 0] + 3.0,
                        rng=np.random.default_rng(0))
    assert out is rows  # in-place contract: the same array is returned
    np.testing.assert_allclose(out[:, 0], before[:, 0] + 3.0)   # pinned
    np.testing.assert_allclose(out[:, 1], 2.0 * (before[:, 0] + 3.0), atol=1e-9)
    np.testing.assert_allclose(
        out[:, 2], 0.5 * (2.0 * (before[:, 0] + 3.0)), atol=1e-9
    )


def test_intervene_values_none_keeps_pinned_columns():
    # values=None: the current column values ARE the intervention (callers
    # that pre-write their perturbation); the pinned nodes are not
    # recomputed, the descendants are.
    dgp, rows = _chain_dgp(noise=0.0)
    before = rows.copy()
    rows[:, 0] += 3.0
    out = dgp.intervene(rows, ["X"], rng=np.random.default_rng(0))
    np.testing.assert_allclose(out[:, 0], before[:, 0] + 3.0)
    np.testing.assert_allclose(out[:, 1], 2.0 * (before[:, 0] + 3.0), atol=1e-9)
    np.testing.assert_allclose(
        out[:, 2], 0.5 * (2.0 * (before[:, 0] + 3.0)), atol=1e-9
    )


def test_intervene_pinned_descendant_not_recomputed():
    # X -> Y -> Z, intervene on BOTH X and Y: Y is pinned (its own value is
    # the intervention) even though it is a descendant of X; only Z is
    # recomputed, FROM Y's (intervened) value.
    dgp, rows = _chain_dgp(noise=0.0)
    y_new = rows[:, 1] + 10.0
    out = dgp.intervene(rows, ["X", "Y"], rng=np.random.default_rng(0),
                        values=[rows[:, 0] + 3.0, y_new])
    np.testing.assert_allclose(out[:, 1], y_new)  # pinned, not recomputed
    np.testing.assert_allclose(out[:, 2], 0.5 * y_new, atol=1e-9)


def test_intervene_recompute_redraws_descendant_noise():
    dgp, rows = _chain_dgp(noise=0.3)
    before = rows.copy()
    out = dgp.intervene(rows, ["X"], values=rows[:, 0] + 3.0,
                        rng=np.random.default_rng(1))
    # descendants are recomputed from the perturbed parents with FRESH noise
    deterministic_y = 2.0 * (before[:, 0] + 3.0)
    residual = out[:, 1] - deterministic_y
    assert np.std(residual) > 0.15
    np.testing.assert_allclose(np.mean(residual), 0.0, atol=0.1)


def test_intervene_nondescendant_parent_contributes():
    # X -> Y, W -> Y: intervening on X keeps W's contribution (only X's
    # influence is re-derived).
    graph = nx.DiGraph()
    graph.add_edges_from([("X", "Y"), ("W", "Y")])
    column_mapping = {"W": 0, "X": 1, "Y": 2}
    n = 400
    w = np.random.default_rng(0).normal(size=n)
    x = np.random.default_rng(1).normal(size=n)
    y = 2.0 * x + 0.5 * w + np.random.default_rng(2).normal(0, 0.05, size=n)
    data = np.column_stack([w, x, y])

    class _TwoParentDGP(DGP):
        def __init__(self):
            self.graph = graph
            self.column_mapping = column_mapping

        def is_fitted(self):
            return True

        def _response(self, node, parent_values):
            # parent order is [X, W] (graph edge order)
            x = parent_values[:, 0]
            w = parent_values[:, 1]
            return 2.0 * x + 0.5 * w

        def _draw_noise(self, node, rng, n):
            return np.zeros(n)

        def _structural(self, node, parent_values, rng, n):
            return self._response(node, parent_values)

    dgp = _TwoParentDGP()
    rows = data[:1].copy()
    out = dgp.intervene(rows, ["X"], values=np.array([4.0]),
                        rng=np.random.default_rng(0))
    # W untouched; Y recomputed from the pinned X and the row's own W
    np.testing.assert_allclose(out[:, 0], rows[:, 0].ravel())   # W untouched
    np.testing.assert_allclose(
        out[:, 2], 2.0 * 4.0 + 0.5 * rows[:, 0], atol=1e-9
    )


def test_intervene_unknown_node_raises():
    dgp, rows = _chain_dgp()
    with pytest.raises(KeyError):
        dgp.intervene(rows, ["NOPE"], values=[rows[:, 0]],
                      rng=np.random.default_rng(0))
