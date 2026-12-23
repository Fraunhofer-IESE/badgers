"""Tests for CausalDriftGenerator (delta propagation semantics).

Drift semantics: a single deterministic shift (applied to every affected
row) at the perturbation node, propagated to the descendants as a
delta: descendant_new = descendant_orig + beta @ delta_parents. Each node's
own exogenous noise is preserved exactly.
"""

import numpy as np
import pytest

from badgers.core.dgp.base import DGP
from badgers.core.selectors import AlwaysSelector, BernoulliSelector
from badgers.generators.tabular_data.drift.causal import CausalDriftGenerator


def test_generate__drift_systematic_shift(chain_data, make_gcm_dgp):
    X, graph, column_mapping = chain_data
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0]),
        shift_amount=1.0,
    )
    # in-place: same shape
    assert Xt.shape == X.shape
    assert np.all(np.isfinite(Xt))
    labels = gen.get_drift_labels()
    assert labels.dtype == bool
    assert labels.all()


def test_generate__drift_shift_is_constant_across_rows(chain_data, make_gcm_dgp):
    X, graph, column_mapping = chain_data
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0]),
        shift_amount=1.0,
    )
    # Drift is systematic: the shift is applied identically to
    # every affected row (deterministic). With the default selector all
    # rows are affected, so the per-row change at the perturbation node
    # must be a single constant.
    shift = Xt[:, 0] - X_orig[:, 0]
    assert np.allclose(shift, shift[0], atol=1e-8)


def test_generate__drift_zero_shift_recompute(chain_data, make_gcm_dgp):
    X, graph, column_mapping = chain_data
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0]),
        shift_amount=0.0,
    )
    # shift_amount=0 -> shift of exactly 0: the perturbed column is written
    # back unchanged (bit-identical). The DESCENDANTS are recomputed with
    # FRESH noise: statistically equivalent to the originals, not identical
    # (Pearl surgery, not delta propagation).
    np.testing.assert_array_equal(Xt[:, 0], X_orig[:, 0])
    dY = Xt[:, 1] - X_orig[:, 1]
    dZ = Xt[:, 2] - X_orig[:, 2]
    assert np.std(dY) > 0  # fresh noise, not a no-op
    np.testing.assert_allclose(np.mean(dY), 0.0, atol=0.1)
    np.testing.assert_allclose(np.mean(dZ), 0.0, atol=0.1)
    assert np.std(dY) < 0.5  # residual scale, not a structural shift


def test_generate__drift_propagates_recompute(chain_data, make_gcm_dgp):
    # Known-coefficients chain: Y = 2 X + eps_Y, Z = 0.5 Y + eps_Z.
    # Shifting X by a constant c must shift Y by beta_XY * c in expectation
    # and Z by beta_YZ * beta_XY * c: the descendants are RECOMPUTED with
    # fresh noise, so the deterministic shift comes through exactly on the
    # mean, not row-wise. The oracle goes through the FITTED mechanism
    # itself, so fitted-beta noise cancels in expectation.
    X, graph, column_mapping = chain_data
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(3))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0]),
        shift_amount=1.0,
    )
    dX = Xt[:, 0] - X_orig[:, 0]
    dB = Xt[:, 1] - X_orig[:, 1]
    dC = Xt[:, 2] - X_orig[:, 2]
    dY_det = (
        gen.dgp._response("Y", Xt[:, [0]])
        - gen.dgp._response("Y", X_orig[:, [0]])
    )
    dZ_det = (
        gen.dgp._response("Z", Xt[:, [1]])
        - gen.dgp._response("Z", X_orig[:, [1]])
    )
    # Fresh-noise residual is zero-mean: the deterministic shift comes
    # through exactly in expectation.
    np.testing.assert_allclose(np.mean(dB - dY_det), 0.0, atol=0.1)
    np.testing.assert_allclose(np.mean(dC - dZ_det), 0.0, atol=0.1)
    # The fresh residual is small relative to the structural shift.
    assert np.std(dB - dY_det) < 0.3
    assert np.std(dC - dZ_det) < 0.3
    # Loose sanity: the fitted betas must be near the true coefficients
    # (chain_data noise std is 0.1 -> SE(beta) ~ 0.01).
    np.testing.assert_allclose(np.mean(dB), 2.0 * np.mean(dX), rtol=0.1)
    np.testing.assert_allclose(np.mean(dC), 0.5 * np.mean(dB), rtol=0.1)


def test_generate__drift_magnitude(chain_data, make_gcm_dgp):
    X, graph, column_mapping = chain_data
    X_orig = X.copy()
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0]),
        shift_amount=2.0,
    )
    # The shift is deterministic: exactly shift_amount * col_std.
    shift = abs(Xt[0, 0] - X_orig[0, 0])
    np.testing.assert_allclose(shift, 2.0 * np.std(X_orig[:, 0]), rtol=1e-8)


def test_generate__drift_closed_form_exact(make_gcm_dgp):
    # Noise-free structural equations: least squares recovers beta exactly,
    # so the closed-form oracle holds to machine precision.
    import networkx as nx
    rng = np.random.default_rng(0)
    graph = nx.DiGraph()
    graph.add_edges_from([("X", "Y"), ("Y", "Z")])
    X = rng.normal(size=100)
    data = np.column_stack([X, 2.0 * X, 0.5 * (2.0 * X)])
    column_mapping = {"X": 0, "Y": 1, "Z": 2}
    data_orig = data.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(3))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(data))
    Xt = gen.generate(
        data, selector=AlwaysSelector([0]),
        shift_amount=1.0,
    )
    np.testing.assert_allclose(
        Xt[:, 1] - data_orig[:, 1], 2.0 * (Xt[:, 0] - data_orig[:, 0]), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        Xt[:, 2] - data_orig[:, 2], 1.0 * (Xt[:, 0] - data_orig[:, 0]), rtol=1e-10, atol=1e-12
    )


def test_generate__unfitted_dgp_is_fitted_lazily(chain_data, make_gcm_dgp):
    # Regression: an UNFITTED dgp must be fitted lazily inside generate()
    # (_require_dgp) instead of sailing past validation and crashing inside
    # intervene(). The lazy fit runs on the generate-time data, so the
    # drift is the same deterministic shift as with an explicitly fitted
    # DGP.
    X, graph, column_mapping = chain_data
    gen = CausalDriftGenerator(
        random_generator=np.random.default_rng(0),
        dgp=make_gcm_dgp(graph, column_mapping),
    )
    assert not gen.dgp.is_fitted()
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    Xt = gen.generate(X, selector=AlwaysSelector([0]), shift_amount=1.0)
    assert gen.dgp.is_fitted()
    # the perturbation column moved deterministically by 1 * column std
    shift = abs(Xt[0, 0] - X_orig[0, 0])
    np.testing.assert_allclose(shift, 1.0 * np.std(X_orig[:, 0]), rtol=1e-8)


def test_generate__validation_errors(chain_data):
    X, graph, column_mapping = chain_data
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    with pytest.raises(RuntimeError, match="no structure"):
        gen.generate(X, selector=AlwaysSelector([0]))


def test_generate__nan_input_does_not_poison(chain_data, make_gcm_dgp):
    # G9b: the drift scale is computed from the stage input. A NaN-bearing
    # perturbation column must not turn the WHOLE column NaN (NaN scale ->
    # NaN shift). NaN semantics: NaN rows stay NaN; the delta propagates to
    # descendants (Z becomes NaN where the Y delta was NaN) -- the same
    # NaN-cascade semantics as the missingness generator.
    X, graph, column_mapping = chain_data
    world_src = CausalDriftGenerator(random_generator=np.random.default_rng(2))
    world_src.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(1))
    gen.use_dgp(world_src.dgp)
    Xn = X.copy()
    Xn[:50, 1] = np.nan  # stage 1 (e.g. missingness) wrote NaNs into Y
    before = Xn.copy()  # snapshot BEFORE generate (in-place generator)
    n_nan_y = int(np.isnan(Xn[:, 1]).sum())
    Xt = gen.generate(Xn, selector=AlwaysSelector([1]),
                      shift_amount=0.5)
    # The perturbed column gains NO new NaN cells (finite scale).
    assert int(np.isnan(Xt[:, 1]).sum()) == n_nan_y
    # Column X (untouched upstream) gains no NaNs either.
    np.testing.assert_array_equal(np.isnan(Xt[:, 0]), np.isnan(before[:, 0]))
    # Finite Y rows received the shift.
    finite = np.isfinite(Xt[:, 1])
    assert finite.any()
    assert not np.allclose(Xt[finite, 1], before[finite, 1])
    # Descendant Z: NaN exactly where the Y delta was NaN (Y was NaN) or
    # Z was already NaN -- no OTHER new NaNs.
    expected_z_nan = np.isnan(before[:, 2]) | np.isnan(before[:, 1])
    np.testing.assert_array_equal(np.isnan(Xt[:, 2]), expected_z_nan)


def test_generate__all_nan_column_does_not_crash(chain_data, make_gcm_dgp):
    # G9b edge: a fully NaN column has no finite scale; the generator must
    # fall back to a finite scale (1.0) instead of producing a NaN shift
    # (which would silently poison the column).
    X, graph, column_mapping = chain_data
    world_src = CausalDriftGenerator(random_generator=np.random.default_rng(2))
    world_src.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(3))
    gen.use_dgp(world_src.dgp)
    Xn = X.copy()
    Xn[:, 1] = np.nan
    before = Xn.copy()  # snapshot BEFORE generate (in-place generator)
    Xt = gen.generate(Xn, selector=AlwaysSelector([1]),
                      shift_amount=0.5)
    # No crash; no NEW NaNs in the perturbed or upstream columns.
    assert int(np.isnan(Xt[:, 1]).sum()) == before.shape[0]
    np.testing.assert_array_equal(np.isnan(Xt[:, 0]), np.isnan(before[:, 0]))
    # Descendant Z is NaN exactly where the Y delta was NaN.
    np.testing.assert_array_equal(np.isnan(Xt[:, 2]), np.isnan(before[:, 1]))


def test_generate__selector_none_raises(chain_data, make_gcm_dgp):
    # The selector is required: it owns the intervention targets.
    # (Unlike the other causal generators, drift's signature has no
    # selector default -- pass None explicitly to hit the guard.)
    X, graph, column_mapping = chain_data
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    with pytest.raises(ValueError, match="selector is required"):
        gen.generate(X, selector=None, shift_amount=1.0)


def test_generate__shift_amount_dict_per_target(chain_data, make_gcm_dgp):
    # shift_amount as a dict keyed by COLUMN POSITION applies a per-target
    # shift: column 0 (X) moves by 1.0 * std(X), column 1 (Y) by 0.5 * std(Y).
    X, graph, column_mapping = chain_data
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=AlwaysSelector([0, 1]),
        shift_amount={0: 1.0, 1: 0.5},
    )
    np.testing.assert_allclose(
        np.abs(Xt[:, 0] - X_orig[:, 0]), 1.0 * np.std(X_orig[:, 0]), rtol=1e-8)
    np.testing.assert_allclose(
        np.abs(Xt[:, 1] - X_orig[:, 1]), 0.5 * np.std(X_orig[:, 1]), rtol=1e-8)


def test_generate__shift_amount_dict_missing_entry_raises(chain_data, make_gcm_dgp):
    # A dict keyed by column position must cover EVERY target column.
    X, graph, column_mapping = chain_data
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    with pytest.raises(ValueError, match="shift_amount dict is missing entries"):
        gen.generate(X, selector=AlwaysSelector([0, 1]), shift_amount={0: 1.0})


def test_generate__selector_gates_rows_bit_exactly(chain_data, make_gcm_dgp):
    # The selector owns the intervention: a row NOT selected for any
    # target must leave the output BIT-IDENTICAL to its input row -- no
    # drift shift, no descendant recompute. Kills the "shift every row"
    # implementation (labels stay correct there, so label-only tests
    # cannot detect it).
    X, graph, column_mapping = chain_data
    X_orig = X.copy()  # capture BEFORE generate (in-place generator)
    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
    Xt = gen.generate(
        X, selector=BernoulliSelector([0], rate=0.5,
                                      rng=gen.random_generator),
        shift_amount=1.0,
    )
    labels = gen.get_drift_labels()
    assert 0.2 < labels.mean() < 0.8  # the gate actually gates something
    np.testing.assert_array_equal(Xt[~labels], X_orig[~labels])


class _NoiselessChainDGP(DGP):
    """Deterministic 3-node chain X->Y->Z with Y = 2 X, Z = 0.5 Y, no
    noise (the GCM backend cannot express a world with a constant node:
    the regression fit would be degenerate)."""

    def __init__(self, graph, column_mapping, beta):
        self.graph = graph
        self.column_mapping = column_mapping
        self._beta = beta
        self._fitted = False

    def fit(self, X):
        self._fitted = True
        return self

    def is_fitted(self):
        return self._fitted

    def _response(self, node, parent_values):
        parents = list(self.graph.predecessors(node))
        coefs = np.array([self._beta[node][p] for p in parents])
        return parent_values @ coefs

    def _structural(self, node, parent_values, rng, n):
        return self._response(node, parent_values)


def test_generate__constant_column_uses_unit_scale():
    # G9b: a constant column has std 0; the scale fallback replaces it
    # with 1.0 so the configured shift_amount is applied IN FULL. Without
    # the fallback the shift would multiply by std=0 and a constant
    # target column could never move (and its descendants would never
    # recompute).
    import networkx as nx

    graph = nx.DiGraph([("X", "Y"), ("Y", "Z")])
    column_mapping = {"X": 0, "Y": 1, "Z": 2}
    X = np.random.default_rng(0).normal(size=(40, 3))
    X[:, 1] = 5.0  # constant node Y
    X[:, 2] = 0.5 * X[:, 1]  # deterministic descendant Z
    before = X.copy()

    gen = CausalDriftGenerator(random_generator=np.random.default_rng(0))
    gen.use_dgp(_NoiselessChainDGP(graph, column_mapping,
                                   {"Y": {"X": 2.0}, "Z": {"Y": 0.5}}))
    Xt = gen.generate(X, selector=AlwaysSelector([1]), shift_amount=1.0)
    # The constant column moved by exactly shift_amount (unit scale).
    np.testing.assert_array_equal(Xt[:, 1], before[:, 1] + 1.0)
    # The deterministic descendant was recomputed from the shifted value.
    np.testing.assert_array_equal(Xt[:, 2], 0.5 * (before[:, 1] + 1.0))
    # The untouched upstream column is bit-identical.
    np.testing.assert_array_equal(Xt[:, 0], before[:, 0])
    labels = gen.get_drift_labels()
    assert labels.all()

