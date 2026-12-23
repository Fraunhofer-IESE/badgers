"""Conformance tests for the ``GcmDGP`` adapter (dowhy extra).

The adapter accepts an EXTERNALLY built ``gcm.StructuralCausalModel``
and delegates mechanism fitting to ``gcm.fit``; the whole-graph verbs
(``sample``/``intervene``) run on the private cascade algebra with the
caller's rng.
"""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dowhy.gcm")

import dowhy.gcm as gcm  # noqa: E402
from dowhy.gcm.ml import PredictionModel, create_linear_regressor  # noqa: E402

from badgers.core.dgp.backends.gcm import GcmDGP  # noqa: E402


class SinModel(PredictionModel):
    """Deterministic f(A) = sin(A) — a NON-linear custom mechanism."""

    def fit(self, X, Y):
        pass

    def predict(self, X):
        return np.sin(np.asarray(X)).ravel()

    def clone(self):
        return SinModel()


def _build_scm():
    """A -> B -> C; A empirical root, B = sin(A) + e, C = 0.5 B + e (linear ANM)."""
    graph = nx.DiGraph([("A", "B"), ("B", "C")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism("B", gcm.AdditiveNoiseModel(prediction_model=SinModel()))
    cm.set_causal_mechanism("C", gcm.AdditiveNoiseModel(prediction_model=create_linear_regressor()))
    return cm


def _chain_data(n=500, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 3))
    X[:, 0] = rng.normal(size=n)
    X[:, 1] = np.sin(X[:, 0]) + rng.normal(0, noise, size=n)
    X[:, 2] = 0.5 * X[:, 1] + rng.normal(0, noise, size=n)
    return X


def test_fit_and_sample_shapes():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    assert dgp.is_fitted()
    sample = dgp.sample(np.random.default_rng(0), 200)
    assert sample.shape == (200, 3)
    # the non-linear sin link is REPRODUCED through the adapter's private
    # deterministic hook (the edit views' oracle)
    parents = np.array([[1.0], [-2.0], [3.0]])
    np.testing.assert_allclose(
        dgp._response("B", parents), np.sin(parents).ravel(), atol=1e-6
    )


def test_sample_reconstructs_mechanism_relationships():
    data = _chain_data(n=2000)
    dgp = GcmDGP(_build_scm()).fit(data)
    Xs = dgp.sample(np.random.default_rng(1), 5000)
    # root marginal: mean/std close to training data
    assert np.mean(Xs[:, 0]) == pytest.approx(np.mean(data[:, 0]), abs=0.1)
    assert np.std(Xs[:, 0]) == pytest.approx(np.std(data[:, 0]), rel=0.1)
    # sin link: corr(Xs0, Xs1) high and regression on sin(A) tight
    coef = np.polyfit(np.sin(Xs[:, 0]), Xs[:, 1], 1)
    assert coef[0] == pytest.approx(1.0, abs=0.1)
    assert coef[1] == pytest.approx(0.0, abs=0.05)
    # linear link C ~ 0.5 B
    coef_c = np.polyfit(Xs[:, 1], Xs[:, 2], 1)
    assert coef_c[0] == pytest.approx(0.5, abs=0.1)


def test_root_marginal_reconstructed():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    Xs = dgp.sample(np.random.default_rng(0), 5000)
    assert np.std(Xs[:, 0]) == pytest.approx(np.std(data[:, 0]), rel=0.1)
    assert np.mean(Xs[:, 0]) == pytest.approx(np.mean(data[:, 0]), abs=0.05)


def test_sample_noise_scale_matches_fitted_residuals():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    shocks = dgp._draw_noise("C", np.random.default_rng(0), 5000)
    assert shocks.shape == (5000,)
    # fitted residual std ~ 0.1
    assert 0.05 < np.std(shocks) < 0.2
    # caller-rng reproducibility
    np.testing.assert_array_equal(
        shocks, dgp._draw_noise("C", np.random.default_rng(0), 5000)
    )


def test_default_column_mapping_follows_graph_order():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    assert dgp.column_mapping == {"A": 0, "B": 1, "C": 2}


# ---- error-path tests --------------------------------------------------


def test_unsupported_mechanism_raises_not_implemented():
    graph = nx.DiGraph([("A", "B")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism("B", object())  # dummy: unsupported mechanism type
    data = _chain_data()[:, :2]
    with pytest.raises(NotImplementedError, match="'B'"):
        GcmDGP(cm).fit(data)


def test_missing_mechanism_raises():
    graph = nx.DiGraph([("A", "B")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    # node B deliberately left without a mechanism
    data = _chain_data()[:, :2]
    with pytest.raises(ValueError, match="'B'"):
        GcmDGP(cm).fit(data)


def test_root_anm_raises():
    graph = nx.DiGraph()
    graph.add_node("A")
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.AdditiveNoiseModel(prediction_model=create_linear_regressor()))
    data = _chain_data()[:, [0]]
    with pytest.raises(ValueError, match="root"):
        GcmDGP(cm).fit(data)


def test_empirical_root_with_parents_raises():
    graph = nx.DiGraph([("A", "B")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism("B", gcm.EmpiricalDistribution())
    data = _chain_data()[:, :2]
    with pytest.raises(ValueError, match="'B'"):
        GcmDGP(cm).fit(data)


def test_explicit_column_mapping_reorder():
    # 2-node chain A -> B with data columns SWAPPED: col 1 = A, col 0 = B
    graph = nx.DiGraph([("A", "B")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism("B", gcm.AdditiveNoiseModel(prediction_model=SinModel()))
    rng = np.random.default_rng(0)
    n = 500
    a = rng.normal(size=n)
    b = np.sin(a) + rng.normal(0, 0.1, size=n)
    data = np.zeros((n, 2))
    data[:, 1] = a
    data[:, 0] = b
    dgp = GcmDGP(cm, column_mapping={"A": 1, "B": 0}).fit(data)
    assert dgp.column_mapping == {"A": 1, "B": 0}
    sample = dgp.sample(np.random.default_rng(1), 2000)
    # col 1 is the root A, col 0 is the sin-of-A child B
    assert np.std(sample[:, 1]) == pytest.approx(np.std(a), rel=0.1)
    coef = np.polyfit(np.sin(sample[:, 1]), sample[:, 0], 1)
    assert coef[0] == pytest.approx(1.0, abs=0.1)
    # the deterministic hook consumes the parent column per the mapping
    parents = np.array([[2.0], [-1.0]])
    np.testing.assert_allclose(
        dgp._response("B", parents), np.sin(parents).ravel(), atol=1e-6
    )


def test_explicit_column_mapping_incomplete_raises():
    cm = _build_scm()
    data = _chain_data()
    with pytest.raises(ValueError, match="column_mapping"):
        GcmDGP(cm, column_mapping={"A": 0, "B": 1})
    with pytest.raises(ValueError, match="column_mapping"):
        GcmDGP(cm, column_mapping={"A": 0, "B": 1, "C": 1})


# ---- linear slope recovery ---------------------------------------------


def _linear_chain_data(n=300, seed=0, noise=0.1):
    """X -> Y -> Z; Y = 2X + e, Z = 0.5Y + e."""
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()
    graph.add_edges_from([("X", "Y"), ("Y", "Z")])
    X = rng.normal(size=n)
    Y = 2.0 * X + rng.normal(0, noise, size=n)
    Z = 0.5 * Y + rng.normal(0, noise, size=n)
    return np.column_stack([X, Y, Z]), graph


def test_fitted_mechanism_recovers_true_slope(make_gcm_dgp):
    # The fitted linear mechanism recovers the TRUE structural slopes
    # (Y = 2X, Z = 0.5Y) within tolerance: the default regressor is
    # slightly regularized (RidgeCV), so slopes drift a little at larger
    # |parent| values.
    data, graph = _linear_chain_data()
    ours = make_gcm_dgp(graph).fit(data)
    parents = np.array([[1.0], [-2.0], [3.0]])
    np.testing.assert_allclose(
        ours._response("Y", parents), 2.0 * parents[:, 0], atol=2e-2
    )
    np.testing.assert_allclose(
        ours._response("Z", parents), 0.5 * parents[:, 0], atol=2e-2
    )


# ---- intervene-conformance tests ---------------------------------------


def test_intervene_semantics():
    # do(B = 10): B pinned, A untouched, C recomputed toward 0.5 * 10
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    rows = data[:50].copy()
    before = rows.copy()
    rows = dgp.intervene(
        rows, ["B"], [np.full(50, 10.0)], rng=np.random.default_rng(0)
    )
    np.testing.assert_allclose(rows[:, 0], before[:, 0])   # A untouched
    np.testing.assert_allclose(rows[:, 1], 10.0)           # B pinned
    assert np.allclose(np.mean(rows[:, 2]), 5.0, atol=0.5)  # C ~ 0.5 * B


def test_intervene_without_values_pins_current_column():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    rows = data[:50].copy()
    before_b = rows[:, 1].copy()
    rows = dgp.intervene(rows, ["B"], None, rng=np.random.default_rng(0))
    np.testing.assert_allclose(rows[:, 1], before_b)       # B stays as-is
    assert np.all(np.isfinite(rows[:, 2]))                 # C recomputed, finite
    assert np.count_nonzero(np.abs(rows[:, 2] - data[:50, 2]) > 1e-9) > 0  # C differs somewhere


def test_sample_reproducible_with_same_seed():
    data = _chain_data()
    dgp = GcmDGP(_build_scm()).fit(data)
    s1 = dgp.sample(np.random.default_rng(7), 100)
    s2 = dgp.sample(np.random.default_rng(7), 100)
    np.testing.assert_array_equal(s1, s2)


# ---- discrete-node tests -----------------------------------------------


def _build_discrete_scm():
    """A (continuous root) -> D (binary, logistic on sin(A))."""
    graph = nx.DiGraph([("A", "D")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism(
        "D",
        gcm.ClassifierFCM(gcm.ml.create_logistic_regression_classifier()),
    )
    return cm


def _discrete_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(3.0 * np.sin(A))))
    # dowhy-gcm classifiers require STRING categorical targets; keep A
    # float via a DataFrame (a numpy object array would coerce A too)
    D = np.where(rng.random(n) < p, "1", "0")
    return pd.DataFrame({"A": A, "D": D})


def test_classifier_fcm_discrete_node():
    data = _discrete_data()
    dgp = GcmDGP(_build_discrete_scm()).fit(data)
    Xs = dgp.sample(np.random.default_rng(1), 5000)
    assert set(np.unique(Xs[:, 1])) <= {0.0, 1.0}
    # marginal rate close to training rate
    train_rate = np.mean(np.asarray(data["D"], dtype=float))
    assert np.mean(Xs[:, 1]) == pytest.approx(train_rate, abs=0.08)
    # sampling reproducible with the caller's rng
    s1 = dgp.sample(np.random.default_rng(3), 100)
    s2 = dgp.sample(np.random.default_rng(3), 100)
    np.testing.assert_array_equal(s1, s2)
    # the class is the noise draw of the classifier node (deterministic
    # part contributes zeros)
    np.testing.assert_allclose(
        dgp._response("D", data[["A"]].head(10)), np.zeros(10)
    )
    classes = dgp._draw_noise("D", np.random.default_rng(0), 10)
    assert classes.shape == (10,)
    assert set(np.unique(classes)) <= {0.0, 1.0}


def test_intervene_discrete_node():
    # do(D = 1.0): D pinned regardless of the logistic mechanism
    data = _discrete_data()
    dgp = GcmDGP(_build_discrete_scm()).fit(data)
    rows_np = np.column_stack([data["A"].to_numpy(), data["D"].astype(float)])[:50]
    rows = dgp.intervene(
        rows_np, ["D"], [np.full(50, 1.0)], rng=np.random.default_rng(0)
    )
    np.testing.assert_allclose(rows[:, 1], 1.0)
    assert np.all(np.isfinite(rows))


# ---- structural delegation (dowhy owns the composition math) ------------


def _build_count_scm():
    """A (count root) -> C (DiscreteAdditiveNoiseModel on A)."""
    graph = nx.DiGraph([("A", "C")])
    cm = gcm.StructuralCausalModel(graph)
    cm.set_causal_mechanism("A", gcm.EmpiricalDistribution())
    cm.set_causal_mechanism(
        "C",
        gcm.DiscreteAdditiveNoiseModel(prediction_model=create_linear_regressor()),
    )
    return cm


def _count_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 5, size=n).astype(float)
    C = np.round(A + rng.normal(0, 0.4, size=n))
    return np.column_stack([A, C])


def test_discrete_anm_values_are_integral():
    """Regression: the deterministic part of a DiscreteAdditiveNoiseModel
    is the ROUNDED prediction — the cascade must delegate to dowhy's
    evaluate (round(predict) + noise), not raw predict + residuals (the
    old translation layer produced fractional garbage)."""
    data = _count_data()
    dgp = GcmDGP(_build_count_scm()).fit(data)
    Xs = dgp.sample(np.random.default_rng(0), 200)
    assert np.all(Xs[:, 1] == np.floor(Xs[:, 1]))
    # the private deterministic hook: the ROUNDED prediction
    parents = np.array([[0.5], [1.7], [3.2]])
    det = dgp._response("C", parents)
    assert np.all(det == np.floor(det))


def test_discrete_anm_intervene_recompute_stays_integral():
    # do(A = 2): C recomputed through the discrete mechanism
    data = _count_data()
    dgp = GcmDGP(_build_count_scm()).fit(data)
    rows = data[:40].copy()
    out = dgp.intervene(
        rows, ["A"], [np.full(40, 2.0)], rng=np.random.default_rng(0)
    )
    np.testing.assert_allclose(out[:, 0], 2.0)
    assert np.all(out[:, 1] == np.floor(out[:, 1]))
