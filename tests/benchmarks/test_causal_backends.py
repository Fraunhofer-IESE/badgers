"""Cross-backend equivalence for the causal benchmark strategies.

The three strategies in ``benchmarks/generators/tabular_data/
_causal_backends.py`` must implement the SAME do-intervention: pinned
column kept, descendant conditional means equal, untouched rows identical.
Skipped when a backend's extra is not installed.
"""

import numpy as np
import pytest

from benchmarks.generators.tabular_data._causal_backends import (
    _chain_data,
    _LinearChainDGP,
    _PARAMS,
    DESCENDANT_COLS,
    INTERVENTION_NODE,
)


def _algebra_oracle(X):
    dgp = _LinearChainDGP().fit(X)
    out = X.copy()
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    out[rows] = dgp.intervene(
        out[rows].copy(), INTERVENTION_NODE, values=values,
        rng=np.random.default_rng(0))
    return out


def test_algebra_pins_and_recomputes():
    X = _chain_data(np.random.default_rng(0))
    out = _algebra_oracle(X)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    # pinned column
    np.testing.assert_allclose(out[rows, 1], values)
    # untouched rows bit-identical
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(out[keep], X[keep])
    # descendants recomputed: E[N3 | N2=v] = -v
    np.testing.assert_allclose(
        np.mean(out[rows, 2] + values), 0.0, atol=0.3)


def test_pgmpy_do_loop_matches_algebra_conditional_means():
    pytest.importorskip("pgmpy")
    from benchmarks.generators.tabular_data._causal_backends import (
        PgmpyDoLoopBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    pg = PgmpyDoLoopBenchmark(np.random.default_rng(0)).generate(
        X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    # pinned column identical
    np.testing.assert_allclose(pg[rows, 1], values)
    # descendant conditional means agree across strategies
    for col in DESCENDANT_COLS:
        np.testing.assert_allclose(
            np.mean(pg[rows, col] - algebra[rows, col]), 0.0, atol=0.15)
    # untouched rows bit-identical
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(pg[keep], X[keep])


def test_pymc_adapter_matches_algebra_conditional_means():
    pytest.importorskip("pymc")
    from benchmarks.generators.tabular_data._causal_backends import (
        PymcDGPBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    py = PymcDGPBenchmark(np.random.default_rng(0)).generate(
        X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    np.testing.assert_allclose(py[rows, 1], values)
    # descendants: posterior-averaged linear coefficients -> near-linear means
    for col in DESCENDANT_COLS:
        np.testing.assert_allclose(
            np.mean(py[rows, col] - algebra[rows, col]), 0.0, atol=0.4)
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(py[keep], X[keep])


def test_pymc_do_native_matches_algebra_conditional_means():
    pytest.importorskip("pymc")
    from benchmarks.generators.tabular_data._causal_backends import (
        PymcDoBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    do_out = PymcDoBenchmark(np.random.default_rng(0)).generate(
        X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    np.testing.assert_allclose(do_out[rows, 1], values)
    for col in DESCENDANT_COLS:
        np.testing.assert_allclose(
            np.mean(do_out[rows, col] - algebra[rows, col]), 0.0, atol=0.4)
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(do_out[keep], X[keep])


def test_gcm_loop_matches_algebra_conditional_means():
    pytest.importorskip("dowhy.gcm")
    from benchmarks.generators.tabular_data._causal_backends import (
        GcmInterventionalSamplesBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    gcm_out = GcmInterventionalSamplesBenchmark(
        np.random.default_rng(0)).generate(X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    np.testing.assert_allclose(gcm_out[rows, 1], values)
    for col in DESCENDANT_COLS:
        # 200 single-row draws per strategy -> SE(mean diff) ~ 0.16
        np.testing.assert_allclose(
            np.mean(gcm_out[rows, col] - algebra[rows, col]), 0.0, atol=0.4)
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(gcm_out[keep], X[keep])


def test_gcm_dgp_adapter_matches_algebra_conditional_means():
    """The SHIPPED GcmDGP adapter (own cascade, cached residuals)
    benchmarked head-to-head against the algebra oracle."""
    pytest.importorskip("dowhy.gcm")
    from benchmarks.generators.tabular_data._causal_backends import (
        GcmDGPAdapterBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    out = GcmDGPAdapterBenchmark(np.random.default_rng(0)).generate(
        X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    np.testing.assert_allclose(out[rows, 1], values)
    for col in DESCENDANT_COLS:
        np.testing.assert_allclose(
            np.mean(out[rows, col] - algebra[rows, col]), 0.0, atol=0.4)
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(out[keep], X[keep])


def test_gcm_single_call_matches_algebra_conditional_means():
    """The single-call gcm form: a resettable callable receives a full
    length-n value sequence (values on selected rows, originals elsewhere)
    and ONE interventional_samples call recomputes all affected rows."""
    pytest.importorskip("dowhy.gcm")
    from benchmarks.generators.tabular_data._causal_backends import (
        GcmInterventionalSamplesSingleCallBenchmark,
    )

    X = _chain_data(np.random.default_rng(0))
    algebra = _algebra_oracle(X)
    gcm_out = GcmInterventionalSamplesSingleCallBenchmark(
        np.random.default_rng(0)).generate(X, **_PARAMS)
    rows, values = _PARAMS["rows"], _PARAMS["values"]
    np.testing.assert_allclose(gcm_out[rows, 1], values)
    for col in DESCENDANT_COLS:
        np.testing.assert_allclose(
            np.mean(gcm_out[rows, col] - algebra[rows, col]), 0.0, atol=0.4)
    keep = np.setdiff1d(np.arange(len(X)), rows)
    np.testing.assert_array_equal(gcm_out[keep], X[keep])
