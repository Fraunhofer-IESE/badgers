"""Tests for CausalLabelNoiseGenerator."""
import numpy as np
import pytest
from numpy.random import default_rng

from badgers.generators.tabular_data.noise.causal_label_noise import (
    CausalLabelNoiseGenerator,
)


class TestCausalLabelNoiseGenerator:
    """Causal label flips + Pearl-surgery propagation over the chain DGP."""

    def test_generate__flip_and_propagate(self, chain_data, make_gcm_dgp):
        """Selected rows are flipped at the target and their descendants are
        recomputed with fresh noise; the target column changes exactly on
        the labeled rows."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt = gen.generate(X.copy(), target_column=0, flip_rate=1.0)
        labels = gen.get_noise_labels()
        assert labels.dtype == bool and labels.all()
        # target column changed everywhere, stays on-support
        assert np.all(X[:, 0] != Xt[:, 0])
        assert set(np.unique(Xt[:, 0])) <= set(np.unique(X[:, 0]))
        # descendants recomputed with fresh noise (statistically similar,
        # not bit-identical)
        assert np.std(Xt[:, 1] - X[:, 1]) > 0
        assert np.std(Xt[:, 2] - X[:, 2]) > 0

    def test_generate__nondescendants_and_ancestors_untouched(self, chain_data,
                                                              make_gcm_dgp):
        """Only the target column and its descendants change; the target's
        ancestors (none for a root target) and unrelated columns keep their
        values on non-target rows."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt = gen.generate(X.copy(), target_column=1, flip_rate=1.0)
        # column X (ancestor of Y) untouched
        np.testing.assert_array_equal(Xt[:, 0], X[:, 0])
        # target column Y changed everywhere
        assert np.all(X[:, 1] != Xt[:, 1])

    def test_generate__partial_rate(self, chain_data, make_gcm_dgp):
        """flip_rate < 1 leaves some rows bit-identical; only selected rows
        (and their descendants) change."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt = gen.generate(X.copy(), target_column=0, flip_rate=0.3)
        labels = gen.get_noise_labels()
        assert labels.dtype == bool
        assert 0.1 < labels.mean() < 0.6
        # unselected rows are bit-identical to the input
        np.testing.assert_array_equal(Xt[~labels], X[~labels])

    def test_generate__flip_rate_zero_is_noop(self, chain_data, make_gcm_dgp):
        """flip_rate=0 changes nothing."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt = gen.generate(X.copy(), target_column=0, flip_rate=0.0)
        np.testing.assert_array_equal(Xt, X)
        assert not gen.get_noise_labels().any()

    def test_generate__deterministic_with_seed(self, chain_data, make_gcm_dgp):
        """Same seed twice -> bit-identical output."""
        X, graph, column_mapping = chain_data
        gen1 = CausalLabelNoiseGenerator(random_generator=default_rng(42))
        gen1.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt1 = gen1.generate(X.copy(), target_column=0, flip_rate=0.5)
        gen2 = CausalLabelNoiseGenerator(random_generator=default_rng(42))
        gen2.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xt2 = gen2.generate(X.copy(), target_column=0, flip_rate=0.5)
        np.testing.assert_array_equal(Xt1, Xt2)

    def test_generate__validation_errors(self, chain_data, make_gcm_dgp):
        """Invalid target_column/flip_rate/structure raise."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(RuntimeError, match="no structure"):
            gen.generate(X, target_column=0, flip_rate=0.1)
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        with pytest.raises(ValueError, match="target_column"):
            gen.generate(X, target_column="X", flip_rate=0.1)
        with pytest.raises(ValueError, match="target_column"):
            gen.generate(X, target_column=99, flip_rate=0.1)
        with pytest.raises(ValueError, match="flip_rate"):
            gen.generate(X, target_column=0, flip_rate=1.5)

    def test_generate__single_class_column_raises(self, chain_data, make_gcm_dgp):
        """A single-valued target column has no other class to flip to."""
        X, graph, column_mapping = chain_data
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        gen.use_dgp(make_gcm_dgp(graph, column_mapping).fit(X))
        Xn = X.copy()
        Xn[:, 0] = 1.0
        with pytest.raises(ValueError, match="single class value"):
            gen.generate(Xn, target_column=0, flip_rate=0.5)

    def test_generate__labels_before_generate_raise(self):
        """Labels accessor raises before generate()."""
        gen = CausalLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(RuntimeError, match="generate"):
            gen.get_noise_labels()
