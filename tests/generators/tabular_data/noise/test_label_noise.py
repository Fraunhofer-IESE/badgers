"""Unit tests for the label-noise generators (TC-GEN-TAB-UNIT-08)."""
import numpy as np
import pytest
from numpy.random import default_rng

from badgers.core.selectors import ClassSelector
from badgers.generators.tabular_data.noise import (
    ClassConditionalLabelNoiseGenerator,
    SymmetricLabelNoiseGenerator,
)

def _target_col(Xc):
    """The supervised target column is the LAST column of the fixture."""
    return Xc.shape[1] - 1


def _features_unchanged(Xc, Xt):
    return np.array_equal(Xc[:, :-1], Xt[:, :-1])


class TestSymmetricLabelNoiseGenerator:
    """TC-GEN-TAB-UNIT-08 — symmetric flips via SymmetricLabelNoiseGenerator."""

    def test_symmetric_label_noise__preserves_shape_and_features(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: shape and every feature column are unchanged."""
        Xc = np.asarray(tabular_data_labeled)
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=0.5)
        assert Xt.shape == Xc.shape
        assert _features_unchanged(Xc, Xt)

    def test_symmetric_label_noise__flip_rate_zero_leaves_data_unchanged(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: flip_rate=0 flips nothing."""
        Xc = np.asarray(tabular_data_labeled)
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=0.0)
        assert np.array_equal(Xc, Xt)
        assert not generator.get_noise_labels().any()

    def test_symmetric_label_noise__flip_rate_one_flips_every_row_to_other_class(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: flip_rate=1 flips every row; the destination is
        always a DIFFERENT class value; all flipped rows are labeled."""
        Xc = np.asarray(tabular_data_labeled)
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=1.0)
        assert np.all(Xc[:, _target_col(Xc)] != Xt[:, _target_col(Xc)])
        assert np.all(set(np.unique(Xt[:, _target_col(Xc)])) <= set(np.unique(Xc[:, _target_col(Xc)])))
        labels = generator.get_noise_labels()
        assert labels.dtype == bool and labels.shape == (len(Xc),) and labels.all()

    def test_symmetric_label_noise__statistical_rate(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: the flipped share matches flip_rate within
        sampling tolerance on a larger sample."""
        n = 10_000
        classes = np.repeat(np.arange(5), n // 5).astype(float)
        X = np.column_stack([np.zeros(n), classes])
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(X.copy(), target_column=1, flip_rate=0.3)
        share = np.mean(X[:, 1] != Xt[:, 1])
        assert abs(share - 0.3) < 0.02

    def test_symmetric_label_noise__selector_restricts_candidates(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: an explicit selector restricts the candidate
        rows; only selected rows are flipped even at flip_rate=1."""
        Xc = np.asarray(tabular_data_labeled)
        classes = np.unique(Xc[:, _target_col(Xc)])
        selector = ClassSelector(
            columns=(_target_col(Xc),), class_column=_target_col(Xc),
            proportions={classes[0]: 1.0}, rng=default_rng(0),
        )
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=1.0,
                                selector=selector)
        flipped = Xc[:, _target_col(Xc)] != Xt[:, _target_col(Xc)]
        assert flipped.sum() > 0
        assert np.all(Xc[flipped, _target_col(Xc)] == classes[0])

    def test_symmetric_label_noise__deterministic_with_seed(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: same seed twice -> bit-identical output."""
        Xc = np.asarray(tabular_data_labeled)
        g1 = SymmetricLabelNoiseGenerator(random_generator=default_rng(42))
        g2 = SymmetricLabelNoiseGenerator(random_generator=default_rng(42))
        Xt1 = g1.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=0.4)
        Xt2 = g2.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=0.4)
        assert np.array_equal(Xt1, Xt2)

    def test_symmetric_label_noise__invalid_params_raise(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: non-int/out-of-range target_column and
        out-of-range flip_rate raise before transformation."""
        Xc = np.asarray(tabular_data_labeled)
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(ValueError, match="target_column"):
            generator.generate(Xc.copy(), target_column="y", flip_rate=0.2)
        with pytest.raises(ValueError, match="target_column"):
            generator.generate(Xc.copy(), target_column=Xc.shape[1], flip_rate=0.2)
        with pytest.raises(ValueError, match="flip_rate"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=1.5)
        with pytest.raises(ValueError, match="flip_rate"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rate=-0.1)

    def test_symmetric_label_noise__single_class_column_raises(self):
        """TC-GEN-TAB-UNIT-08: a single-class target column has no other
        class to flip to and raises."""
        X = np.zeros((10, 3))
        X[:, 2] = 1.0
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(ValueError, match="single class value"):
            generator.generate(X, target_column=2, flip_rate=0.5)

    def test_symmetric_label_noise__labels_before_generate_raise(self):
        """TC-GEN-TAB-UNIT-08: labels before generate() raise RuntimeError."""
        generator = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(RuntimeError, match="generate"):
            generator.get_noise_labels()
        with pytest.raises(RuntimeError, match="labels available"):
            generator.get_deficit_labels()


class TestClassConditionalLabelNoiseGenerator:
    """TC-GEN-TAB-UNIT-08 — class-conditional flips via
    ClassConditionalLabelNoiseGenerator."""

    def test_class_conditional_label_noise__per_class_rates(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: each listed class flips at its own rate
        (statistically); destinations are other class values."""
        n_per_class = 4_000
        classes = np.repeat(np.arange(5), n_per_class).astype(float)
        X = np.column_stack([np.zeros(len(classes)), classes])
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        flip_rates = {0: 0.4, 1: 0.1}
        Xt = generator.generate(X.copy(), target_column=1, flip_rates=flip_rates)
        flipped = X[:, 1] != Xt[:, 1]
        for c, rate in flip_rates.items():
            share = flipped[classes == c].mean()
            assert abs(share - rate) < 0.02, (c, share, rate)
        # destinations differ from the original class
        assert np.all(X[flipped, 1] != Xt[flipped, 1])
        assert _features_unchanged(X, Xt)

    def test_class_conditional_label_noise__unlisted_classes_untouched(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: classes without a flip_rates entry are never
        flipped."""
        Xc = np.asarray(tabular_data_labeled)
        classes = np.unique(Xc[:, _target_col(Xc)])
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc),
                                flip_rates={classes[0]: 1.0})
        flipped = Xc[:, _target_col(Xc)] != Xt[:, _target_col(Xc)]
        assert flipped.sum() > 0
        assert np.all(Xc[flipped, _target_col(Xc)] == classes[0])

    def test_class_conditional_label_noise__labels_match_flipped_rows(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: the noise labels mark exactly the flipped
        rows and the uniform accessor returns them."""
        Xc = np.asarray(tabular_data_labeled)
        classes = np.unique(Xc[:, _target_col(Xc)])
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc),
                                flip_rates={c: 0.8 for c in classes})
        labels = generator.get_deficit_labels()
        flipped = Xc[:, _target_col(Xc)] != Xt[:, _target_col(Xc)]
        assert np.array_equal(labels, flipped) and flipped.sum() > 0

    def test_class_conditional_label_noise__int_keys_float_column(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: plain-int dict keys work for a float-encoded
        target column (dtype normalization)."""
        Xc = np.asarray(tabular_data_labeled)
        classes = np.unique(Xc[:, _target_col(Xc)])
        assert Xc[:, _target_col(Xc)].dtype == float
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc),
                                flip_rates={int(c): 1.0 for c in classes})
        assert np.all(Xc[:, _target_col(Xc)] != Xt[:, _target_col(Xc)])

    def test_class_conditional_label_noise__unknown_class_key_raises(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: an entry for a class value absent from the
        target column raises (typo protection, via ClassBernoulliSelector)."""
        Xc = np.asarray(tabular_data_labeled)
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(ValueError, match="not found in column"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc),
                               flip_rates={999: 0.5})

    def test_class_conditional_label_noise__invalid_rates_raise(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: rates outside [0, 1] and non-dict flip_rates
        raise before transformation (via ClassBernoulliSelector)."""
        Xc = np.asarray(tabular_data_labeled)
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(ValueError, match="rates must be a dict"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rates=0.5)
        with pytest.raises(ValueError, match="rates"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc),
                               flip_rates={0: -0.1})
        with pytest.raises(ValueError, match="rates"):
            generator.generate(Xc.copy(), target_column=_target_col(Xc),
                               flip_rates={0: 1.5})

    def test_class_conditional_label_noise__empty_rates_noop(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: an empty flip_rates dict flips nothing."""
        Xc = np.asarray(tabular_data_labeled)
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        Xt = generator.generate(Xc.copy(), target_column=_target_col(Xc), flip_rates={})
        assert np.array_equal(Xc, Xt)

    def test_class_conditional_label_noise__invalid_target_column_and_determinism(self, tabular_data_labeled):
        """TC-GEN-TAB-UNIT-08: non-int/out-of-range target_column raises;
        same seed twice -> bit-identical output."""
        Xc = np.asarray(tabular_data_labeled)
        generator = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0))
        with pytest.raises(ValueError, match="target_column"):
            generator.generate(Xc.copy(), target_column=99, flip_rates={0: 0.5})
        g1 = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(7))
        g2 = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(7))
        rates = {c: 0.5 for c in np.unique(Xc[:, _target_col(Xc)])}
        Xt1 = g1.generate(Xc.copy(), target_column=_target_col(Xc), flip_rates=rates)
        Xt2 = g2.generate(Xc.copy(), target_column=_target_col(Xc), flip_rates=rates)
        assert np.array_equal(Xt1, Xt2)


