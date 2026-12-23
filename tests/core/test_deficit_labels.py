import numpy as np
from numpy.random import default_rng
import pytest
from scipy.stats import laplace

from badgers.core.base import GeneratorMixin
from badgers.generators.tabular_data.drift.drift import RandomShiftGenerator
from badgers.generators.tabular_data.imbalance.imbalance import UndersamplingGenerator
from badgers.generators.tabular_data.missingness.missingness import (
    MissingCompletelyAtRandom,
)
from badgers.generators.tabular_data.noise.noise import AdditiveNoiseGenerator
from badgers.generators.tabular_data.outliers.sampling import OutlierSamplingGenerator


def test_get_deficit_labels__outliers_family():
    from badgers.core.selectors import CountSelector

    gen = OutlierSamplingGenerator(random_generator=default_rng(0))
    X = np.zeros((10, 2))
    selector = CountSelector(count=3, columns=[0, 1], rng=default_rng(0))
    Xt = gen.generate(X, selector=selector)
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_outliers_labels())
    assert labels.dtype == bool and labels.sum() == 3
    assert len(labels) == len(Xt)


def test_get_deficit_labels__noise_family():
    gen = AdditiveNoiseGenerator(random_generator=default_rng(0))
    X = np.zeros((20, 2))
    gen.generate(X, distribution=laplace(scale=1))
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_noise_labels())
    assert labels.dtype == bool and labels.shape == (20,)


def test_get_deficit_labels__label_noise_reports_through_noise_family():
    """Label-noise rows are reported through the noise family's getter."""
    from badgers.generators.tabular_data.noise import SymmetricLabelNoiseGenerator

    gen = SymmetricLabelNoiseGenerator(random_generator=default_rng(0))
    X = np.zeros((20, 3))
    X[:, 2] = np.repeat(np.arange(5).astype(float), 4)
    Xt = gen.generate(X.copy(), target_column=2, flip_rate=1.0)
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_noise_labels())
    np.testing.assert_array_equal(labels, X[:, 2] != Xt[:, 2])
    assert labels.dtype == bool and labels.shape == (20,)


def test_get_deficit_labels__drift_family():
    gen = RandomShiftGenerator(random_generator=default_rng(0))
    X = np.zeros((15, 2))
    gen.generate(X)
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_drift_labels())
    assert labels.dtype == bool and labels.shape == (15,)


def test_get_deficit_labels__imbalance_family():
    gen = UndersamplingGenerator(random_generator=default_rng(0))
    X = np.zeros((20, 2))
    X[:, -1] = np.repeat([0, 1], 10)
    gen.generate(X)
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_imbalance_labels())
    assert labels.dtype == bool and labels.shape == (20,)


def test_get_deficit_labels__missingness_family():
    gen = MissingCompletelyAtRandom(random_generator=default_rng(0))
    X = np.ones((10, 2))
    gen.generate(X, percentage_missing=0.2)
    labels = gen.get_deficit_labels()
    np.testing.assert_array_equal(labels, gen.get_missing_labels())
    assert labels.dtype == bool
    assert labels.shape == (10, 2)
    assert labels.sum() == 4
    # the labeled cells are exactly the cells that became NaN
    assert np.isnan(X[labels]).all()


def test_get_deficit_labels__raises_before_generate():
    gen = OutlierSamplingGenerator(random_generator=default_rng(0))
    with pytest.raises(RuntimeError):
        gen.get_deficit_labels()


def test_get_deficit_labels__raises_for_family_without_labels():
    class Bare(GeneratorMixin):
        def generate(self, X, **params):
            return X

    with pytest.raises(RuntimeError, match="does not record deficit labels"):
        Bare().get_deficit_labels()
