"""Tests for the Selector protocol and the selector presets.

The selector API is INDEX-ONLY: columns, reference and class columns are
int positions into the array passed at call time; the presets return
``dict[int, spec]`` keyed by those positions. Variable-name and
``column_mapping`` based construction does not exist at the selector
layer.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.random import default_rng

from badgers.core.selectors import (
    Selector,
    AlwaysSelector,
    BernoulliSelector,
    CountSelector,
    ClassCountSelector,
    ExactCountSelector,
    TopQuantileSelector,
    ClassSelector,
    ClassBernoulliSelector,
    ProportionalSelector,
)
from badgers.core.selectors.base import (
    _check_spec,
    _resolve_targets,
    _validate_columns,
    get_selected_fields,
    resolve_class_column,
)


def _X(n=10, d=2):
    return np.arange(n * d, dtype=float).reshape(n, d)


class TestSelectorProtocol:
    def test_bernoulli_satisfies_protocol(self):
        selector = BernoulliSelector(
            0, rate=0.3, rng=np.random.default_rng(0)
        )
        assert isinstance(selector, Selector)

    def test_plain_function_satisfies_protocol(self):
        def selector(X):
            return {0: np.ones(len(X), dtype=bool)}

        assert isinstance(selector, Selector)

    def test_non_callable_does_not_satisfy_protocol(self):
        assert not isinstance(object(), Selector)


# The remaining classes test the concrete presets on the index-only
# API: construction binds int column positions (the selector's scope
# and, for value-driven rules, the column(s) it reads) and nothing
# is swept on the call; ``targets`` at call time must stay inside the
# scope. Value-free presets are exercised in TestValueFree and
# value-driven presets in TestValueDriven; the classes below pin the
# full per-preset behavior on the same API.


class TestBernoulliSelector:
    def test_returns_dict_keyed_by_column_position(self):
        selector = BernoulliSelector(1, rate=0.3, rng=np.random.default_rng(0))
        X = _X()
        masks = selector(X)
        assert set(masks) == {1}
        (mask,) = masks.values()
        assert mask.shape == (X.shape[0],)
        assert mask.dtype == bool

    def test_accepts_sequence_of_positions(self):
        selector = BernoulliSelector(
            [0, 1], rate=0.5, rng=np.random.default_rng(0)
        )
        masks = selector(_X(50))
        assert set(masks) == {0, 1}
        for mask in masks.values():
            assert mask.shape == (50,)
            assert mask.dtype == bool

    def test_columns_are_drawn_independently(self):
        selector = BernoulliSelector(
            [0, 1], rate=0.5, rng=np.random.default_rng(0)
        )
        masks = selector(_X(200))
        assert not np.array_equal(masks[0], masks[1])

    def test_single_int_is_normalized_to_tuple(self):
        selector = BernoulliSelector(0, rate=0.3, rng=np.random.default_rng(0))
        assert selector.columns == (0,)

    def test_duplicate_columns_raise(self):
        with pytest.raises(ValueError, match="unique"):
            BernoulliSelector([0, 0], rate=0.3, rng=np.random.default_rng(0))

    def test_empty_columns_raise(self):
        with pytest.raises(ValueError, match="empty"):
            BernoulliSelector([], rate=0.3, rng=np.random.default_rng(0))

    def test_negative_position_raises(self):
        with pytest.raises(ValueError, match=">= 0"):
            BernoulliSelector([-1], rate=0.3, rng=np.random.default_rng(0))

    def test_non_int_position_raises(self):
        with pytest.raises(ValueError, match="must be ints"):
            BernoulliSelector(["a"], rate=0.3, rng=np.random.default_rng(0))

    def test_rate_zero_all_false(self):
        selector = BernoulliSelector(
            0, rate=0.0, rng=np.random.default_rng(0)
        )
        (mask,) = selector(_X()).values()
        assert not mask.any()

    def test_rate_one_all_true(self):
        selector = BernoulliSelector(
            0, rate=1.0, rng=np.random.default_rng(0)
        )
        (mask,) = selector(_X()).values()
        assert mask.all()

    def test_rate_fraction(self):
        selector = BernoulliSelector(
            0, rate=0.5, rng=np.random.default_rng(0)
        )
        (mask,) = selector(_X(2000)).values()
        assert 0.45 < mask.mean() < 0.55

    def test_rate_stored_on_object(self):
        # rate is a constructor argument: intensity is part of the selector
        selector = BernoulliSelector(0, rate=0.25)
        assert selector.rate == 0.25

    def test_missing_rng_raises_on_call(self):
        selector = BernoulliSelector(0, rate=0.3)
        with pytest.raises(ValueError, match="random generator"):
            selector(_X())

    def test_rate_validation_at_construction(self):
        with pytest.raises(ValueError, match="rate"):
            BernoulliSelector(0, rate=-0.1, rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="rate"):
            BernoulliSelector(0, rate=1.5, rng=np.random.default_rng(0))

    def test_out_of_range_targets_raise(self):
        selector = BernoulliSelector(0, rate=0.3, rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="out of range"):
            selector(_X(4, 2), targets=[2])
        with pytest.raises(ValueError, match="outside the selector"):
            selector(_X(4, 2), targets=[1])

    def test_reproducible_for_same_seed(self):
        s1 = BernoulliSelector(0, rate=0.3, rng=np.random.default_rng(5))
        s2 = BernoulliSelector(0, rate=0.3, rng=np.random.default_rng(5))
        m1 = s1(_X())
        m2 = s2(_X())
        assert np.array_equal(m1[0], m2[0])

    def test_repr_is_informative(self):
        selector = BernoulliSelector(3, rate=0.3)
        text = repr(selector)
        assert "BernoulliSelector" in text
        assert "(3,)" in text


class TestExactCountSelector:
    def _selector(self, **kw):
        kw.setdefault("rate", 0.3)
        kw.setdefault("rng", np.random.default_rng(0))
        return ExactCountSelector(0, **kw)

    def test_satisfies_protocol_and_exact_count(self):
        selector = self._selector()
        assert isinstance(selector, Selector)
        X = _X(50)
        (mask,) = selector(X).values()
        assert mask.shape == (50,)
        assert mask.dtype == bool
        assert mask.sum() == int(0.3 * 50)

    def test_accepts_list_of_positions_independent_masks(self):
        selector = ExactCountSelector([0, 1], rate=0.3,
                                      rng=np.random.default_rng(0))
        masks = selector(_X(30))
        assert set(masks) == {0, 1}
        # counts match but selections are independent
        assert masks[0].sum() == masks[1].sum() == int(0.3 * 30)
        assert not np.array_equal(masks[0], masks[1])

    def test_weights_callable_receives_X(self):
        seen = {}

        def weights(X):
            seen["X"] = X
            return np.full((X.shape[0], 1), 1.0 / X.shape[0])

        selector = ExactCountSelector(0, rate=0.2, weights=weights,
                                      rng=np.random.default_rng(0))
        X = _X()
        (mask,) = selector(X).values()
        assert seen["X"] is X and mask.sum() == 2

    def test_weights_skew_toward_high_p(self):
        p = np.zeros((10, 1))
        p[:2, 0] = 0.5  # mass only on first two rows
        selector = ExactCountSelector(0, rate=0.2, weights=p,
                                      rng=np.random.default_rng(0))
        (mask,) = selector(_X()).values()
        assert mask.sum() == 2 and set(np.where(mask)[0]) <= {0, 1}

    def test_weights_2d_shape_mismatch_raises_on_call(self):
        selector = ExactCountSelector([0, 1], rate=0.3,
                                      weights=np.ones((10, 1)),
                                      rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="weights"):
            selector(_X())

    def test_weights_negative_raises_on_call(self):
        selector = ExactCountSelector(0, rate=0.3,
                                      weights=np.full((10, 1), -0.5),
                                      rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="weights"):
            selector(_X())

    def test_rate_one_selects_all_rows(self):
        selector = ExactCountSelector(0, rate=1.0,
                                      rng=np.random.default_rng(0))
        (mask,) = selector(_X()).values()
        assert mask.all()

    def test_missing_rng_raises_on_call(self):
        with pytest.raises(ValueError, match="random generator"):
            ExactCountSelector(0, rate=0.3)(_X())

    def test_rate_validation_at_construction(self):
        with pytest.raises(ValueError, match="rate"):
            ExactCountSelector(0, rate=-0.1, rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="rate"):
            ExactCountSelector(0, rate=1.5, rng=np.random.default_rng(0))

    def test_columns_validation_at_construction(self):
        with pytest.raises(ValueError, match="empty"):
            ExactCountSelector([], rate=0.3)

    def test_reproducible_for_same_seed(self):
        s1 = ExactCountSelector(0, rate=0.3, rng=np.random.default_rng(5))
        s2 = ExactCountSelector(0, rate=0.3, rng=np.random.default_rng(5))
        m1 = s1(_X())
        m2 = s2(_X())
        assert np.array_equal(m1[0], m2[0])

    def test_repr_is_informative(self):
        text = repr(ExactCountSelector(3, rate=0.3))
        assert "ExactCountSelector" in text and "(3,)" in text


class TestCountSelector:
    def test_exact_count_shared_mask(self):
        X = _X(10, 2)
        masks = CountSelector([0, 1], count=4, rng=default_rng(0))(X)
        assert set(masks) == {0, 1}
        m0, m1 = masks[0], masks[1]
        assert m0.dtype == bool
        assert m0.sum() == 4
        np.testing.assert_array_equal(m0, m1)  # one shared row mask

    def test_rows_are_distinct(self):
        masks = CountSelector(0, count=5, rng=default_rng(1))(_X(10, 1))
        assert masks[0].sum() == 5  # without replacement

    def test_count_equal_to_rows_is_a_permutation(self):
        masks = CountSelector([0], count=10, rng=default_rng(0))(_X(10, 1))
        assert masks[0].all()

    def test_count_zero_all_false(self):
        masks = CountSelector([0, 1], count=0, rng=default_rng(0))(_X(10, 2))
        assert not masks[0].any()
        assert not masks[1].any()

    def test_count_exceeding_rows_raises(self):
        with pytest.raises(ValueError, match="exceeds the number of rows"):
            CountSelector([0], count=11, rng=default_rng(0))(_X(10, 1))

    def test_negative_count_raises(self):
        with pytest.raises(ValueError, match="count must be >= 0"):
            CountSelector([0], count=-1, rng=default_rng(0))

    def test_non_int_count_raises(self):
        with pytest.raises(ValueError, match="count must be an int"):
            CountSelector([0], count=2.5, rng=default_rng(0))
        with pytest.raises(ValueError, match="count must be an int"):
            CountSelector([0], count=True, rng=default_rng(0))

    def test_missing_rng_raises(self):
        with pytest.raises(ValueError, match="no random generator bound"):
            CountSelector([0], count=3)(_X(10, 1))

    def test_same_seed_same_mask(self):
        m1 = CountSelector([0], count=4, rng=default_rng(7))(_X(10, 1))[0]
        m2 = CountSelector([0], count=4, rng=default_rng(7))(_X(10, 1))[0]
        np.testing.assert_array_equal(m1, m2)

    def test_call_time_targets_subset(self):
        X = _X(10, 2)
        masks = CountSelector([0, 1], count=3, rng=default_rng(0))(X, targets=[1])
        assert set(masks) == {1}
        assert masks[1].sum() == 3

    def test_satisfies_protocol(self):
        assert isinstance(
            CountSelector([0], count=3, rng=default_rng(0)), Selector)


class TestTopQuantileSelector:
    """Selects rows where the reference value is >= its quantile.

    ``threshold = np.quantile(X[:, reference], quantile)``; a row is selected when
    the reference value is ``>= threshold`` and the same mask is returned
    under every target column. ``reference=None`` = self mode (the column's
    own threshold).
    """

    def test_satisfies_protocol(self):
        selector = TopQuantileSelector(0, column=0, quantile=0.75)
        assert isinstance(selector, Selector)

    def test_selects_rows_above_explicit_quantile(self):
        # quantile=0.75 -> keep everything above Q3
        selector = TopQuantileSelector(0, column=0, quantile=0.75)
        X = _X(10, 3)  # col 0 == 0, 3, ..., 27
        (mask,) = selector(X).values()
        thr = np.quantile(X[:, 0], 0.75)
        np.testing.assert_array_equal(mask, X[:, 0] >= thr)
        assert mask.sum() >= 1  # at least the maximum selects

    def test_returns_dict_keyed_by_position(self):
        selector = TopQuantileSelector([0, 1], column=0, quantile=0.8)
        masks = selector(_X(10, 3))
        assert set(masks) == {0, 1}
        for mask in masks.values():
            assert mask.dtype == bool and mask.shape == (10,)

    def test_self_mode_masks_differ_per_column_only_when_data_differ(self):
        # Self mode compares each target column against ITS OWN threshold:
        # reversed column data then select different rows. In self mode the
        # mask itself is always built from column 0 (the read column), so
        # this only holds when the READ column differs between calls --
        # expressed here by two selectors bound to different read columns.
        X = _X(10, 3)
        X[:, 1] = X[::-1, 0]
        sel_a = TopQuantileSelector([0], column=0, quantile=0.7)
        sel_b = TopQuantileSelector([1], column=1, quantile=0.7)
        assert not np.array_equal(sel_a(X)[0], sel_b(X)[1])

    def test_one_read_column_broadcasts_same_mask_to_every_target(self):
        # One bound read column: the mask compares THAT column's values
        # against its own threshold and is shared by all targets.
        selector = TopQuantileSelector(
            [1, 2], column=0, quantile=0.8
        )
        X = _X(10, 3)
        masks = selector(X)
        thr = np.quantile(X[:, 0], 0.8)
        expected = X[:, 0] >= thr
        np.testing.assert_array_equal(masks[1], expected)
        np.testing.assert_array_equal(masks[2], expected)
        assert masks[1] is masks[2]

    def test_reference_mode_read_column_broadcast(self):
        # reference=1: the mask compares the REFERENCE column's values against
        # its own threshold (read column 0 is then only a slot holder).
        selector = TopQuantileSelector(
            [1, 2], column=0, quantile=0.8, reference=1
        )
        X = _X(10, 3)
        masks = selector(X)
        thr = np.quantile(X[:, 1], 0.8)
        expected = X[:, 1] >= thr
        np.testing.assert_array_equal(masks[1], expected)
        np.testing.assert_array_equal(masks[2], expected)
        assert masks[1] is masks[2]

    def test_deterministic_no_rng(self):
        # Quantile rules involve no randomness: two calls agree, and the
        # constructor needs no rng.
        selector = TopQuantileSelector(0, column=0, quantile=0.8)
        X = _X(10, 3)
        m1 = selector(X)[0]
        m2 = selector(X)[0]
        assert np.array_equal(m1, m2)

    def test_quantile_one_selects_only_max_rows(self):
        # threshold = column max; rows equal to the max are still selected (>=)
        selector = TopQuantileSelector(0, column=0, quantile=1.0)
        X = _X(10, 3)
        (mask,) = selector(X).values()
        assert mask.sum() == int((X[:, 0] == X[:, 0].max()).sum())

    def test_quantile_zero_selects_all_rows(self):
        selector = TopQuantileSelector(0, column=0, quantile=0.0)
        (mask,) = selector(_X(10, 3)).values()
        assert mask.all()

    def test_non_int_read_column_raises_at_construction(self):
        with pytest.raises(ValueError, match="column must be an int"):
            TopQuantileSelector(0, column="zzz", quantile=0.8)

    def test_quantile_validation_at_construction(self):
        with pytest.raises(ValueError, match="quantile"):
            TopQuantileSelector(0, column=0, quantile=-0.1)
        with pytest.raises(ValueError, match="quantile"):
            TopQuantileSelector(0, column=0, quantile=1.5)

    def test_columns_validation_at_construction(self):
        with pytest.raises(ValueError, match="empty"):
            TopQuantileSelector([], column=0, quantile=0.8)

    def test_repr_is_informative(self):
        text = repr(TopQuantileSelector(0, column=0, quantile=0.8, reference=2))
        assert "TopQuantileSelector" in text
        assert "(0,)" in text and "reference=2" in text


class TestAlwaysSelector:
    def test_satisfies_protocol(self):
        assert isinstance(AlwaysSelector(0), Selector)

    def test_uniform_spec_one_for_all_targets(self):
        selector = AlwaysSelector([0, 1])
        out = selector(_X(7))
        assert set(out) == {0, 1}
        for spec in out.values():
            assert spec == 1.0

    def test_no_intensity_kwarg(self):
        # the trivial rule has nothing to sweep
        selector = AlwaysSelector(0)
        assert selector(_X(5))[0] == 1.0

    def test_empty_columns_raise(self):
        with pytest.raises(ValueError, match="empty"):
            AlwaysSelector([])

    def test_out_of_scope_targets_raise(self):
        with pytest.raises(ValueError, match="outside the selector"):
            AlwaysSelector(0)(_X(4, 2), targets=[1])

    def test_repr_is_informative(self):
        text = repr(AlwaysSelector(2))
        assert "AlwaysSelector" in text and "(2,)" in text


class TestClassSelector:
    """ClassSelector: per-class fixed-count sampling on a discrete column."""

    def _X_classes(self, n_per_class=10):
        X = _X(2 * n_per_class)
        X[:, 1] = np.repeat([0, 1], n_per_class)
        return X

    def test_satisfies_protocol(self):
        selector = ClassSelector(
            0, class_column=1, proportions={0: 0.5},
            rng=np.random.default_rng(0),
        )
        assert isinstance(selector, Selector)

    def test_exact_counts_per_class(self):
        X = self._X_classes(10)
        selector = ClassSelector(
            0, class_column=1, proportions={0: 0.5, 1: 0.25},
            rng=np.random.default_rng(0),
        )
        mask = selector(X)[0]
        assert mask.shape == (20,)
        assert mask.dtype == bool
        # proportions are shares of the TOTAL row count (20 rows)
        assert mask.sum() == 10 + 5
        assert mask[X[:, 1] == 0].sum() == 10
        assert mask[X[:, 1] == 1].sum() == 5

    def test_classes_absent_from_proportions_are_kept(self):
        X = self._X_classes(10)
        selector = ClassSelector(
            0, class_column=1, proportions={1: 0.25},
            rng=np.random.default_rng(0),
        )
        mask = selector(X)[0]
        assert mask[X[:, 1] == 0].sum() == 0
        assert mask[X[:, 1] == 1].sum() == min(int(0.25 * 20), 10)

    def test_share_clipped_to_class_size(self):
        X = self._X_classes(10)
        selector = ClassSelector(
            0, class_column=1, proportions={0: 1.0},
            rng=np.random.default_rng(0),
        )
        mask = selector(X)[0]
        # int(1.0 * 20) = 20 wanted, but class 0 only has 10 rows
        assert mask.sum() == 10
        assert mask[X[:, 1] == 0].all()

    def test_unknown_class_value_raises(self):
        X = self._X_classes(10)
        selector = ClassSelector(
            0, class_column=1, proportions={7: 0.5},
            rng=np.random.default_rng(0),
        )
        with pytest.raises(ValueError, match="not found in column"):
            selector(X)

    def test_proportions_out_of_range_raise(self):
        with pytest.raises(ValueError, match="proportions"):
            ClassSelector(0, class_column=1, proportions={0: 1.5},
                          rng=np.random.default_rng(0))

    def test_class_column_is_read_from_X(self):
        X = _X(10)
        X[:, 1] = np.repeat([0, 1], 5)
        selector = ClassSelector(0, class_column=1, proportions={0: 0.4},
                                 rng=np.random.default_rng(0))
        mask = selector(X)[0]
        assert mask.sum() == min(int(0.4 * 10), 5) == 4
        assert mask[X[:, 1] == 0].sum() == 4
        assert mask[X[:, 1] == 1].sum() == 0

    def test_calling_without_rng_raises(self):
        selector = ClassSelector(0, class_column=1, proportions={0: 0.5})
        with pytest.raises(ValueError, match="random generator"):
            selector(self._X_classes(10))

    def test_non_int_class_column_raises(self):
        with pytest.raises(ValueError, match="class_column must be an int"):
            ClassSelector(0, class_column="y", proportions={0: 0.5})

    def test_repr_is_informative(self):
        selector = ClassSelector(0, class_column=1, proportions={0: 0.5})
        text = repr(selector)
        assert "ClassSelector" in text and "class_column=1" in text


class TestClassCountSelector:
    def _Xy(self):
        X = _X(10, 3)
        X[:, 2] = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=float)
        return X

    def test_exact_per_class_counts_shared_mask(self):
        X = self._Xy()
        selector = ClassCountSelector([0, 1], class_column=2,
                                      counts={0: 2, 1: 1}, rng=default_rng(0))
        masks = selector(X)
        mask = masks[0]
        assert mask.dtype == bool
        assert mask.sum() == 3
        assert mask[X[:, 2] == 0].sum() == 2
        assert mask[X[:, 2] == 1].sum() == 1
        np.testing.assert_array_equal(masks[0], masks[1])

    def test_absent_class_selects_nothing(self):
        X = self._Xy()
        masks = ClassCountSelector([0], class_column=2, counts={0: 1},
                                   rng=default_rng(0))(X)
        assert masks[0][X[:, 2] != 0].sum() == 0
        assert masks[0].sum() == 1

    def test_zero_count_selects_nothing(self):
        X = self._Xy()
        masks = ClassCountSelector([0], class_column=2, counts={0: 0, 1: 2},
                                   rng=default_rng(0))(X)
        assert masks[0].sum() == 2
        assert masks[0][X[:, 2] == 0].sum() == 0

    def test_unknown_class_raises(self):
        X = self._Xy()
        with pytest.raises(ValueError, match="not found in column"):
            ClassCountSelector([0], class_column=2, counts={7: 1},
                               rng=default_rng(0))(X)

    def test_count_exceeding_class_size_raises(self):
        X = self._Xy()  # class 0 has 4 rows
        with pytest.raises(ValueError, match="exceeds the number of rows of class"):
            ClassCountSelector([0], class_column=2, counts={0: 5},
                               rng=default_rng(0))(X)

    def test_negative_count_raises(self):
        with pytest.raises(ValueError, match="counts"):
            ClassCountSelector([0], class_column=2, counts={0: -1},
                               rng=default_rng(0))

    def test_missing_rng_raises(self):
        with pytest.raises(ValueError, match="no random generator bound"):
            ClassCountSelector([0], class_column=2, counts={0: 1})(self._Xy())

    def test_call_time_targets_subset(self):
        X = self._Xy()
        masks = ClassCountSelector([0, 1], class_column=2, counts={0: 1},
                                   rng=default_rng(0))(X, targets=[1])
        assert set(masks) == {1}
        assert masks[1].sum() == 1

    def test_satisfies_protocol(self):
        assert isinstance(
            ClassCountSelector([0], class_column=2, counts={0: 1},
                               rng=default_rng(0)), Selector)


class TestClassBernoulliSelector:
    """ClassBernoulliSelector: per-class i.i.d. Bernoulli rates."""

    def _X_classes(self, n_per_class=100):
        X = _X(2 * n_per_class)
        X[:, 1] = np.repeat([0, 1], n_per_class).astype(float)
        return X

    def test_satisfies_protocol(self):
        selector = ClassBernoulliSelector(
            0, class_column=1, rates={0: 0.5}, rng=np.random.default_rng(0))
        assert isinstance(selector, Selector)

    def test_per_class_iid_rates(self):
        """The core semantics: each row of class c flips independently with
        rate rates[c] -- NOT a share of the total row count (unlike
        ClassSelector)."""
        n_per_class = 4_000
        X = np.zeros((2 * n_per_class, 2))
        X[:, 1] = np.repeat([0, 1], n_per_class).astype(float)
        selector = ClassBernoulliSelector(
            0, class_column=1, rates={0: 0.4, 1: 0.1},
            rng=np.random.default_rng(0))
        mask = selector(X)[0]
        assert mask.dtype == bool and mask.shape == (len(X),)
        assert abs(mask[X[:, 1] == 0].mean() - 0.4) < 0.02
        assert abs(mask[X[:, 1] == 1].mean() - 0.1) < 0.02

    def test_same_mask_under_every_target(self):
        X = self._X_classes()
        X = np.column_stack([X, np.zeros(len(X))])
        selector = ClassBernoulliSelector(
            (0, 2), class_column=1, rates={0: 1.0}, rng=np.random.default_rng(0))
        out = selector(X)
        assert set(out) == {0, 2}
        assert np.array_equal(out[0], out[2])

    def test_unlisted_classes_untouched(self):
        X = self._X_classes()
        selector = ClassBernoulliSelector(
            0, class_column=1, rates={0: 1.0}, rng=np.random.default_rng(0))
        mask = selector(X)[0]
        assert mask[X[:, 1] == 0].all()
        assert mask[X[:, 1] == 1].sum() == 0

    def test_unknown_class_value_raises(self):
        X = self._X_classes()
        selector = ClassBernoulliSelector(
            0, class_column=1, rates={7: 0.5}, rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="not found in column"):
            selector(X)

    def test_rates_out_of_range_raise(self):
        with pytest.raises(ValueError, match="rates"):
            ClassBernoulliSelector(0, class_column=1, rates={0: 1.5},
                                   rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="rates"):
            ClassBernoulliSelector(0, class_column=1, rates={0: -0.1},
                                   rng=np.random.default_rng(0))

    def test_non_dict_rates_raise(self):
        with pytest.raises(ValueError, match="rates must be a dict"):
            ClassBernoulliSelector(0, class_column=1, rates=0.5,
                                   rng=np.random.default_rng(0))

    def test_calling_without_rng_raises(self):
        selector = ClassBernoulliSelector(0, class_column=1, rates={0: 0.5})
        with pytest.raises(ValueError, match="random generator"):
            selector(self._X_classes())

    def test_non_int_class_column_raises(self):
        with pytest.raises(ValueError, match="class_column must be an int"):
            ClassBernoulliSelector(0, class_column="y", rates={0: 0.5})

    def test_class_column_out_of_range_raises(self):
        selector = ClassBernoulliSelector(0, class_column=99, rates={0: 0.5},
                                          rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="valid column position"):
            selector(self._X_classes())

    def test_int_keys_match_float_column(self):
        """Plain-int keys match a float-encoded class column."""
        X = self._X_classes()
        selector = ClassBernoulliSelector(
            0, class_column=1, rates={0: 1.0}, rng=np.random.default_rng(0))
        mask = selector(X)[0]
        assert mask[X[:, 1] == 0].all()

    def test_repr_is_informative(self):
        selector = ClassBernoulliSelector(0, class_column=1, rates={0: 0.5})
        text = repr(selector)
        assert "ClassBernoulliSelector" in text and "class_column=1" in text


class TestProportionalSelector:
    def _X(self):
        return np.array([1.0, 2.0, 3.0, 6.0]).reshape(-1, 1)

    def test_scores_are_normalized_column_values(self):
        selector = ProportionalSelector(0, column=0)
        scores = selector(self._X())[0]
        # min-max to [0, 1], then normalized to sum 1
        np.testing.assert_allclose(scores, [0.0, 0.2 / 1.6, 0.4 / 1.6, 1.0 / 1.6])
        assert scores.shape == (4,)
        assert np.issubdtype(scores.dtype, np.floating)
        assert scores.sum() == pytest.approx(1.0)

    def test_fulfills_protocol(self):
        assert isinstance(ProportionalSelector(0, column=0), Selector)

    def test_constant_column_gives_uniform_scores(self):
        X = np.ones((5, 2))
        selector = ProportionalSelector(0, column=0)
        scores = selector(X)[0]
        assert scores.shape == (5,)
        np.testing.assert_allclose(scores, np.full(5, 1.0 / 5))
        assert scores.sum() == pytest.approx(1.0)
        assert not (scores < 0).any() and not (scores > 1).any()

    def test_bound_column_drives_all_targets(self):
        X = np.arange(8.0).reshape(4, 2)
        selector = ProportionalSelector([0, 1], column=0)
        out = selector(X)
        assert set(out) == {0, 1}
        # one read column: identical scores object under every target
        assert out[0] is out[1]
        np.testing.assert_allclose(out[0], minmax_normalize(X[:, 0]))

    def test_per_target_read_columns(self):
        X = np.arange(8.0).reshape(4, 2)
        for col in (0, 1):
            selector = ProportionalSelector([0, 1], column=col)
            out = selector(X)
            np.testing.assert_allclose(out[0], minmax_normalize(X[:, col]))
            np.testing.assert_allclose(out[1], minmax_normalize(X[:, col]))

    def test_non_int_column_raises(self):
        with pytest.raises(ValueError, match="column must be an int"):
            ProportionalSelector(0, column="nope")

    def test_repr_is_informative(self):
        selector = ProportionalSelector(0, column=0)
        assert "ProportionalSelector" in repr(selector) and "column=0" in repr(selector)


def minmax_normalize(values):
    span = values.max() - values.min()
    unit = (values - values.min()) / span if span > 0 else np.ones_like(values)
    return unit / unit.sum()


class _FakeSel:
    columns = (0, 1)

    def __call__(self, X, targets=None):
        targets = _resolve_targets(self, X, targets)
        return {c: 1.0 for c in targets}


class TestBaseContract:
    def test_validate_columns_ints(self):
        assert _validate_columns([2, 0]) == (2, 0)
        assert _validate_columns(3) == (3,)

    @pytest.mark.parametrize("bad", [[-1], [0, 0], [], ["a"]])
    def test_validate_columns_rejects(self, bad):
        with pytest.raises(ValueError):
            _validate_columns(bad)

    def test_resolve_targets_defaults_to_own_columns(self):
        X = np.zeros((4, 3))
        assert _resolve_targets(_FakeSel(), X, None) == (0, 1)

    def test_resolve_targets_subset_ok(self):
        X = np.zeros((4, 3))
        assert _resolve_targets(_FakeSel(), X, [1]) == (1,)

    def test_resolve_targets_out_of_own_scope_raises(self):
        X = np.zeros((4, 3))
        with pytest.raises(ValueError, match="outside the selector"):
            _resolve_targets(_FakeSel(), X, [2])

    def test_resolve_targets_out_of_range_raises(self):
        X = np.zeros((4, 3))
        with pytest.raises(ValueError, match="out of range"):
            _resolve_targets(_FakeSel(), X, [7])

    def test_check_spec_accepts_scalar_and_array(self):
        _check_spec(0.3, 5)
        _check_spec(np.zeros(5, dtype=bool), 5)
        _check_spec(np.array([0.0, 1.0, 0.5, 1.0, 0.0]), 5)

    @pytest.mark.parametrize("bad", [2.0, -0.1, True, False, np.zeros(3), np.zeros((5, 1))])
    def test_check_spec_rejects(self, bad):
        with pytest.raises(ValueError):
            _check_spec(bad, 5)

    def test_get_selected_fields_deterministic(self):
        X = np.zeros((6, 2))
        field = get_selected_fields(X, _FakeSel(), default_rng(0))
        assert field.shape == (6, 2)
        assert field.all()  # spec 1.0 -> rng.random() < 1 always

    def test_get_selected_fields_probabilities(self):
        sel = lambda X, targets=None: {0: 0.0, 1: 0.25}  # noqa: E731
        field = get_selected_fields(np.zeros((1000, 2)), sel, default_rng(0))
        assert not field[:, 0].any()
        assert 0.2 < field[:, 1].mean() < 0.3

    def test_selected_row_or_is_inline(self):
        # the old flat-mask helper is gone: the row-level union is expressed at the call site
        sel = lambda X, targets=None: {0: 0.0, 1: 1.0}  # noqa: E731
        rows = get_selected_fields(np.zeros((4, 2)), sel, default_rng(0)).any(axis=1)
        assert rows.tolist() == [True, True, True, True]

    def test_get_selected_fields_selector_none_all_true_without_rng_draws(self):
        rng = default_rng(0)
        field = get_selected_fields(np.zeros((3, 2)), None, rng)
        assert field.shape == (3, 2)
        assert field.all()
        # selector=None consumes NO rng draws: the next draws match a fresh generator
        np.testing.assert_array_equal(rng.random(5), default_rng(0).random(5))

    def test_get_selected_fields_constant_specs_without_rng_draws(self):
        """Scalar 0.0/1.0 specs are constant decisions: deterministic, no
        draw consumed (the AlwaysSelector default costs nothing)."""
        rng = default_rng(0)
        field = get_selected_fields(np.zeros((3, 2)), AlwaysSelector([0, 1]), rng)
        assert field.all()
        np.testing.assert_array_equal(rng.random(5), default_rng(0).random(5))

    def test_get_selected_fields_fractional_scalar_spec_still_draws(self):
        """A fractional scalar spec is a probability: the realization draw
        is consumed (stream moves)."""
        rng = default_rng(0)
        field = get_selected_fields(np.zeros((1000, 1)), lambda X, targets=None: {0: 0.5}, rng)
        assert 0.2 < field[:, 0].mean() < 0.8
        assert not np.array_equal(rng.random(5), default_rng(0).random(5))

    def test_get_selected_fields_narrow_field_only_covers_selector_scope(self):
        X = np.zeros((4, 3))
        field = get_selected_fields(X, lambda X, targets=None: {1: 1.0}, default_rng(0))
        assert field.shape == (4, 3)
        assert field[:, 1].all()
        assert not field[:, 0].any()
        assert not field[:, 2].any()

    def test_resolve_class_column_prefers_class_column(self):
        X = np.zeros((4, 3))
        assert resolve_class_column(SimpleNamespace(class_column=2), X) == 2

    def test_resolve_class_column_falls_back_to_column(self):
        X = np.zeros((4, 3))
        assert resolve_class_column(SimpleNamespace(column=1), X) == 1

    def test_resolve_class_column_none_without_attribute(self):
        X = np.zeros((4, 3))
        assert resolve_class_column(SimpleNamespace(), X) is None

    def test_resolve_class_column_none_when_out_of_range(self):
        X = np.zeros((4, 3))
        assert resolve_class_column(SimpleNamespace(class_column=9), X) is None

    def test_get_selected_fields_rejects_unknown_keys(self):
        sel = lambda X, targets=None: {0: 1.0, 7: 1.0}  # noqa: E731
        with pytest.raises(ValueError, match="not in targets"):
            get_selected_fields(np.zeros((4, 2)), sel, default_rng(0))


class TestValueFree:
    def test_always_uniform_spec_per_target(self):
        sel = AlwaysSelector([0, 2])
        out = sel(np.zeros((4, 3)))
        assert set(out) == {0, 2}
        assert all(v == 1.0 for v in out.values())

    def test_always_targets_subset(self):
        sel = AlwaysSelector([0, 1, 2])
        assert set(sel(np.zeros((2, 3)), targets=[1])) == {1}

    def test_always_out_of_scope_raises(self):
        with pytest.raises(ValueError, match="outside the selector"):
            AlwaysSelector([0])(np.zeros((2, 3)), targets=[2])

    def test_bernoulli_shape_and_rate(self):
        sel = BernoulliSelector([0, 1], rate=0.5, rng=default_rng(0))
        out = sel(np.zeros((1000, 2)))
        for mask in out.values():
            assert mask.shape == (1000,) and mask.dtype == bool
        assert 0.4 < out[0].mean() < 0.6

    def test_bernoulli_independent_per_column(self):
        sel = BernoulliSelector([0, 1], rate=0.5, rng=default_rng(1))
        out = sel(np.zeros((2000, 2)))
        assert out[0] is not out[1]
        assert (out[0] != out[1]).mean() > 0.2  # independent draws disagree

    def test_bernoulli_no_rng_raises(self):
        with pytest.raises(ValueError, match="no random generator"):
            BernoulliSelector([0], rate=0.5)(np.zeros((3, 1)))

    def test_exact_count_exact_per_column(self):
        sel = ExactCountSelector([0, 1, 2], rate=0.25, rng=default_rng(0))
        out = sel(np.zeros((20, 3)))
        assert [m.sum() for m in out.values()] == [5, 5, 5]

    def test_exact_count_weights(self):
        n, k = 10, 2
        w = np.zeros((n, k)); w[0] = [1.0, 0.0]; w[1] = [0.0, 1.0]
        sel = ExactCountSelector([0, 1], rate=0.1, weights=w, rng=default_rng(0))
        out = sel(np.zeros((n, k)))
        assert out[0][0] and out[1][1]

    def test_exact_count_bad_weights_shape(self):
        sel = ExactCountSelector([0, 1], rate=0.1, weights=np.zeros(10), rng=default_rng(0))
        with pytest.raises(ValueError, match="weights must have shape"):
            sel(np.zeros((10, 2)))


class TestValueDriven:
    X4 = np.array([[0.0, 1, 0], [1.0, 1, 0], [2.0, 1, 1], [9.0, 2, 1]])

    def test_class_selector_selects_share_of_class(self):
        # class column = 1, values {0, 1, 2}; select half of the total from class 1
        sel = ClassSelector([0], class_column=1,
                            proportions={1: 0.5}, rng=default_rng(0))
        out = sel(self.X4)
        assert set(out) == {0}
        mask = out[0]
        assert mask.sum() == 2  # int(0.5 * 4)
        # selected rows must belong to class 1 (rows 0,1)
        assert mask[2:].all() == False and self.X4[mask, 1].tolist() == [1, 1]

    def test_class_selector_unknown_class_raises(self):
        sel = ClassSelector([0], class_column=1, proportions={7: 0.1},
                            rng=default_rng(0))
        with pytest.raises(ValueError, match="class value"):
            sel(self.X4)

    def test_class_selector_broadcasts_to_all_targets(self):
        sel = ClassSelector([0, 2], class_column=1,
                            proportions={1: 0.5}, rng=default_rng(0))
        out = sel(self.X4)
        assert out[0] is out[2]  # same mask object under every target

    def test_top_quantile_self(self):
        sel = TopQuantileSelector([0], column=0, quantile=0.5)
        mask = sel(self.X4)[0]
        # values 0,1,2,9 -> Q2 = 1.5 -> rows 2,3 are selected
        assert mask.tolist() == [False, False, True, True]

    def test_top_quantile_reference(self):
        sel = TopQuantileSelector([0], column=0, quantile=1.0, reference=1)
        mask = sel(self.X4)[0]
        # reference col 1 max = 2 -> row 3 only
        assert mask.tolist() == [False, False, False, True]

    def test_proportional_sums_to_one(self):
        sel = ProportionalSelector([0, 1], column=0)
        out = sel(self.X4)
        scores = out[0]
        assert abs(scores.sum() - 1.0) < 1e-9
        assert out[0] is out[1]
        assert scores.tolist()[0] == 0.0  # min value -> 0 prob
