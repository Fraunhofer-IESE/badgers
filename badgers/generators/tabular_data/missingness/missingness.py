import abc

import numpy as np
import numpy.random

from badgers.core.base import GeneratorMixin
from badgers.core.decorators.tabular_data import preprocess_inputs
from badgers.core.selectors import ExactCountSelector
from badgers.core.utils import normalize_proba


def _reference_weights(X, reference):
    """Selection probabilities (one column) from ONE explicit reference
    column: normalized (reversed) values of ``X[:, reference]`` -- cells
    whose reference value is low have the highest selection probability.
    A constant reference column gets uniform probabilities; rows whose
    reference value is NaN get uniform probabilities (no defined
    ordering)."""
    ranges = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
    rcol = X[:, [reference]]
    p = (np.nanmax(X, axis=0)[reference] - rcol) / np.where(
        ranges[reference] > 0, ranges[reference], 1.0)
    # A constant column has no defined ordering: uniform weights keep the
    # selection data-independent. A NaN reference value is unordered too.
    p[(ranges[reference] == 0) | np.isnan(p)] = 1.0
    return normalize_proba(p)


def _mnar_weights(X):
    """Per-column selection probabilities for classic MNAR: normalized
    own-column values (no randomness, no reference column). Selection probability
    grows with the own value (docstring: a cell at the column maximum has
    missing probability 1, one at the minimum 0).
    Constant columns get uniform probabilities; rows whose own value is
    already NaN get uniform probabilities (no defined ordering)."""
    ranges = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
    weights = (X - np.nanmin(X, axis=0)) / np.where(ranges > 0, ranges, 1.0)
    # A constant column has no defined ordering: uniform weights.
    # A NaN cell (already missing, or missing input data) is unordered too.
    weights[(ranges == 0) | np.isnan(weights)] = 1.0
    return normalize_proba(weights)


class MissingValueGenerator(GeneratorMixin):
    """
    Base class for missing values transformer
    """

    def __init__(self, random_generator):
        """
        :param random_generator: A random generator
        """
        self.random_generator = random_generator
        self.missing_values_indices_ = None
        self.missing_labels_: np.ndarray | None = None

    def get_missing_labels(self) -> np.ndarray:
        """Per-cell mask of the missing values written by the LAST
        ``generate()`` call.

        :return: A boolean array of the same shape as the last generated
            features; ``True`` marks a cell where a value was replaced by
            NaN (the deficit), ``False`` an untouched cell.
        :raises RuntimeError: if ``generate()`` has not been called yet.
        """
        if self.missing_labels_ is None:
            raise RuntimeError(
                "no labels available: call generate() first "
                "(the labels describe the LAST generated output)"
            )
        return self.missing_labels_

    def _write_missing(self, X, masks):
        """Write NaNs from ``{column_position: bool-mask}``; populate
        ``missing_values_indices_``.

        Column-major order matches the legacy index list. The caller
        guarantees exactly one mask per column, in column order.
        """
        labels = np.zeros(X.shape, dtype=bool)
        indices = []
        for col, mask in masks.items():
            X[mask, col] = np.nan
            labels[mask, col] = True
            indices.extend(
                zip(np.where(mask)[0].tolist(), [col] * int(mask.sum()))
            )
        self.missing_values_indices_ = indices
        self.missing_labels_ = labels
        return X

    def _generate_with(self, X, selector):
        """Write NaNs at the cells the selector selects (shared by the
        unified generator and its presets)."""
        self._write_missing(X, selector(X))
        return X

    @abc.abstractmethod
    def generate(self, X, **params):
        """
        Abstract method to generate missing values in the input data.
        This should be overridden by subclasses.

        :param X: Input features, can be a pandas DataFrame or a numpy array.
        :type X: Union[pandas.DataFrame, numpy.ndarray]
        :param params: Additional keyword arguments that might be required for specific implementations.
        :type params: dict
        """
        pass


class SelectorBasedMissingValueGenerator(MissingValueGenerator):
    """
    A generator that introduces missing values at the cells selected by a
    user-supplied selector.

    The selector is anything callable ``selector(X) -> {column_position:
    boolean-mask}`` (e.g. ``ExactCountSelector``, ``BernoulliSelector``,
    ``TopQuantileSelector``): for every column it covers, cells whose mask
    is ``True`` are replaced by ``np.nan``. The generator itself is
    value-blind: the missingness mechanism lives entirely in the selector.
    """

    def __init__(self, selector, random_generator=None):
        """
        :param selector: A callable ``selector(X) -> {column: bool-mask}``
            deciding which cells become NaN.
        :param random_generator: Optional random generator, passed through
            for API compatibility (the selector owns its own randomness).
        """
        self.selector = selector
        super().__init__(random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X):
        masks = self.selector(X)
        self._write_missing(X, masks)
        return X


class MissingCompletelyAtRandom(SelectorBasedMissingValueGenerator):
    """
    A generator that removes values completely at random (MCAR [1]) (uniform distribution over all data).

    See also [1] https://stefvanbuuren.name/fimd/sec-MCAR.html

    Value-blind exact-count selection via ``ExactCountSelector``: exactly
    ``round(percentage_missing * n)`` cells per column, chosen uniformly
    (backward-compatible with the legacy numbers). For an i.i.d. rate
    instead of an exact count, use
    ``SelectorBasedMissingValueGenerator(BernoulliSelector(...))``.
    """

    def __init__(self, random_generator):
        """
        Initializes the MissingCompletelyAtRandom class with a specified random generator.

        :param random_generator: A NumPy random number generator instance. Required (no default): pass a numpy.random.Generator.
        :type random_generator: numpy.random.Generator
        """
        super().__init__(selector=None, random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X, percentage_missing: float = 0.1):
        """
        Introduces missing values into the input features `X` completely at random according to a specified percentage.

        :param X: The input features, which can be a pandas DataFrame or a numpy array.
        :type X: Union[pandas.DataFrame, numpy.ndarray]
        :param percentage_missing: The proportion of values to be replaced with missing values, expressed as a float between 0 and 1.
        :type percentage_missing: float
        :return: The modified input features `Xt` with introduced missing values.
        """
        if not 0 <= percentage_missing <= 1:
            raise ValueError(
                f"percentage_missing must be in [0, 1], got {percentage_missing}")
        selector = ExactCountSelector(
            list(range(X.shape[1])), rate=percentage_missing,
            rng=self.random_generator,
        )
        return self._generate_with(X, selector)


class MissingAtRandom(SelectorBasedMissingValueGenerator):
    """
    A generator that removes values at random (MAR [1]): the probability of
    a cell missing depends on ANOTHER, observed column.

    See also [1] https://stefvanbuuren.name/fimd/sec-MCAR.html

    Explicit-reference preset of ``SelectorBasedMissingValueGenerator``:
    each entry of ``reference_columns`` maps a target column to the
    reference column whose values decide its missingness (low reference
    value -> high missing probability, exact-count selection via
    ``ExactCountSelector``). Columns not mentioned in ``reference_columns``
    receive no NaNs.
    """

    def __init__(self, reference_columns: dict[int, int], random_generator):
        """
        :param reference_columns: Mapping ``{target_column: reference_column}``
            of the columns that receive NaNs and the observed reference
            columns deciding their missingness.
        :param random_generator: A NumPy random number generator instance.
        :type random_generator: numpy.random.Generator
        """
        self.reference_columns = dict(reference_columns)
        self.selector = None
        super().__init__(selector=None, random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X, percentage_missing: float = 0.1):
        """
        Introduces missing values into the target columns of
        ``reference_columns``, coupled to the values of their reference
        columns.

        :param X: The input features, which can be a pandas DataFrame or a numpy array.
        :type X: Union[pandas.DataFrame, numpy.ndarray]
        :param percentage_missing: The proportion of values to be replaced with missing values, expressed as a float between 0 and 1.
        :type percentage_missing: float
        :return: The modified input features `Xt` with introduced missing values.
        """
        if not 0 <= percentage_missing <= 1:
            raise ValueError(
                f"percentage_missing must be in [0, 1], got {percentage_missing}")
        targets = list(self.reference_columns)
        unknown = [c for c in targets + list(self.reference_columns.values())
                   if not 0 <= c < X.shape[1]]
        if unknown:
            raise ValueError(
                f"reference_columns references unknown column(s) {unknown} "
                f"(X has {X.shape[1]} columns)")
        masks = {}
        for target, reference in self.reference_columns.items():
            selector = ExactCountSelector(
                [target], rate=percentage_missing,
                weights=lambda X_, r=reference: _reference_weights(X_, r),
                rng=self.random_generator,
            )
            masks.update(selector(X, targets=[target]))
        self._write_missing(X, masks)
        return X


class MissingNotAtRandom(SelectorBasedMissingValueGenerator):
    """
    A generator that removes values not at random (MNAR [1]),
    where the probability of a data instance X[i,j] missing depends linearly upon its own value.
    A data point X[i,j] = max(X[:,j]) has a missing probability of 1.
    A data point X[i,j] = min(X[:,j]) has a missing probability of 0.
    A constant column X[:,j] has no defined ordering: values are selected uniformly.

    Self-value preset of ``SelectorBasedMissingValueGenerator``: exact-count
    selection via ``ExactCountSelector`` with the own value as soft weight.
    """

    def __init__(self, random_generator):
        """
        Initializes the MissingNotAtRandom class with a specified random generator.

        :param random_generator: A NumPy random number generator instance. Required (no default): pass a numpy.random.Generator.
        :type random_generator: numpy.random.Generator
        """
        super().__init__(selector=None, random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X, percentage_missing):
        """
        Introduces missing values into the input features `X` not at random, where the probability of a data instance X[i,j] missing
        depends linearly upon its own value. Specifically, a data point X[i,j] = max(X[:,j]) has a missing probability of 1, and a
        data point X[i,j] = min(X[:,j]) has a missing probability of 0.

        :param X: The input features, which can be a pandas DataFrame or a numpy array.
        :type X: Union[pandas.DataFrame, numpy.ndarray]
        :param percentage_missing: The proportion of values to be replaced with missing values, expressed as a float between 0 and 1.
        :type percentage_missing: float
        :return: The modified input features `Xt` with introduced missing values.
        """
        if not 0 <= percentage_missing <= 1:
            raise ValueError(
                f"percentage_missing must be in [0, 1], got {percentage_missing}")
        selector = ExactCountSelector(
            list(range(X.shape[1])), rate=percentage_missing,
            weights=lambda X_: _mnar_weights(X_),
            rng=self.random_generator,
        )
        masks = selector(X)
        self._write_missing(X, masks)

        return X