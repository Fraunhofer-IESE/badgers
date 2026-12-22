"""Label-noise generators: corruption of the supervised target column.

The target column is designated by an integer column position inside ``X``
(the library's X-only convention: target-like data lives inside ``X``). Both
generators flip target values to a uniformly chosen OTHER class value and
leave every feature column untouched; flipped rows are recorded through the
noise family's label reporting (``get_noise_labels`` / ``get_deficit_labels``).
"""

import numpy as np

from badgers.core.decorators.tabular_data import preprocess_inputs
from badgers.core.selectors import (
    BernoulliSelector,
    ClassBernoulliSelector,
    get_selected_fields,
)
from badgers.core.selectors.base import _validate_rate
from badgers.generators.tabular_data.noise.noise import NoiseGenerator


def _validate_target_column(target_column, n_cols):
    if not isinstance(target_column, (int, np.integer)) or isinstance(target_column, bool):
        raise ValueError(
            f"target_column must be an int column position, got {target_column!r}"
        )
    target_column = int(target_column)
    if not (0 <= target_column < n_cols):
        raise ValueError(
            f"target_column {target_column} is not a valid column position "
            f"in X with {n_cols} columns"
        )
    return target_column


def _flip_destinations(X, target_column, selected, rng):
    """New class values for the selected rows: uniform over the OTHER classes.

    Returns an array of replacement values (one per selected row).
    """
    classes = np.unique(X[:, target_column])
    if len(classes) < 2:
        raise ValueError(
            f"the target column {target_column} holds a single class value "
            f"({classes[0]!r}): there is no other class to flip to"
        )
    values = X[selected, target_column]
    out = values.copy()
    for c in np.unique(values):
        others = classes[classes != c]
        rows = values == c
        out[rows] = others[rng.integers(0, len(others), size=int(rows.sum()))]
    return out


class SymmetricLabelNoiseGenerator(NoiseGenerator):
    """
    A generator that flips target values with a single global rate
    (symmetric label noise): every target value is independently flipped
    with probability ``flip_rate`` to a uniformly chosen other class value.

    The row selection reuses the selector contract: by default a
    ``BernoulliSelector`` over the target column realizes the i.i.d.
    ``flip_rate``; an explicit selector restricts the candidate rows (the
    flip rate is then realized within the selected rows).
    """

    def __init__(self, random_generator):
        """
        Initialize the SymmetricLabelNoiseGenerator.

        :param random_generator: A random number generator instance from numpy.random,
                                 used for the flip and destination draws.
        """
        super().__init__(random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X, *, target_column, flip_rate, selector=None):
        """
        Flip a share of the target column's values to other class values.

        :param X: Input features (pandas DataFrame or numpy array). The
                  target column lives inside ``X`` at position
                  ``target_column``.
        :param target_column: Integer column position of the supervised
            target column inside ``X``. Required; out-of-range or
            non-int values raise ``ValueError``.
        :param flip_rate: Flip probability per target value, in [0, 1].
        :param selector: Optional selector deciding which rows are
            candidates for flipping (e.g. ``ClassSelector`` over the class
            column). ``None`` = every row is a candidate and ``flip_rate``
            is realized i.i.d. per row via ``BernoulliSelector``.
        :return: The input with the target column flipped for the selected
            rows; feature columns are unchanged.
        """
        target_column = _validate_target_column(target_column, X.shape[1])
        flip_rate = _validate_rate(flip_rate, "flip_rate")
        if selector is None:
            selector = BernoulliSelector(
                columns=(target_column,), rate=flip_rate,
                rng=self.random_generator,
            )
        selected = get_selected_fields(X, selector, self.random_generator).any(axis=1)
        self._set_noise_labels(selected)
        if not selected.any():
            return X
        Xt = X.copy()
        Xt[selected, target_column] = _flip_destinations(
            X, target_column, selected, self.random_generator)
        return Xt


class ClassConditionalLabelNoiseGenerator(NoiseGenerator):
    """
    A generator that flips target values with a per-class rate
    (class-conditional label noise): the target value of each row of class
    ``c`` is independently flipped with rate ``flip_rates[c]`` (classes
    without an entry are never flipped) to a uniformly chosen other class
    value. The per-class rates are realized by the
    :class:`~badgers.core.selectors.ClassBernoulliSelector` preset (the
    class-aware sibling of ``BernoulliSelector``), so the row selection
    lives in the selector layer like every other family's.
    """

    def __init__(self, random_generator):
        """
        Initialize the ClassConditionalLabelNoiseGenerator.

        :param random_generator: A random number generator instance from numpy.random,
                                 used for the flip and destination draws.
        """
        super().__init__(random_generator=random_generator)

    @preprocess_inputs
    def generate(self, X, *, target_column, flip_rates):
        """
        Flip a per-class share of the target column's values to other class
        values.

        :param X: Input features (pandas DataFrame or numpy array). The
                  target column lives inside ``X`` at position
                  ``target_column``.
        :param target_column: Integer column position of the supervised
            target column inside ``X``. Required; out-of-range or
            non-int values raise ``ValueError``.
        :param flip_rates: A dictionary mapping class values to flip rates
            in [0, 1], realized i.i.d. per row of that class via
            ``ClassBernoulliSelector``. Classes without an entry are never
            flipped; entries for class values absent from the target
            column raise ``ValueError`` (typo protection); plain-int keys
            work for a float-encoded class column.
        :return: The input with the target column flipped per the per-class
            rates; feature columns are unchanged.
        """
        target_column = _validate_target_column(target_column, X.shape[1])
        selector = ClassBernoulliSelector(
            columns=(target_column,), class_column=target_column,
            rates=flip_rates, rng=self.random_generator,
        )
        selected = get_selected_fields(X, selector, self.random_generator).any(axis=1)
        self._set_noise_labels(selected)
        if not selected.any():
            return X
        Xt = X.copy()
        Xt[selected, target_column] = _flip_destinations(
            X, target_column, selected, self.random_generator)
        return Xt
