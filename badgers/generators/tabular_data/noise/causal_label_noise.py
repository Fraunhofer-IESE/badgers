"""Causal label noise generator: discrete label flips, propagated through
the causal graph.

The flip itself reuses the label-noise machinery (uniform over the other
class values, on-support); the corruption then travels downstream through
the structural equations (Pearl surgery: each descendant of the flipped
node is re-evaluated from its (corrupted) parents with fresh noise).

This is the causal counterpart of
:class:`~badgers.generators.tabular_data.noise.label_noise.SymmetricLabelNoiseGenerator`:
a raw label flip changes one column, which is invisible to any consumer
that does not read that column -- propagation through the DGP makes the
defect observable in the descendant (e.g. measured/reporting) columns.
"""

import numpy as np

from badgers.core.decorators.tabular_data import preprocess_inputs
from badgers.core.selectors import BernoulliSelector, get_selected_fields
from badgers.core.selectors.base import _validate_rate
from badgers.generators.tabular_data.causal._base import CausalGenerator
from badgers.generators.tabular_data.noise.label_noise import (
    _flip_destinations,
    _validate_target_column,
)


class CausalLabelNoiseGenerator(CausalGenerator):
    """Generates causally-propagated discrete label flips.

    Flips a share of a designated node's values to a uniformly chosen
    OTHER valid class value (the symmetric label-noise flip), then
    recomputes ALL descendants of that node through the structural
    equations (Pearl surgery) so the defect becomes visible in the
    downstream columns. Ancestors and non-descendants are untouched, and
    every recomputed value stays on-support (the DGP's mechanisms
    generate the values).

    Parameters
    ----------
    random_generator : numpy.random.Generator, required
        Random number generator instance.
    dgp : DGP or None, default=None
        DGP instance (passed via the constructor or use_dgp(); fitted
        explicitly by the caller, or lazily inside generate() if
        unfitted).

    generate() parameters (passed via **params)
    ----------
    target_column : int
        Integer column position of the flipped node inside ``X``.
        Required; out-of-range or non-int values raise ``ValueError``.
    flip_rate : float, in [0, 1]
        Flip probability per row: every row is independently a flip
        candidate with this probability (realized by a
        ``BernoulliSelector`` over the target column).
    selector : Selector, optional
        Optional selector restricting the candidate rows (the flip rate
        is then realized within the selected rows). ``None`` = every row
        is a candidate (``BernoulliSelector``).
    """

    deficit_name = "noise"

    def get_noise_labels(self) -> np.ndarray:
        """Return the noise labels of the last generated output.

        A boolean vector aligned with the rows of the last generated
        output: True for rows whose target value was flipped (the
        defect's seed rows; their descendants were recomputed too),
        False for untouched rows.
        """
        return self._get_deficit_labels()

    @preprocess_inputs
    def generate(
        self,
        X,
        target_column,
        flip_rate=0.0,
        selector=None,
    ):
        """Generate causally-propagated label flips (in-place on the rows)."""
        target_column = _validate_target_column(target_column, X.shape[1])
        flip_rate = _validate_rate(flip_rate, "flip_rate")
        self._require_fitted()
        self._require_dgp(X)
        self._validate_structure(X)
        rng = self.random_generator

        # symmetric label-noise selection: BernoulliSelector over the
        # target column realizes the i.i.d. flip_rate; an explicit
        # selector restricts the candidate rows.
        if selector is None:
            selector = BernoulliSelector(
                columns=(target_column,), rate=flip_rate, rng=rng,
            )
        selected = get_selected_fields(X, selector, rng).any(axis=1)

        if not selected.any():
            self.deficit_labels_ = selected
            return X

        rows = X.copy()
        rows[selected, target_column] = _flip_destinations(
            X, target_column, selected, rng)

        # Pearl surgery on the flipped rows only: pin the flipped node
        # (values=None keeps the freshly flipped values) and recompute
        # all descendants with fresh noise.
        node = self._node_names([target_column])[0]
        sub = rows[selected]
        self.dgp.intervene(sub, [node], None, rng=rng)
        rows[selected] = sub

        self.deficit_labels_ = selected
        return rows
