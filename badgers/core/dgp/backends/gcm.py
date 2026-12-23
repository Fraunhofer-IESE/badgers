"""Adapter for externally built ``dowhy.gcm.StructuralCausalModel`` objects.

Users familiar with dowhy-gcm build their own causal model — custom
``PredictionModel`` subclasses, ``EmpiricalDistribution`` roots, any
mechanism the library offers — and hand the finished object to badgers.
Badgers does NOT replace dowhy-gcm: this adapter translates the badgers
DGP protocol onto the mechanisms the user configured, so ``sample`` and
Pearl-surgery ``intervene`` is implemented by the private whole-graph
cascade walk of the base class (``badgers.core.dgp.base.DGP``).

Mapping (dowhy 0.13):

- ``fit`` delegates mechanism fitting wholesale to ``gcm.fit`` on a
  DataFrame in ``column_mapping`` order — whatever the user configured
  per node is fitted by gcm exactly as gcm would fit it;
- non-root ``AdditiveNoiseModel`` nodes: the deterministic part is
  ``prediction_model.predict(parent_values)``; noise is the EMPIRICAL
  residual distribution (``mechanism.estimate_noise`` residuals cached at
  fit time and resampled with the caller's rng — gcm's own draw paths use
  global ``np.random`` with no seed, which would break the library-wide
  reproducibility contract);
- cascade composition (``_structural``) delegates to the mechanism's own
  ``evaluate(parents, noise)`` — dowhy owns the deterministic form
  (continuous additive, ROUNDED discrete additive, classifier class
  CDFs) while badgers keeps drawing the noise (empirical residuals /
  classifier uniforms) with the caller's rng;
- root ``EmpiricalDistribution`` nodes: the deterministic part is zeros
  and the noise draw resamples the stored observations
  ``mechanism.data`` (response + noise reconstructs the marginal);
- any other mechanism type raises a clear ``NotImplementedError`` at fit
  time naming the node and mechanism class.
"""

import numpy as np
import pandas as pd

from badgers.core.causal_graph import get_parents
from badgers.core.dgp.base import DGP


class GcmDGP(DGP):
    """Plug an externally built ``dowhy.gcm`` causal model into badgers.

    Args:
        causal_model: a user-built ``dowhy.gcm.StructuralCausalModel``
            (or any object with ``.graph`` and per-node
            ``'causal_mechanism'`` attributes on the graph).
        column_mapping: optional dict node name -> column index of the
            numpy data; defaults to graph node insertion order. When
            supplied explicitly it must cover every graph node exactly
            once (keys and column indices both form complete sets).

    Raises:
        ValueError: if an explicit ``column_mapping`` does not cover the
            graph nodes exactly (missing/extra node names, or missing/
            duplicate column indices).

    Requires the optional ``dowhy`` extra (``pip install badgers[dowhy]``).

    Classifier nodes: the class comes from an inverse-CDF draw over the
    classifier's class probabilities for the GIVEN parent values
    (``_structural`` owns that composition directly). The separate
    ``_response`` / ``_draw_noise`` pair (used by the edit views'
    closed-form derivations) keeps a stateful coupling for classifier
    nodes: ``_response`` captures the pending parent values that
    ``_draw_noise`` then consumes (it receives no parents itself).
    Discrete classes are numeric-encoded (``get_class_names`` coerced to
    float).
    """

    def __init__(self, causal_model, column_mapping=None):
        self._cm = causal_model
        self.graph = causal_model.graph
        if column_mapping is None:
            column_mapping = {node: i for i, node in enumerate(self.graph.nodes)}
        else:
            nodes = set(self.graph.nodes)
            keys = set(column_mapping)
            if keys != nodes:
                raise ValueError(
                    f"column_mapping must cover every graph node exactly "
                    f"once: missing nodes {sorted(nodes - keys)}, unknown "
                    f"nodes {sorted(keys - nodes)}."
                )
            if len(column_mapping) != len(nodes) or len(set(column_mapping.values())) != len(nodes):
                raise ValueError(
                    "column_mapping values must form a complete, "
                    "duplicate-free column index set matching the number "
                    "of graph nodes."
                )
        self.column_mapping = column_mapping
        self._mechanisms = {}          # node -> gcm mechanism object
        self._residuals = {}           # node -> empirical residuals (non-root ANM)
        self._root_observations = {}   # node -> observed values (empirical root)
        self._classifier_mechanisms = {}  # node -> ClassifierFCM mechanism
        # node -> parent_values captured by the last _response call
        # (a classifier's class draw needs them; see _draw_noise)
        self._last_response_parent_values = {}

    def is_fitted(self):
        """True iff every graph node has a translated mechanism."""
        return all(node in self._mechanisms for node in self.graph.nodes)

    def _translate_node(self, node, parents, data):
        """Translate one node's mechanism (the bulk of the work happens in
        :meth:`fit`, which delegates to ``gcm.fit``; ``_translate_node`` validates
        and caches the per-node translation)."""
        from dowhy.gcm import AdditiveNoiseModel, ClassifierFCM, EmpiricalDistribution

        mech = self.graph.nodes[node].get("causal_mechanism")
        if mech is None:
            raise ValueError(
                f"Node '{node}' has no causal mechanism: set one with "
                f"causal_model.set_causal_mechanism(...) before fitting."
            )
        if isinstance(mech, AdditiveNoiseModel):
            if not parents:
                raise ValueError(
                    f"Node '{node}' is a root but its mechanism is an "
                    f"AdditiveNoiseModel; use EmpiricalDistribution (or a "
                    f"ScipyDistribution) for root nodes."
                )
            self._mechanisms[node] = mech
            return
        if isinstance(mech, EmpiricalDistribution):
            if parents:
                raise ValueError(
                    f"Node '{node}' has parents {list(parents)} but its "
                    f"mechanism is an EmpiricalDistribution, which is only "
                    f"valid for root nodes."
                )
            self._mechanisms[node] = mech
            return
        if isinstance(mech, ClassifierFCM):
            if not parents:
                raise ValueError(
                    f"Node '{node}' is a root but its mechanism is a "
                    f"ClassifierFCM; use EmpiricalDistribution for roots."
                )
            self._mechanisms[node] = mech
            self._classifier_mechanisms[node] = mech
            return
        raise NotImplementedError(
            f"GcmDGP does not support mechanism "
            f"{type(mech).__name__} for node '{node}' yet. Supported: "
            f"AdditiveNoiseModel (non-root), ClassifierFCM (non-root, "
            f"discrete), EmpiricalDistribution (root)."
        )

    def fit(self, X):
        """Validate and translate all mechanisms BEFORE delegating to
        ``gcm.fit`` on a DataFrame, then cache the empirical noise sources
        (residuals / root observations).

        A pandas DataFrame is accepted directly and its dtypes are
        preserved (gcm classifiers need string categorical targets while
        the remaining columns stay numeric); numpy input is converted to a
        DataFrame in ``column_mapping`` order.

        Pre-validating every node first avoids wasted compute and
        confusing dowhy-gcm errors when a mechanism is missing or of an
        unsupported type.

        NaN handling is delegated to gcm's per-mechanism estimators: no
        complete-case filtering is applied by this adapter, so the input
        DataFrame must already be free of NaNs wherever a mechanism
        estimator would reject them (fit the DGP once on clean data).
        """
        import dowhy.gcm as gcm

        data = np.asarray(X)
        # validate all nodes up front (this also caches the mechanism
        # translation into self._mechanisms)
        for node in self.graph.nodes:
            self._translate_node(node, get_parents(self.graph, node), data)

        columns = [None] * len(self.graph.nodes)
        for node, col in self.column_mapping.items():
            columns[col] = node
        if isinstance(X, pd.DataFrame):
            # keep the caller's dtypes (mixed continuous/categorical data is
            # required by gcm classifiers — an object-dtype numpy array
            # would coerce every column to strings)
            df = X.loc[:, columns]
        else:
            df = pd.DataFrame(np.asarray(X), columns=columns)
        gcm.fit(self._cm, df)
        # cache the empirical noise sources per node
        from dowhy.gcm import AdditiveNoiseModel, ClassifierFCM

        for node in self.graph.nodes:
            mech = self._mechanisms[node]
            if isinstance(mech, AdditiveNoiseModel):
                # this branch also catches DiscreteAdditiveNoiseModel (a
                # subclass) — and that is CORRECT: dowhy's overridden
                # estimate_noise fits the noise as actual - ROUNDED
                # prediction, so the cached residuals match the
                # mechanism's own evaluate (round(predict) + noise),
                # which structural delegates to
                parents = get_parents(self.graph, node)
                residuals = mech.estimate_noise(
                    df[[node]].to_numpy(), df[parents].to_numpy()
                )
                self._residuals[node] = np.asarray(residuals).ravel()
            elif isinstance(mech, ClassifierFCM):
                # gcm.fit already fitted the classifier; nothing extra to cache
                pass
            else:  # EmpiricalDistribution root
                self._root_observations[node] = np.asarray(mech.data).ravel()
        return self

    def _resolve_parameters(self, rng=None):
        """One fitted parameter set: no uncertainty to resolve."""
        return self

    def _response(self, node, parent_values):
        from dowhy.gcm import ClassifierFCM, DiscreteAdditiveNoiseModel

        mech = self._mechanisms[node]
        if isinstance(mech, ClassifierFCM):
            # the deterministic part of a classifier FCM contributes nothing:
            # the CLASS comes from draw_noise (inverse-CDF sampled from the
            # classifier's class probabilities over the PENDING parent
            # values — draw_noise receives no parents, so they are captured
            # here at the last response call).
            self._last_response_parent_values[node] = parent_values
            return np.zeros(parent_values.shape[0])
        if hasattr(mech, "prediction_model"):
            # NaN-cascade semantics (G9): sklearn estimators REJECT NaN
            # input, so evaluate finite rows only and let NaN parents
            # propagate to a NaN response (the whole-graph cascade
            # then cascade NaNs to the descendants exactly like the pure
            # NumPy backends did).
            parent_values = np.asarray(parent_values, dtype=float)
            finite = np.isfinite(parent_values).all(axis=1)
            out = np.full(parent_values.shape[0], np.nan)
            if finite.any():
                out[finite] = np.asarray(
                    mech.prediction_model.predict(parent_values[finite]),
                    dtype=float,
                ).ravel()
            if isinstance(mech, DiscreteAdditiveNoiseModel):
                # the deterministic part of a discrete ANM is the ROUNDED
                # prediction (dowhy's evaluate is round(predict) + noise;
                # the cached residuals are actual - rounded-prediction)
                out[finite] = np.round(out[finite])
            return out
        # EmpiricalDistribution root: the marginal comes entirely from
        # draw_noise; the deterministic part contributes zeros (the cascade's
        # sample/intervene always call response, even for roots, with
        # parent_values of shape (n, 0)).
        return np.zeros(parent_values.shape[0])

    def _structural(self, node, parent_values, rng, n):
        """Cascade composition delegated to the mechanism's own
        ``evaluate`` (badgers draws the noise, dowhy owns the math).

        Non-root functional causal models own their composition:
        continuous ANMs (``predict + noise``), discrete ANMs
        (``round(predict) + noise``), ClassifierFCMs (inverse-CDF class
        sampling over the classifier's probabilities), post-nonlinear
        models (``g(predict + noise)``). Badgers still DRAWS the noise
        with the caller's rng — empirical residuals for the additive
        families, uniforms on [0, 1] for ClassifierFCMs (the noise
        dowhy's evaluate expects). Root ``EmpiricalDistribution`` nodes
        have no ``evaluate`` and keep the additive composition (response
        zeros + marginal resample). Inherited dowhy caveats, accepted:
        DiscreteAdditiveNoiseModel rounds via its own
        ``_rounded_prediction`` (int32 cast — predictions >= 2**31 would
        wrap, unreachable for count data), and ClassifierFCM's
        ``argmax(cum >= u)`` can hit the empty-True edge when float error
        leaves the CDF below 1.0 and ``u`` lands in the gap (returns class
        0 instead of the last class; ~1e-16 per row).
        """
        from dowhy.gcm.causal_mechanisms import ClassifierFCM, FunctionalCausalModel

        mech = self._mechanisms[node]
        if not isinstance(mech, FunctionalCausalModel):
            # EmpiricalDistribution root: additive composition
            return self._response(node, parent_values) + self._draw_noise(node, rng, n)
        # NaN-cascade semantics (G9): sklearn estimators REJECT NaN input,
        # so evaluate finite rows only and let NaN parents propagate to a
        # NaN value (the whole-graph cascade then cascade NaNs exactly
        # like the pure NumPy backends do).
        parent_values = np.asarray(parent_values, dtype=float)
        finite = np.isfinite(parent_values).all(axis=1)
        out = np.full(parent_values.shape[0], np.nan)
        if finite.any():
            k = int(finite.sum())
            if isinstance(mech, ClassifierFCM):
                noise = rng.random(k)
                parent_input = self._classifier_parent_input(mech, parent_values[finite])
            else:
                noise = self._draw_noise(node, rng, k)
                parent_input = parent_values[finite]
            out[finite] = np.asarray(
                mech.evaluate(parent_input, noise), dtype=float
            ).ravel()
        return out

    def _classifier_parent_input(self, mech, parent_values):
        """Parent values in the dtype the classifier's encoders were fitted on.

        dowhy's ``auto_apply_encoders`` routes each parent column through
        a ``OneHotEncoder`` whose categories were learned from the FIT
        data. When the fit data had string-coded parent columns (gcm's
        own convention for categorical data — its estimators store
        categories as object/str arrays), float parent values at
        intervene time crash inside sklearn's ``_check_unknown`` (isnan
        on an object array). Casting the parent columns to str matches
        the stored categories in both fit conventions (str or numeric
        categories pass through the encoder unchanged after casting only
        when the categories are str), so cast ONLY when the stored
        categories are str-like.
        """
        encoders = getattr(mech._classifier_model, "_encoders", None)
        if not encoders:
            return parent_values
        cats = next(iter(encoders.values()), None)
        if cats is None:
            return parent_values
        categories = getattr(cats, "categories_", None)
        if categories is None or not len(categories):
            return parent_values
        sample = np.asarray(categories[0]).ravel()
        if sample.dtype.kind not in ("U", "S", "O"):
            return parent_values
        # categories are strings: hand the classifier str-typed parents
        out = parent_values.astype(str).astype(object)
        return out

    def _draw_noise(self, node, rng, n):
        if node in self._classifier_mechanisms:
            # classifier FCM: the noise draw IS the class — inverse-CDF
            # sampling of the class probabilities over the pending parent
            # values (gcm's own evaluate is unseeded, never call it here).
            if node not in self._last_response_parent_values:
                raise RuntimeError(
                    f"GcmDGP._draw_noise for classifier node '{node}' requires a "
                    f"preceding _response(node, parent_values) call in the same cascade"
                )
            pending = np.asarray(self._last_response_parent_values.pop(node), dtype=float)
            # the classes are drawn for the PENDING rows: one _response call
            # (m rows) followed by one _draw_noise call yields m classes
            m = pending.shape[0]
            # NaN-cascade semantics: NaN parent rows get NaN classes
            # (no probabilities can be estimated for them).
            finite = np.isfinite(pending).all(axis=1)
            idx = np.full(m, -1)
            if finite.any():
                P = np.asarray(
                    self._classifier_mechanisms[node].estimate_probabilities(
                        self._classifier_parent_input(
                            self._classifier_mechanisms[node], pending[finite])),
                    dtype=float,
                )
                u = rng.random(int(finite.sum()))
                cum = np.cumsum(P, axis=1)
                idx[finite] = (u[:, None] > cum).sum(axis=1)
                idx[finite] = np.clip(idx[finite], 0, P.shape[1] - 1)
            out = np.full(m, np.nan)
            finite_idx = idx >= 0
            out[finite_idx] = np.asarray(
                self._classifier_mechanisms[node].get_class_names(idx[finite_idx]), dtype=float
            )
            return out
        if node in self._residuals:
            # empirical noise: resample fitted residuals with the caller's rng
            return rng.choice(self._residuals[node], size=n)
        # root: resample the observed marginal (response contributes zeros)
        return rng.choice(self._root_observations[node], size=n)
