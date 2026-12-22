"""Whole-graph DGP protocol: ONE base class (ADR-008, v0.2.0).

A backend is a WHOLE-GRAPH causal engine behind three verbs:

- ``fit(X)`` — fit every node's mechanism from the data (backend-private
  strategy; per-node decomposition, noise drawing and NaN handling are no
  longer part of the contract);
- ``sample(rng, n)`` — ``n`` fresh joint rows from the fitted model;
- ``intervene(data_rows, nodes, values, rng)`` — Pearl surgery on GIVEN rows:
  pin the nodes at ``values`` (per-row arrays), recompute ALL descendants
  with fresh noise drawn from the caller's rng, touch nothing else.

Plus the two structure attributes every consumer needs: ``graph`` (a
``networkx.DiGraph``) and ``column_mapping`` (node name -> integer
column index).

``DGP`` is the SINGLE base class of the protocol: it implements
``sample`` and ``intervene`` as a topological cascade walk over
backend-private per-node hooks. A backend therefore provides only:

- ``fit`` / ``is_fitted`` — its own mechanism fitting;
- ``graph`` / ``column_mapping`` — the structure attributes;
- ``_resolve_parameters(rng)`` — how ONE cascade's parameter set is
  resolved (e.g. one coherent posterior draw); default: the DGP itself
  (for backends without free parameters);
- ``_structural(node, parent_values, rng, n)`` on the resolved parameter
  set — one node's values (deterministic part + fresh noise, NaN-aware).

The per-node verbs of the pre-slimming protocol (``fit_node`` /
``response`` / ``draw_noise`` / ``structural`` / ``pick_parameters``) are
NOT part of this contract. Backends implement their own batching strategy
behind ``intervene`` (vectorized mechanism evaluation, closed-form
do-surgery, per-row calls — each backend's choice, benchmarked per
backend). All randomness enters through the caller's ``rng``.
"""

from __future__ import annotations

from typing import Hashable, Iterable

import networkx as nx
import numpy as np

from badgers.core.causal_graph import get_parents, ordered_descendants


def _as_node_list(nodes):
    """Normalize a node or iterable of nodes into a list."""
    if isinstance(nodes, (str, bytes)):
        return [nodes]
    try:
        return list(nodes)
    except TypeError:
        return [nodes]


def _normalize_values(nodes, values):
    """Validate/normalize the per-node pinned ``values`` of an intervention.

    Accepts a 1-D array (exactly one node) or a sequence with one per-row
    array per node; returns a list aligned with ``nodes`` or ``None``.
    """
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        if len(nodes) != 1:
            raise ValueError(
                "a 1-D values array requires exactly one node, "
                f"got {len(nodes)} nodes"
            )
        return [values]
    if values.ndim == 2 and len(nodes) == 1:
        return [values.ravel()]
    if len(values) != len(nodes):
        raise ValueError(
            "values must have one per-row array per node "
            f"({len(nodes)} nodes, got {len(values)} values)"
        )
    return list(values)


def _sample_nodes(evaluate_node, graph, column_mapping, n, rng):
    """Whole-graph ``sample`` as a topological cascade.

    ``evaluate_node(node, parent_values, rng, k)`` returns the node's
    values (deterministic part + fresh noise) for ``k`` rows; roots get
    ``parent_values`` of shape ``(n, 0)``.
    """
    out = np.zeros((n, len(graph.nodes)))
    for node in nx.topological_sort(graph):
        pcols = [column_mapping[p] for p in get_parents(graph, node)]
        out[:, column_mapping[node]] = evaluate_node(
            node, out[:, pcols], rng, n
        )
    return out


def _intervene_nodes(evaluate_node, graph, column_mapping, data_rows, nodes,
                     values, rng):
    """Whole-graph ``intervene``: Pearl surgery on the GIVEN rows.

    ``data_rows`` is the DATA of the selected rows (shape
    ``(n_rows, n_features)``) — NOT row indices. Writes ``values`` into
    the nodes' columns (``None`` keeps the current values — callers that
    pre-write their perturbation), then recomputes ALL descendants
    topologically through ``evaluate_node`` (pinned nodes stay pinned
    even if one is a descendant of another). Upstream and non-descendant
    columns and rows are untouched; NaN parents propagate through
    whatever the evaluator returns for them.
    """
    nodes = _as_node_list(nodes)
    if rng is None:
        raise ValueError(
            "intervene requires rng (descendants are recomputed with "
            "fresh noise)"
        )
    values = _normalize_values(nodes, values)
    if values is not None:
        for node, vals in zip(nodes, values, strict=True):
            data_rows[:, column_mapping[node]] = vals
    pinned = set(nodes)
    n = data_rows.shape[0]
    for child in ordered_descendants(graph, nodes):
        if child in pinned:
            continue
        pcols = [column_mapping[p] for p in get_parents(graph, child)]
        data_rows[:, column_mapping[child]] = evaluate_node(
            child, data_rows[:, pcols], rng, n
        )
    return data_rows


class DGP:
    """THE base class of the whole-graph DGP protocol (ADR-008).

    ``sample``/``intervene`` are implemented HERE, as a topological
    cascade walk; a backend subclass only supplies its mechanisms
    through the hooks documented in the module docstring.
    """

    #: The structural DAG (latent variables).
    graph: nx.DiGraph
    #: Node -> integer column index of its measurement.
    column_mapping: dict

    def fit(self, X: np.ndarray) -> "DGP":
        """Fit every node's mechanism from the data; return ``self``.

        A backend MUST override this (generators call ``fit`` on any
        backend passed via ``fit(dgp=...)``; unfitted backends are
        fitted lazily on the generate-time data).
        """
        raise NotImplementedError

    def is_fitted(self) -> bool:
        """True iff the backend can ``sample`` and ``intervene``.

        A backend MUST override this.
        """
        raise NotImplementedError

    # -- the per-cascade hooks a backend resolves -----------------------------

    def _resolve_parameters(self, rng=None):
        """Fitted parameter set for one cascade; default: this DGP.

        A backend with parameter uncertainty (e.g. Bayesian posteriors)
        overrides this to resolve ONE coherent set (e.g. one posterior
        draw, from ``rng``); the resolved object must provide
        ``graph``, ``column_mapping`` and ``_structural``.
        """
        return self

    def _eval_node(self, parameters, node, parent_values, rng, n):
        return parameters._structural(node, parent_values, rng, n)

    # -- the two whole-graph verbs (implemented here) --------------------------

    def sample(self, rng, n):
        """Sample ``n`` joint rows (one coherent parameter set per call).

        Returns an array of shape ``(n, len(graph.nodes))`` ordered by
        ``column_mapping``. Deterministic given the same ``rng`` state.
        """
        parameters = self._resolve_parameters(rng)
        return _sample_nodes(
            lambda node, pv, r, k: self._eval_node(parameters, node, pv, r, k),
            parameters.graph, parameters.column_mapping, n, rng,
        )

    def intervene(self, data_rows, nodes, values=None, *, rng=None):
        """Pearl surgery applied to GIVEN rows (one coherent parameter set).

        Semantics (the conformance contract, tested per backend):

        1. If ``values`` is given, overwrite each node's column (one
           per-row array of shape ``(n_rows,)`` per node, same order as
           ``nodes``); ``None`` keeps the current column values — callers
           that pre-write their perturbation use this.
        2. Recompute ALL descendants of ``nodes`` (topological order, the
           intervened nodes themselves excluded — pinned values stay pinned
           even if one intervened node is a descendant of another) with
           fresh noise drawn from ``rng``.

        Upstream and non-descendant columns and rows are untouched.
        Pre-existing NaNs in a recomputed descendant column are
        re-evaluated (a NaN parent propagates to the child; a NaN child
        with finite parents is recomputed to a finite value). The batched
        per-row strategy (all rows in one sweep) is the backend's private
        choice; the semantics do not change with it.

        Args:
            data_rows: the DATA of the selected rows, array of shape
                ``(n_rows, n_features)`` — NOT row indices; modified in
                place.
            nodes: one node or a list of nodes to intervene on.
            values: optional list of per-node column values.
            rng: NumPy generator (fresh descendant noise); required.

        Returns:
            The same ``data_rows`` array, with the intervention applied.
        """
        parameters = self._resolve_parameters(rng)
        return _intervene_nodes(
            lambda node, pv, r, k: self._eval_node(parameters, node, pv, r, k),
            parameters.graph, parameters.column_mapping, data_rows, nodes,
            values, rng,
        )