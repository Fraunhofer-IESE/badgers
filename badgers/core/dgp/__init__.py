"""Whole-graph, backend-agnostic data generation process (DGP).

Public surface (ADR-008, v0.2.0):

- ``DGP`` — the whole-graph protocol: ``fit(X)`` / ``sample(rng, n)`` /
  ``intervene(rows, nodes, values, rng)`` plus ``graph`` and
  ``column_mapping``. The per-node verbs of the pre-slimming protocol
  (``fit_node``/``response``/``draw_noise``/``structural``/
  ``pick_parameters``) are no longer part of the contract — each backend
  implements its own per-node decomposition and batched per-row
  intervention strategy privately;
- ``backends`` — the concrete backend modules
  (``badgers.core.dgp.backends``);
- ``ordered_descendants`` — topological descendant walk (in
  ``badgers.core.causal_graph``).

Badgers owns NO causal mechanism of its own: a concrete SCM engine
(fitted mechanisms, noise laws, posterior draws) is always provided by a
backend under ``badgers.core.dgp.backends`` (DoWhy/gcm, PyMC, pgmpy).
Those heavy libraries are imported lazily **inside those modules**; they
are never imported by this package. There is no default backend — a
missing ``dgp=`` is a hard error.
"""

from badgers.core.causal_graph import ordered_descendants
from badgers.core.dgp.base import DGP

__all__ = [
    "DGP",
    "ordered_descendants",
]
