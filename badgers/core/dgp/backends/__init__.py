"""Backend modules for the DGP protocol.

The backend adapters for externally built causal models
(``GcmDGP`` for ``dowhy.gcm.StructuralCausalModel`` objects,
``PymcDGP`` for user-built PyMC models) are imported LAZILY
(PEP 562 ``__getattr__`` below) so that importing the core never pulls
their dependencies — the import-hygiene test
(``tests/core/test_import_hygiene.py``) pins that guarantee.

- ``GcmDGP`` (lazy, in ``gcm.py``): adapter for externally built
  ``dowhy.gcm.StructuralCausalModel`` objects (custom mechanisms
  included); needs the ``dowhy`` extra.
- ``PymcDGP`` (lazy, in ``pymc.py``): adapter for user-built
  PyMC causal models (one ``pm.Model``, full posterior); needs the
  ``pymc`` extra.
"""

_LAZY = {
    "GcmDGP": "badgers.core.dgp.backends.gcm",
    "PymcDGP": "badgers.core.dgp.backends.pymc",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(_LAZY[name])
        return getattr(module, name)
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY.keys()))
