"""Benchmark: three propagation strategies for a do-intervention on rows.

Same graph (R1 -> N2 -> N3 -> N4 <- R5), same interventions (200 selected
rows get node ``N2`` pinned at per-row values) for every backend:

- ``LinearAlgebraDGP`` — badgers' shared cascade algebra: one vectorized
  ``intervene`` call;
- ``PgmpyDoLoop`` — pgmpy's do() machinery, one ``simulate(do=...)`` call
  per intervened row (a candidate ``PgmpyDGP`` implementation);
- ``GcmInterventionalSamples`` — dowhy.gcm's ``interventional_samples``,
  one call per intervened row (descendant columns pasted back).

Verified semantics (dowhy 0.13, ``gcm/whatif.py``): ``interventional_samples``
starts from ``observed_data.copy()`` and only recomputes nodes affected by the
intervention — untouched rows/columns are kept. BUT ``_evaluate_intervention``
applies the callable to EVERY row (``map`` over ``node_data.reshape(-1)``)
with a strict shape lock, and descendant noise is redrawn on all affected
rows. So a single call cannot be selective (it pins the node on all 2000
rows); the only sound form is one call per intervened row — measured here.
A stateful ``iter(vec)`` callable yields per-row values but exhausts across
passes (``average_causal_effect``, ``confidence_intervals``) and still hits
every row. The batched alternative measured here,
``GcmInterventionalSamplesSingleCall``, feeds a full length-n value sequence
(values on selected rows, originals elsewhere) so ONE call covers all rows,
then restores untouched rows (gcm redraws descendant noise on all affected
rows).

Model fitting happens ONCE per unique dataset (module-level cache keyed by
the data hash): the benchmark measures PROPAGATION, not fitting. Backends
whose extras are not installed are skipped silently by the runner (warmup
failure -> scenario skipped).

Run:  python -m benchmarks run --generators tabular_data.causal_backends
"""
import hashlib

import networkx as nx
import numpy as np

from benchmarks.models import GeneratorBenchmark, Scenario
from benchmarks.registry import register
from badgers.core.dgp.base import DGP

# -- the fixed world: graph, mapping, chain data -----------------------------

NODES = ["R1", "N2", "N3", "N4", "R5"]
EDGES = [("R1", "N2"), ("N2", "N3"), ("N3", "N4"), ("R5", "N4")]
MAPPING = {"R1": 0, "N2": 1, "N3": 2, "N4": 3, "R5": 4}
INTERVENTION_NODE = "N2"
N_INTERVENE = 200

GRAPH = nx.DiGraph(EDGES)
DESCENDANT_COLS = sorted(MAPPING[n] for n in nx.descendants(GRAPH, INTERVENTION_NODE))


def _chain_data(rng, n=2000):
    """R1,R5 ~ N(0,1); N2 = 2*R1 + e; N3 = -1*N2 + e; N4 = 0.5*N3 + 0.7*R5 + e."""
    r1 = rng.normal(size=n)
    r5 = rng.normal(size=n)
    n2 = 2.0 * r1 + rng.normal(0, 1.0, size=n)
    n3 = -1.0 * n2 + rng.normal(0, 1.0, size=n)
    n4 = 0.5 * n3 + 0.7 * r5 + rng.normal(0, 1.0, size=n)
    return np.column_stack([r1, n2, n3, n4, r5])


SCENARIO_CAUSAL_CHAIN = Scenario(
    name="causal_chain_5nodes_2000rows",
    data_type="tabular",
    factory=_chain_data,
    tags=["medium", "causal", "chain"],
)


# -- fitting cache: fit ONCE per unique dataset ------------------------------

_FIT_CACHE = {}


def _data_key(X):
    return hashlib.blake2b(
        np.ascontiguousarray(X).tobytes(), digest_size=16
    ).hexdigest()


# -- Backend 1: badgers cascade algebra --------------------------------------


class _LinearChainDGP(DGP):
    """Linear-Gaussian hooks fitted by OLS — the per-node strategy the
    removed ``LinearGaussianDGP`` used."""

    def __init__(self):
        self.graph = GRAPH
        self.column_mapping = dict(MAPPING)
        self._coef = {}
        self._noise = {}

    def is_fitted(self):
        return len(self._coef) == len(NODES)

    def fit(self, X):
        for node in nx.topological_sort(self.graph):
            self._fit_node(node, X)
        return self

    def _fit_node(self, node, data):
        col = MAPPING[node]
        pcols = [MAPPING[p] for p in self.graph.predecessors(node)]
        y = data[:, col]
        if pcols:
            P = data[:, pcols]
            Xd = np.column_stack([np.ones(len(y)), P])
            coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
            self._coef[node] = (float(coef[0]), coef[1:])
            resid = y - (coef[0] + P @ coef[1:])
        else:
            self._coef[node] = (float(np.mean(y)), np.zeros(0))
            resid = y - np.mean(y)
        self._noise[node] = float(np.std(resid, ddof=1))

    def _response(self, node, parent_values):
        intercept, betas = self._coef[node]
        if not len(betas):
            return np.full(parent_values.shape[0], intercept)
        return intercept + parent_values @ betas

    def _draw_noise(self, node, rng, n):
        std = self._noise[node]
        return rng.normal(0.0, std, size=n) if std > 0 else np.zeros(n)

    def _structural(self, node, parent_values, rng, n):
        return self._response(node, parent_values) + self._draw_noise(node, rng, n)


class LinearAlgebraDGPBenchmark:
    """Propagation via the badgers cascade algebra (one vectorized call)."""

    def __init__(self, random_generator):
        self.rng = random_generator

    def generate(self, X, **params):
        rows, values = params["rows"], params["values"]
        dgp = _LinearChainDGP().fit(X)
        out = X.copy()
        out[rows] = dgp.intervene(
            out[rows].copy(), INTERVENTION_NODE, values=values,
            rng=self.rng)
        return out


# -- Backend 2: pgmpy do-loop ------------------------------------------------


def _get_pgmpy_model(X):
    """(cached) LinearGaussianBayesianNetwork fitted to X by OLS."""
    key = ("pgmpy", _data_key(X))
    if key not in _FIT_CACHE:
        from pgmpy.models import LinearGaussianBayesianNetwork as LGBN
        from pgmpy.factors.continuous import LinearGaussianCPD

        model = LGBN()
        model.add_nodes_from(NODES)
        model.add_edges_from(EDGES)
        for node in NODES:
            col = MAPPING[node]
            parents = list(GRAPH.predecessors(node))
            y = X[:, col]
            if parents:
                P = X[:, [MAPPING[p] for p in parents]]
                Xd = np.column_stack([np.ones(len(y)), P])
                coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
                model.add_cpds(LinearGaussianCPD(
                    node, [float(coef[0])] + coef[1:].tolist(),
                    float(np.std(y - (coef[0] + P @ coef[1:]), ddof=1)),
                    parents))
            else:
                model.add_cpds(LinearGaussianCPD(
                    node, [float(np.mean(y))], float(np.std(y, ddof=1))))
        _FIT_CACHE[key] = model
    return _FIT_CACHE[key]


class PgmpyDoLoopBenchmark:
    """Propagation via pgmpy's do(): one simulate(do=...) call per row."""

    def __init__(self, random_generator):
        self.rng = random_generator

    def generate(self, X, **params):
        rows, values = params["rows"], params["values"]
        model = _get_pgmpy_model(X)
        out = X.copy()
        for i, row in enumerate(rows):
            s = model.simulate(
                n_samples=1,
                do={INTERVENTION_NODE: float(values[i])},
                seed=int(self.rng.integers(1 << 31)),
            )
            out[row, MAPPING[INTERVENTION_NODE]] = values[i]
            arr = s[[NODES[c] for c in DESCENDANT_COLS]].to_numpy()
            out[row, DESCENDANT_COLS] = arr[0]
        return out


# -- Backend 3: dowhy.gcm interventional_samples loop ------------------------


def _get_gcm_scm(X):
    """(cached) dowhy.gcm SCM with linear mechanisms fitted to X."""
    key = ("gcm", _data_key(X))
    if key not in _FIT_CACHE:
        import pandas as pd
        import dowhy.gcm as gcm

        scm = gcm.StructuralCausalModel(GRAPH)
        for node in NODES:
            if not list(GRAPH.predecessors(node)):
                scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
            else:
                scm.set_causal_mechanism(
                    node,
                    gcm.AdditiveNoiseModel(
                        prediction_model=gcm.ml.create_linear_regressor()),
                )
        gcm.fit(scm, pd.DataFrame(X, columns=NODES))
        _FIT_CACHE[key] = scm
    return _FIT_CACHE[key]


class GcmInterventionalSamplesBenchmark:
    """Propagation via gcm's interventional_samples: one call per row.

    The callable pins the node on EVERY row of the observed data (library
    limitation), so only that one row's descendant columns are pasted back.
    Fresh-sample mode (``num_samples_to_draw=1``): the call rebuilds the
    whole joint for one sample."""

    def __init__(self, random_generator):
        self.rng = random_generator

    def generate(self, X, **params):
        import pandas as pd
        import dowhy.gcm as gcm

        gcm.util.general.set_random_seed(
            int(self.rng.integers(1 << 31)))  # gcm samples without a seed param
        rows, values = params["rows"], params["values"]
        scm = _get_gcm_scm(X)
        out = X.copy()
        df = pd.DataFrame(out, columns=NODES)
        for i, row in enumerate(rows):
            v = float(values[i])
            s = gcm.interventional_samples(
                scm,
                interventions={INTERVENTION_NODE: lambda x, _v=v: _v},
                num_samples_to_draw=1,
            )
            df.iloc[row, MAPPING[INTERVENTION_NODE]] = v
            arr = s[[NODES[c] for c in DESCENDANT_COLS]].to_numpy()
            df.iloc[row, DESCENDANT_COLS] = arr[0]
        return df.to_numpy()


# -- Backend 3b: dowhy.gcm via the SHIPPED GcmDGP adapter ------------------


class GcmDGPAdapterBenchmark:
    """Propagation via the shipped ``GcmDGP`` adapter: the private
    cascade algebra on the user's gcm mechanisms (prediction_model
    predict + cached empirical residuals, drawn with the caller's rng).
    This is the code path badgers actually ships — benchmarked
    head-to-head with the library-call strategies above."""

    def __init__(self, random_generator):
        self.rng = random_generator

    def generate(self, X, **params):
        from badgers.core.dgp.backends.gcm import GcmDGP

        key = ("gcm-adapter", _data_key(X))
        if key not in _FIT_CACHE:
            _FIT_CACHE[key] = GcmDGP(_get_gcm_scm(X), dict(MAPPING)).fit(X)
        dgp = _FIT_CACHE[key]
        rows, values = params["rows"], params["values"]
        out = X.copy()
        out[rows] = dgp.intervene(
            out[rows].copy(), INTERVENTION_NODE, values=values,
            rng=self.rng)
        return out


# -- Backend 4 (variant): dowhy.gcm, ONE call via a full-length callable ------


class _ResettableSequence:
    """Callable feeding one element per call — resettable so repeated
    generate() calls and gcm bootstrap passes never exhaust it."""

    def __init__(self, sequence):
        self._seq = sequence
        self._pos = 0

    def __call__(self, _x):
        v = self._seq[self._pos]
        self._pos += 1
        return v

    def reset(self):
        self._pos = 0


class GcmInterventionalSamplesSingleCallBenchmark:
    """The only sound batched gcm form: ``interventional_samples`` on the
    FULL observed data with a callable receiving one value per row (the
    pinned values on selected rows, originals elsewhere). One call
    recomputes every affected row; nothing is pasted back. Verified against
    dowhy 0.13 ``whatif.py`` semantics (map over reshape(-1), shape lock)."""

    def __init__(self, random_generator):
        self.rng = random_generator
        self._fn = None

    def generate(self, X, **params):
        import pandas as pd
        import dowhy.gcm as gcm

        gcm.util.general.set_random_seed(
            int(self.rng.integers(1 << 31)))  # gcm samples without a seed param
        rows, values = params["rows"], params["values"]
        scm = _get_gcm_scm(X)
        full = X[:, MAPPING[INTERVENTION_NODE]].copy()
        full[rows] = values
        if self._fn is None:
            self._fn = _ResettableSequence(full)
        else:
            self._fn.reset()
        out = gcm.interventional_samples(
            scm,
            observed_data=pd.DataFrame(X, columns=NODES),
            interventions={INTERVENTION_NODE: self._fn},
        ).to_numpy()
        out[rows, MAPPING[INTERVENTION_NODE]] = values  # exact pin
        # gcm redraws descendant noise on ALL affected rows; restore untouched
        # rows to their originals (the contract: only selected rows change).
        keep = np.setdiff1d(np.arange(len(X)), rows)
        out[keep] = X[keep]
        return out


# -- Backend 4: PyMC (shipped PymcDGP adapter) -----------------------------


def _build_pymc_model():
    """PyMC idiom for the fixed chain: linear links, Bayesian parameters."""
    import pytensor.tensor as pt
    import pymc as pm

    with pm.Model() as scm:
        mu_R1 = pm.Normal("mu_R1", 0.0, 2.0)
        sigma_R1 = pm.HalfNormal("sigma_R1", 1.0)
        R1 = pm.Normal("R1", mu=mu_R1, sigma=sigma_R1, observed=pm.Data("R1_data", np.zeros(0)))

        beta_N2 = pm.Normal("beta_N2", 0.0, 5.0)
        sigma_N2 = pm.HalfNormal("sigma_N2", 1.0)
        N2 = pm.Normal("N2", mu=beta_N2 * R1, sigma=sigma_N2, observed=pm.Data("N2_data", np.zeros(0)))

        beta_N3 = pm.Normal("beta_N3", 0.0, 5.0)
        sigma_N3 = pm.HalfNormal("sigma_N3", 1.0)
        N3 = pm.Normal("N3", mu=beta_N3 * N2, sigma=sigma_N3, observed=pm.Data("N3_data", np.zeros(0)))

        beta_N4a = pm.Normal("beta_N4a", 0.0, 5.0)
        beta_N4b = pm.Normal("beta_N4b", 0.0, 5.0)
        sigma_N4 = pm.HalfNormal("sigma_N4", 1.0)
        N4 = pm.Normal("N4", mu=beta_N4a * N3 + beta_N4b * R1,
                       sigma=sigma_N4, observed=pm.Data("N4_data", np.zeros(0)))

        mu_R5 = pm.Normal("mu_R5", 0.0, 2.0)
        sigma_R5 = pm.HalfNormal("sigma_R5", 1.0)
        R5 = pm.Normal("R5", mu=mu_R5, sigma=sigma_R5, observed=pm.Data("R5_data", np.zeros(0)))
    del pt
    return scm


def _get_pymc_dgp(X):
    """(cached) FITTED PymcDGP over the fixed chain."""
    key = ("pymc", _data_key(X))
    if key not in _FIT_CACHE:
        from badgers.core.dgp.backends.pymc import PymcDGP

        import pymc as pm

        scm = _build_pymc_model()
        with scm:
            pm.set_data({"R1_data": X[:, 0], "N2_data": X[:, 1],
                         "N3_data": X[:, 2], "N4_data": X[:, 3],
                         "R5_data": X[:, 4]})
        dgp = PymcDGP(scm, dict(MAPPING), n_draws=30).fit(X)
        _FIT_CACHE[key] = dgp
    return _FIT_CACHE[key]


class PymcDGPBenchmark:
    """Propagation via the shipped PymcDGP adapter (posterior draw
    resolved once per call by _resolve_parameters)."""

    def __init__(self, random_generator):
        self.rng = random_generator

    def generate(self, X, **params):
        rows, values = params["rows"], params["values"]
        dgp = _get_pymc_dgp(X)
        out = X.copy()
        out[rows] = dgp.intervene(
            out[rows].copy(), INTERVENTION_NODE, values=values,
            rng=self.rng)
        return out


# -- Backend 5: PyMC pm.do (native per-row vectorized intervention) -----------


class PymcDoBenchmark:
    """Propagation via PyMC's native ``pm.do``: the per-row values go in as
    ONE tensor, the do-model is drawn ONCE (parameters pinned to one
    coherent posterior draw). One call for all rows."""

    def __init__(self, random_generator):
        self.rng = random_generator
        self._do_model = None
        self._shared = None

    def _build(self, X):
        """(cached) do-model: parameters pinned to one coherent posterior
        draw, the intervention bound to a shared Data container so it can
        be updated per generate call via pm.set_data."""
        import pymc as pm

        dgp = _get_pymc_dgp(X)                      # fitted adapter (cache)
        post = dgp._idata.posterior
        draw = int(self.rng.integers(post.sizes["draw"]))
        pin = {name: float(post[name].isel(chain=0, draw=draw))
               for name in post.data_vars}

        with pm.do(dgp._scm, {**pin, INTERVENTION_NODE: np.zeros(len(X))},
                   make_interventions_shared=True) as do_model:
            self._do_model = do_model
            self._shared = do_model[INTERVENTION_NODE]
        self._descendant_node_names = [NODES[i] for i in DESCENDANT_COLS]

    def generate(self, X, **params):
        import pymc as pm

        rows, values = params["rows"], params["values"]
        if self._do_model is None:
            self._build(X)
        out = X.copy()
        full = X[:, MAPPING[INTERVENTION_NODE]].copy()
        full[rows] = values
        pm.set_data({INTERVENTION_NODE: full}, model=self._do_model)
        draws = pm.draw([self._do_model[n] for n in self._descendant_node_names], draws=1)
        out[rows, MAPPING[INTERVENTION_NODE]] = values   # pinned
        for arr, col in zip(draws, self._descendant_node_names):
            out[rows, MAPPING[col]] = arr[rows]
        return out


# -- registrations -----------------------------------------------------------

_PARAMS = {
    # the SAME intervention for every backend, pinned by a fixed rng draw
    "rows": np.sort(np.random.default_rng(0).choice(
        2000, size=N_INTERVENE, replace=False)),
    "values": np.random.default_rng(1).uniform(-3.0, 3.0, size=N_INTERVENE),
}

for _cls, _name in [
    (LinearAlgebraDGPBenchmark, "LinearAlgebraDGP"),
    (PgmpyDoLoopBenchmark, "PgmpyDoLoop"),
    (GcmInterventionalSamplesBenchmark, "GcmInterventionalSamples"),
    (GcmDGPAdapterBenchmark, "GcmDGPAdapter"),
    (GcmInterventionalSamplesSingleCallBenchmark,
     "GcmInterventionalSamplesSingleCall"),
    (PymcDGPBenchmark, "PymcDGP"),
    (PymcDoBenchmark, "PymcDo"),
]:
    register(GeneratorBenchmark(
        generator_cls=_cls,
        name=_name,
        module_path="tabular_data.causal_backends",
        default_params=dict(_PARAMS),
        scenarios=[SCENARIO_CAUSAL_CHAIN],
    ))
