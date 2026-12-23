"""Benchmark registrations for tabular missingness generators."""
from benchmarks.models import GeneratorBenchmark
from benchmarks.registry import register
from benchmarks.scenarios.tabular import SCENARIO_SMALL_BLOBS, SCENARIO_MEDIUM_BLOBS
from badgers.generators.tabular_data.missingness import (
    MissingCompletelyAtRandom,
    MissingNotAtRandom,
)

# NOTE: MissingAtRandom needs an explicit reference_columns mapping bound to
# the scenario's column count; it is not registered (any configuration is
# equivalent up to the mapping and shares MCAR's code path).

register(GeneratorBenchmark(
    generator_cls=MissingCompletelyAtRandom,
    name="MCAR",
    module_path="tabular_data.missingness",
    default_params={"percentage_missing": 0.1},
    scenarios=[SCENARIO_SMALL_BLOBS, SCENARIO_MEDIUM_BLOBS],
))

register(GeneratorBenchmark(
    generator_cls=MissingNotAtRandom,
    name="MNAR",
    module_path="tabular_data.missingness",
    default_params={"percentage_missing": 0.1},
    scenarios=[SCENARIO_SMALL_BLOBS, SCENARIO_MEDIUM_BLOBS],
))
