from dataclasses import dataclass

from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG, load_benchmark
from tools.graph_viewer.export import Export
from tools.graph_viewer.scenario import scenario_export

SEED = 0


@dataclass(frozen=True)
class Backbone:
    """A generated backbone, the pack it was generated over and its export."""

    log: Log
    pack: LoadedPack
    export: Export


def generate_backbone() -> Backbone:
    """Seed 0 of the committed config's pack at its smallest level."""

    benchmark = load_benchmark(COMMITTED_CONFIG)
    key = ScenarioKey(SEED, min(benchmark.config.grid.num_sessions))

    scenario = scenario_export(benchmark, key)

    return Backbone(scenario.log, benchmark.pack, scenario.export)
