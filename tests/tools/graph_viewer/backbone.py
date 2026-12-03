from dataclasses import dataclass

from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG, load_benchmark
from tools.graph_viewer.export import Export
from tools.graph_viewer.scenario import scenario_export
from tools.graph_viewer.timing import Stopwatch

SEED = 0


@dataclass(frozen=True)
class Exported:
    """A log, the pack it was written over and the log's viewer export."""

    log: Log
    pack: LoadedPack
    export: Export


def generate_backbone() -> Exported:
    """Seed 0 of the committed config's pack at its first, smallest level."""

    benchmark = load_benchmark(COMMITTED_CONFIG)
    key = ScenarioKey(SEED, benchmark.config.grid.num_sessions[0])

    scenario = scenario_export(benchmark, key, Stopwatch())

    return Exported(scenario.log, benchmark.pack, scenario.export)
