from dataclasses import dataclass

from mbench.core.records.log import Log
from mbench.scenario.key import ScenarioKey
from mbench.startup import Benchmark
from mbench.task_builder import generate_backbone
from tools.graph_viewer.export import Export, ScenarioFacts, viewer_export
from tools.graph_viewer.timing import Step, Stopwatch


@dataclass(frozen=True)
class ScenarioExport:
    """A generated scenario's viewer export and the log it was made from."""

    log: Log
    export: Export


def scenario_export(
    benchmark: Benchmark, key: ScenarioKey, stopwatch: Stopwatch
) -> ScenarioExport:
    """The key's scenario exported, its level unchecked, generation timed."""

    config, pack = benchmark.config, benchmark.pack
    generation = stopwatch.timed(Step.BACKBONE, generate_backbone)
    log, _ = generation(key, pack, config.tiers)

    # A loaded pack has no name of its own, so the config gives it.
    facts = ScenarioFacts(
        pack=config.pack,
        seed=key.seed,
        num_sessions=key.num_sessions,
        levels=config.grid.num_sessions,
    )

    return ScenarioExport(log, viewer_export(log, pack, facts))
