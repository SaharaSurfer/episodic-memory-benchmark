from dataclasses import dataclass

from mbench.core.records.log import Log
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.startup import Benchmark
from tools.graph_viewer.export import Export, ScenarioFacts, viewer_export


@dataclass(frozen=True)
class ScenarioExport:
    """A generated scenario's viewer export and the log it was made from."""

    log: Log
    export: Export


def scenario_export(benchmark: Benchmark, key: ScenarioKey) -> ScenarioExport:
    """The key's scenario exported, its level not checked against the config."""

    config, pack = benchmark.config, benchmark.pack
    log, _, _ = generate(key, pack, config.tiers, Uniform())

    # A loaded pack has no name of its own, so the config gives it.
    facts = ScenarioFacts(
        pack=config.pack,
        seed=key.seed,
        num_sessions=key.num_sessions,
        levels=config.grid.num_sessions,
    )

    return ScenarioExport(log, viewer_export(log, pack, facts))
