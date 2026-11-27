from dataclasses import dataclass

from mbench.config import load_config
from mbench.core.records.log import Log
from mbench.packs.loader import load
from mbench.packs.lookup import find_pack
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tools.graph_viewer.__main__ import COMMITTED_CONFIG
from tools.graph_viewer.export import Export, ScenarioFacts, viewer_export

PACK = "finance"
SEED = 0


@dataclass(frozen=True)
class Backbone:
    """A generated backbone, the pack it was generated over and its export."""

    log: Log
    pack: LoadedPack
    export: Export


def generate_backbone() -> Backbone:
    """Seed 0 of the finance pack at the committed config's smallest level."""

    # The config gives the tiers and the levels; the pack is named here, so
    # the tests stay on finance whatever pack the config moves to.
    config = load_config(COMMITTED_CONFIG)
    pack = load(find_pack(PACK))
    key = ScenarioKey(SEED, min(config.grid.num_sessions))

    log, _, _ = generate(key, pack, config.tiers, Uniform())
    facts = ScenarioFacts(
        pack=PACK,
        seed=key.seed,
        num_sessions=key.num_sessions,
        levels=config.grid.num_sessions,
    )

    return Backbone(log, pack, viewer_export(log, pack, facts))
