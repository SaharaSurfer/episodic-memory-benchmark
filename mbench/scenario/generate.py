from mbench.config import BenchmarkConfig
from mbench.core.log_builder import LogBuilder
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed
from mbench.packs.spec import LoadedPack
from mbench.scenario.calendar import plan_calendar
from mbench.scenario.choosers import Chooser, ChooserLog
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport, SessionReport


def generate(
    key: ScenarioKey,
    pack: LoadedPack,
    config: BenchmarkConfig,
    chooser: Chooser,
) -> tuple[Log, ChooserLog, GenerationReport]:
    """The base log, chooser log and generation report the key decides."""

    tiers = config.tiers
    calendar = tuple(enumerate(plan_calendar(key, tiers), start=1))

    # The world starts empty; only the session table is known up front.
    builder = LogBuilder(
        pack,
        id_seed=fork_seed(key.seed, "ids"),
        sessions={index: SessionRow(index, tier) for index, tier in calendar},
    )

    report = GenerationReport(
        key=key,
        sessions=tuple(
            SessionReport(index, tier, tiers.band(tier))
            for index, tier in calendar
        ),
    )

    # No intent is started, so the chooser is never asked and logs nothing.
    return builder.log, ChooserLog(), report
