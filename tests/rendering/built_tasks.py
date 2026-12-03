from dataclasses import replace

from mbench.challenge.spec import Mode, Status
from mbench.task import TaskPlace
from tests.batches import SIMPLEST

BATCH_SEED = 7

# A cell whose tasks write a dated history with lures and a hop's path, the
# richest graphs the smallest number of sessions gives.
_DATED_HOP_LURES = replace(
    SIMPLEST,
    spec=replace(SIMPLEST.spec, versions=4, mode=Mode.DATED, lures=2, hops=1),
)

# A task of each status by name, each placed where it fills.
PLACES = {
    "answerable": TaskPlace(SIMPLEST, 1),
    "conflicting": TaskPlace(
        replace(
            SIMPLEST, spec=replace(SIMPLEST.spec, status=Status.CONFLICTING)
        ),
        1,
    ),
    "answerable-dated-hop-lures": TaskPlace(_DATED_HOP_LURES, 6),
    "absent-dated-hop-lures": TaskPlace(
        replace(
            _DATED_HOP_LURES,
            spec=replace(_DATED_HOP_LURES.spec, status=Status.ABSENT),
        ),
        1,
    ),
}
