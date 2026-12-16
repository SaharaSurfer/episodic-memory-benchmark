from collections.abc import Sequence
from pathlib import Path

from mbench.evaluation.run_directory import walk
from mbench.evaluation.units import Unit
from mbench.pass_run import complete_batch


def answered_units(
    batch: Path, run: Path, subjects: Sequence[str]
) -> list[Unit]:
    """The batch's units the run holds an answer file of, in walk order."""

    return [
        unit
        for task in walk(batch, complete_batch(batch), run, subjects)
        for unit, answered in task.units
        if answered
    ]
