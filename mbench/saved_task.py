from dataclasses import dataclass, fields
from enum import Enum, auto

from mbench.challenge.construction import EvaluationKey, TargetSpec
from mbench.config import Cell
from mbench.task import TaskParameters, TaskPlace, task_on
from mbench.task_builder import Task, UnfilledTask


class RebuildWay(Enum):
    """How a saved task is rebuilt, which decides what it is compared on."""

    # One draw on the backbone the task ended on: its redraws are skipped.
    QUICK = auto()
    # From the first backbone, redrawing as the batch did, up to as many
    # draws as it took: the metadata is compared too.
    FULL = auto()


@dataclass(frozen=True)
class Rebuild:
    """A way to rebuild a saved task: what to build, in up to how many draws."""

    way: RebuildWay
    parameters: TaskParameters
    draws: int


@dataclass(frozen=True)
class Metadata:
    """What identifies a saved task and rebuilds it."""

    cell: Cell
    # The task's index in its cell, from 0.
    index: int
    batch_seed: int
    task_seed: int
    # The scenario seed of the task's first backbone draw.
    first_scenario_seed: int
    # The scenario seed of its last draw, the backbone it was built on, so
    # one draw on it rebuilds the task without its redraws; None if no
    # backbone took the task.
    ended_on_scenario_seed: int | None
    # For an unfilled task, the cap it reached.
    backbone_draws: int

    @property
    def quick_rebuild(self) -> Rebuild:
        """One draw on the backbone the task ended on; a filled task's only."""

        if self.ended_on_scenario_seed is None:
            raise ValueError(
                "no quick rebuild: no backbone took the task, so it ended on"
                " none"
            )

        return Rebuild(
            RebuildWay.QUICK,
            task_on(self.cell, self.ended_on_scenario_seed, self.task_seed),
            1,
        )

    @property
    def full_rebuild(self) -> Rebuild:
        """From the first backbone, in up to as many draws as the task took."""

        # The saved draws, not the config's cap, so the way follows from the
        # metadata alone, and a task that now needs more draws differs.
        return Rebuild(
            RebuildWay.FULL,
            task_on(self.cell, self.first_scenario_seed, self.task_seed),
            self.backbone_draws,
        )


@dataclass(frozen=True)
class Comparands:
    """What a saved task is compared on of a filled rebuild."""

    target_spec: TargetSpec
    evaluation_key: EvaluationKey
    ended_on_scenario_seed: int
    backbone_draws: int

    @classmethod
    def of(cls, task: Task) -> "Comparands":
        """What the task is compared on."""

        return cls(
            target_spec=task.challenge.target_spec,
            evaluation_key=task.challenge.evaluation_key,
            ended_on_scenario_seed=task.draws[-1].generation.key.seed,
            backbone_draws=len(task.draws),
        )


class Agreement(Enum):
    """How a rebuild stands to the task saved."""

    MATCHES = auto()
    # Both filled, with some fields unequal.
    DIFFERS = auto()
    # Filled when saved, unfilled when rebuilt.
    NO_LONGER_BUILDS = auto()
    # Unfilled when saved, filled when rebuilt.
    NOW_BUILDS = auto()


@dataclass(frozen=True)
class Comparison:
    """How a rebuild stands to the task saved, and the fields it differs in."""

    agreement: Agreement
    # The names of each object's top-level fields the two hold unequal, in
    # field order; any only when they differ.
    target_spec: tuple[str, ...] = ()
    evaluation_key: tuple[str, ...] = ()
    # Compared under a full rebuild only.
    metadata: tuple[str, ...] = ()


# What a rebuild may be handed to a comparison as: a caller that keeps only
# the comparands, such as a cache, hands those.
type Rebuilt = Task | Comparands | UnfilledTask


@dataclass(frozen=True)
class SavedTask:
    """A task as read back from its file."""

    metadata: Metadata
    target_spec: TargetSpec
    evaluation_key: EvaluationKey

    def compare(self, rebuild: Rebuild, rebuilt: Rebuilt) -> Comparison:
        """How the task the rebuild gave stands to this one."""

        if isinstance(rebuilt, UnfilledTask):
            return Comparison(Agreement.NO_LONGER_BUILDS)
        comparands = (
            Comparands.of(rebuilt) if isinstance(rebuilt, Task) else rebuilt
        )

        target_spec = _differing(self.target_spec, comparands.target_spec)
        evaluation_key = _differing(
            self.evaluation_key, comparands.evaluation_key
        )
        # A quick rebuild takes one draw on the ended-on backbone, so only a
        # full one can tell of the draws.
        metadata = (
            tuple(
                name
                for name, saved, rebuilt_value in (
                    (
                        "ended_on_scenario_seed",
                        self.metadata.ended_on_scenario_seed,
                        comparands.ended_on_scenario_seed,
                    ),
                    (
                        "backbone_draws",
                        self.metadata.backbone_draws,
                        comparands.backbone_draws,
                    ),
                )
                if saved != rebuilt_value
            )
            if rebuild.way is RebuildWay.FULL
            else ()
        )
        if not (target_spec or evaluation_key or metadata):
            return Comparison(Agreement.MATCHES)

        return Comparison(
            Agreement.DIFFERS, target_spec, evaluation_key, metadata
        )


@dataclass(frozen=True)
class UnfilledSavedTask:
    """A task no backbone could take, as read back: its metadata only."""

    metadata: Metadata

    def compare(self, rebuild: Rebuild, rebuilt: Rebuilt) -> Comparison:
        """How the task the rebuild gave stands to this one."""

        # Unfilled again at the saved draws is the task as saved.
        if isinstance(rebuilt, UnfilledTask):
            return Comparison(Agreement.MATCHES)

        return Comparison(Agreement.NOW_BUILDS)


def document(
    batch_seed: int, place: TaskPlace, task: Task | UnfilledTask
) -> SavedTask | UnfilledSavedTask:
    """The batch's task at that place as it is saved: filled or unfilled."""

    parameters = task.parameters
    if parameters.cell != place.cell:
        raise ValueError(
            f"a task of another cell than its place's: {parameters.cell}"
        )

    metadata = Metadata(
        cell=place.cell,
        index=place.index,
        batch_seed=batch_seed,
        task_seed=parameters.task_seed,
        first_scenario_seed=parameters.key.seed,
        # As a rebuild is compared on, so a full rebuild of it matches.
        ended_on_scenario_seed=(
            Comparands.of(task).ended_on_scenario_seed
            if isinstance(task, Task)
            else None
        ),
        backbone_draws=len(task.draws),
    )

    # An unfilled task has its metadata only: the absence of the other two
    # is what marks it.
    if isinstance(task, Task):
        return SavedTask(
            metadata,
            task.challenge.target_spec,
            task.challenge.evaluation_key,
        )

    return UnfilledSavedTask(metadata)


def _differing[T: TargetSpec | EvaluationKey](
    saved: T, rebuilt: T
) -> tuple[str, ...]:
    """The names of the top-level fields the two hold unequal, in order."""

    return tuple(
        each.name
        for each in fields(saved)
        if getattr(saved, each.name) != getattr(rebuilt, each.name)
    )
