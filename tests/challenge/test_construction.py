from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass, replace

import pytest

from mbench.challenge.construction import (
    Anchor,
    Challenge,
    ConstructionReport,
    EvaluationKey,
    FilterReason,
    NoCandidateLeft,
    Selector,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import parse_config
from mbench.core.folds.graph import fold_trace
from mbench.core.legality.replay import replay
from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.loader import load
from mbench.packs.spec import InitAction
from tests.benchmark_config import SMALL
from tests.packs.base.behaviour import LOGBOOK, SYNTHETIC_PACK
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MIRROR_SIZE,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import (
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    PINHOLE,
    SOUTH,
    MountCode,
)
from tests.packs.base.values import (
    SMALL as SMALL_MIRROR,
)

PACK = load(SYNTHETIC_PACK)
CONFIG = parse_config(SMALL)


def _cell(versions: int) -> ChallengeSpec:
    """The answerable, latest cell at hops 0 with no lures."""

    return ChallengeSpec(
        versions=versions,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    )


class _Writer:
    """A base log written by hand, every value named."""

    def __init__(self) -> None:
        self._builder = LogBuilder(PACK, id_seed=0)

    @property
    def log(self) -> Log:
        return self._builder.log

    def install(
        self,
        session: int,
        mount: MountCode = NORTH,
        magnification: ValueClass = LOW,
    ) -> NodeId:
        action = PACK.action_types[INSTALL_TELESCOPE]
        assert isinstance(action, InitAction)
        writes = {
            **action.fixes,
            MOUNT_CODE: mount,
            MIRROR_SIZE: SMALL_MIRROR,
            MAGNIFICATION: magnification,
        }
        command = InitCommand(
            session, ASTRONOMER.name, INSTALL_TELESCOPE, writes=writes
        )
        (event, *_) = self._commit(command).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def attach(self, scope: NodeId, session: int) -> NodeId:
        command = InitCommand(
            session,
            ASTRONOMER.name,
            ATTACH_CAMERA,
            writes={MODEL: PINHOLE},
            links={MOUNTED_ON: scope},
        )
        (event, *_) = self._commit(command).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def refocus(
        self, scope: NodeId, session: int, magnification: ValueClass
    ) -> None:
        command = MutateCommand(
            session,
            ASTRONOMER.name,
            REFOCUS_TELESCOPE,
            referent=scope,
            value=magnification,
        )
        self._commit(command)

    def read(self, scope: NodeId, session: int) -> None:
        self._commit(
            ReadCommand(session, OBSERVATORY.name, LOGBOOK, entity=scope)
        )

    def _commit(
        self, command: InitCommand | MutateCommand | ReadCommand
    ) -> AcceptedCommand:
        run = self._builder.dry_run()
        outcome = run.decide(command)
        assert isinstance(outcome, AcceptedCommand), outcome
        self._builder.commit(run)

        return outcome


def _two_versions() -> tuple[Log, NodeId]:
    """A telescope whose magnification went from low to high in session 2."""

    writer = _Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    return writer.log, scope


def _built(base: Log, spec: ChallengeSpec) -> Challenge:
    """The challenge built on the base log, failing if none is."""

    outcome = construct_challenge(base, PACK, CONFIG, spec, 0)
    assert isinstance(outcome, Challenge), outcome

    return outcome


def _reachable(value: object) -> Iterator[object]:
    """The value and everything it holds, through fields and containers."""

    yield value

    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _reachable(getattr(value, field.name))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _reachable(key)
            yield from _reachable(item)
    elif isinstance(value, tuple | list | set | frozenset):
        for item in value:
            yield from _reachable(item)


def test_a_pair_of_two_versions_gives_its_latest_value_and_session() -> None:
    base, _ = _two_versions()

    challenge = _built(base, _cell(versions=2))

    assert challenge.target_spec.selector == Selector(
        Anchor(TELESCOPE, {MOUNT_CODE: NORTH}), MAGNIFICATION
    )
    assert challenge.evaluation_key == EvaluationKey(gold=HIGH, evidence=(2,))


def test_a_later_mention_of_the_gold_value_is_evidence_too() -> None:
    writer = _Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 4)

    challenge = _built(writer.log, _cell(versions=2))

    assert challenge.evaluation_key.evidence == (2, 4)


def test_a_mention_of_an_older_value_is_not_evidence() -> None:
    writer = _Writer()
    scope = writer.install(1, magnification=LOW)
    # Re-says the low magnification, which is not gold.
    writer.read(scope, 2)
    writer.refocus(scope, 3, HIGH)

    challenge = _built(writer.log, _cell(versions=2))

    assert challenge.evaluation_key.evidence == (3,)


def test_nothing_the_target_spec_holds_is_the_gold_value() -> None:
    base, _ = _two_versions()

    challenge = _built(base, _cell(versions=2))
    gold = challenge.evaluation_key.gold

    # The walk finds gold where it is held, so its absence below means it.
    assert gold in _reachable(challenge.evaluation_key)
    assert gold not in _reachable(challenge.target_spec)


def test_with_no_injection_the_merged_log_is_the_base_and_its_fold() -> None:
    base, _ = _two_versions()

    challenge = _built(base, _cell(versions=2))

    assert challenge.injection_log == ()
    assert challenge.merged_log is base
    assert challenge.g_noisy == fold_trace(base.records, PACK)
    # Trivial while the merged log is the base, but not once writes merge in.
    assert replay(challenge.merged_log, PACK) is None


def test_a_candidate_is_refused_by_the_first_row_it_fails() -> None:
    writer = _Writer()
    scope = writer.install(1)
    writer.attach(scope, 1)

    refusals = _built(writer.log, _cell(versions=1)).report.refusals

    # The telescope's mount code and two lenses, and the camera's model,
    # which also fails the nameable row but is counted only as unaskable.
    assert refusals[FilterReason.NOT_ASKABLE] == 4
    # The camera's optics, askable on a type no question names.
    assert refusals[FilterReason.NOT_NAMEABLE] == 1


def test_a_gold_value_equal_to_an_older_one_is_refused() -> None:
    writer = _Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.refocus(scope, 3, LOW)
    writer.refocus(scope, 4, HIGH)

    outcome = construct_challenge(writer.log, PACK, CONFIG, _cell(4), 0)

    # The telescope's other askable pairs hold one value, short of four, and
    # top-ups are not built yet, so nothing is left.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.refusals == {
        FilterReason.NOT_ASKABLE: 3,
        FilterReason.GOLD_REPEATS_VERSION: 1,
    }


def test_the_report_counts_every_candidate_and_the_target_is_kept() -> None:
    writer = _Writer()
    first = writer.install(1, mount=NORTH, magnification=LOW)
    writer.install(1, mount=SOUTH)
    writer.refocus(first, 2, EXTREME)

    challenge = _built(writer.log, _cell(1))
    selector = challenge.target_spec.selector

    # Six relations on each telescope, every one holding a value: three are
    # unaskable, and the first's magnification holds two values.
    assert challenge.report == ConstructionReport(
        candidates=12,
        refusals={
            FilterReason.NOT_ASKABLE: 6,
            FilterReason.TOO_MANY_VERSIONS: 1,
        },
    )
    # Any kept pair holding one value may be drawn, but no refused one.
    kept = {
        (NORTH, MIRROR_SIZE),
        (NORTH, CONDITION),
        (SOUTH, MIRROR_SIZE),
        (SOUTH, MAGNIFICATION),
        (SOUTH, CONDITION),
    }
    assert (selector.anchor.values[MOUNT_CODE], selector.relation) in kept


def test_pairs_short_of_the_cells_versions_are_passed_over_unrefused() -> None:
    base, _ = _two_versions()

    outcome = construct_challenge(base, PACK, CONFIG, _cell(versions=4), 0)

    # Only the unaskable pairs are refused: the rest await top-ups.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report == ConstructionReport(
        candidates=6, refusals={FilterReason.NOT_ASKABLE: 3}
    )


def test_equal_inputs_give_equal_challenges() -> None:
    base, _ = _two_versions()
    again, _ = _two_versions()

    first = construct_challenge(base, PACK, CONFIG, _cell(2), task_seed=7)
    second = construct_challenge(again, PACK, CONFIG, _cell(2), task_seed=7)

    assert first == second


@pytest.mark.parametrize(
    ("spec", "axis"),
    [
        (replace(_cell(2), mode=Mode.DATED), "mode"),
        (replace(_cell(2), lures=1), "lures"),
        (replace(_cell(2), hops=1), "hops"),
        (replace(_cell(2), status=Status.CONFLICTING), "status"),
        (replace(_cell(2), status=Status.ABSENT), "status"),
    ],
)
def test_a_cell_not_built_yet_is_refused_naming_its_axis(
    spec: ChallengeSpec, axis: str
) -> None:
    base, _ = _two_versions()

    with pytest.raises(NotImplementedError, match=axis):
        construct_challenge(base, PACK, CONFIG, spec, 0)
