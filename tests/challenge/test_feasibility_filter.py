from collections.abc import Mapping, Sequence
from dataclasses import replace

from mbench.challenge.construction import (
    Candidate,
    FilterReason,
    HeldPair,
    Recorder,
    SlotPoint,
    kept,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import ValueNode
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import CONFIG
from tests.packs.base.pack import MAGNIFICATION, TELESCOPE
from tests.packs.base.values import HIGH, LOW

SCOPE = NodeId("scope")


def _cell(versions: int) -> ChallengeSpec:
    """The answerable, latest cell at hops 0 with no lures."""

    return ChallengeSpec(
        versions=versions,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    )


def _candidate(
    *values: ValueClass,
    later_sessions: int = 3,
    writable: bool = True,
    askable: bool = True,
    nameable: bool = True,
) -> Candidate:
    """A telescope's magnification at hops 0 holding the values in order."""

    chain = tuple(
        ValueNode(NodeId(f"value{number}"), value)
        for number, value in enumerate(values)
    )
    # The facts the rows read are set by hand, so the rest is arbitrary.
    holder = HeldPair(
        SCOPE,
        TELESCOPE,
        MAGNIFICATION,
        chain,
        last_write=SlotPoint(1, 0),
        live_sessions=tuple(range(2, 2 + later_sessions)),
        writable=writable,
        askable=askable,
        reads=(),
        read_windows=0,
    )

    return Candidate(SCOPE, TELESCOPE, nameable, holder)


def _judged(
    listed: Sequence[Candidate],
    spec: ChallengeSpec,
    numbers: ChallengeNumbers = CONFIG.challenge,
) -> tuple[tuple[Candidate, ...], Mapping[FilterReason, int]]:
    """The candidates the filter keeps, and its refusals by reason."""

    recorder = Recorder()
    passed = kept(listed, spec, numbers, recorder)

    return passed, recorder.freeze(None).refusals


def _refusal(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers = CONFIG.challenge,
) -> FilterReason | None:
    """The one candidate's reason, or None if the filter keeps it."""

    passed, refusals = _judged([candidate], spec, numbers)
    if passed:
        return None
    (reason,) = refusals

    return reason


def test_kept_candidates_stay_in_their_listed_order() -> None:
    low, high = _candidate(LOW), _candidate(HIGH)
    refused = _candidate(LOW, HIGH)

    passed, refusals = _judged([high, refused, low], _cell(1))

    assert passed == (high, low)
    assert refusals == {FilterReason.TOO_MANY_VERSIONS: 1}


def test_an_unaskable_relation_is_refused_before_an_unnamed_type() -> None:
    candidate = _candidate(LOW, askable=False, nameable=False)

    assert _refusal(candidate, _cell(1)) is FilterReason.NOT_ASKABLE


def test_a_type_no_question_names_is_refused() -> None:
    candidate = _candidate(LOW, nameable=False)

    assert _refusal(candidate, _cell(1)) is FilterReason.NOT_NAMEABLE


def test_a_pair_holding_more_values_than_the_cell_is_refused() -> None:
    candidate = _candidate(LOW, HIGH)

    assert _refusal(candidate, _cell(1)) is FilterReason.TOO_MANY_VERSIONS


def test_a_short_pair_no_mutate_writes_has_no_room() -> None:
    candidate = _candidate(LOW, writable=False)

    assert _refusal(candidate, _cell(2)) is FilterReason.NO_ROOM_FOR_VERSIONS


def test_a_short_pair_with_fewer_later_sessions_than_missing_has_no_room() -> (
    None
):
    # Three versions are missing, and the core writes a pair once a session.
    candidate = _candidate(LOW, later_sessions=2)

    assert _refusal(candidate, _cell(4)) is FilterReason.NO_ROOM_FOR_VERSIONS


def test_a_short_pair_with_a_later_session_per_missing_version_is_kept() -> (
    None
):
    candidate = _candidate(LOW, later_sessions=3)

    assert _refusal(candidate, _cell(4)) is None


def test_a_short_pair_missing_more_versions_than_update_slots_has_no_room() -> (
    None
):
    candidate = _candidate(LOW, later_sessions=5)
    two_slots = replace(CONFIG.challenge, update_slots=2)

    assert _refusal(candidate, _cell(4), two_slots) is (
        FilterReason.NO_ROOM_FOR_VERSIONS
    )


def test_a_short_pair_missing_as_many_versions_as_update_slots_is_kept() -> (
    None
):
    candidate = _candidate(LOW, later_sessions=5)
    three_slots = replace(CONFIG.challenge, update_slots=3)

    assert _refusal(candidate, _cell(4), three_slots) is None


def test_a_pair_meeting_the_cell_is_kept_with_nothing_to_write_it() -> None:
    candidate = _candidate(LOW, HIGH, later_sessions=0, writable=False)

    assert _refusal(candidate, _cell(2)) is None


def test_a_gold_value_an_older_version_held_is_refused() -> None:
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _cell(3)) is FilterReason.GOLD_REPEATS_VERSION


def test_a_short_pair_is_never_judged_on_its_gold() -> None:
    # Gold is a top-up, which no earlier version holds.
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _cell(4)) is None
