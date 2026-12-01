from collections.abc import Mapping, Sequence
from dataclasses import replace

from mbench.challenge.construction import (
    Candidate,
    FilterReason,
    HeldPair,
    Lookalike,
    LookalikeOrigin,
    Recorder,
    Room,
    SlotPoint,
    kept,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.core.folds.graph import ValueNode
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import CONFIG, refused
from tests.packs.base.pack import MAGNIFICATION, TELESCOPE
from tests.packs.base.values import EXTREME, HIGH, LOW

SCOPE = NodeId("scope")
# The backbone's last write on the pair, in its first session.
LAST_WRITE = SlotPoint(1, 0)
# A touch in the last of the default live sessions, 2 to 4, which leaves a
# conflict no untouched live session.
LAST_SESSION_TOUCH = SlotPoint(4, 0)


def _cell(
    versions: int,
    status: Status = Status.ANSWERABLE,
    lures: int = 0,
    mode: Mode = Mode.LATEST,
) -> ChallengeSpec:
    """The cell at hops 0, latest and answerable with no lures by default."""

    return ChallengeSpec(
        versions=versions,
        mode=mode,
        lures=lures,
        status=status,
        hops=0,
    )


def _dated(versions: int, status: Status = Status.ANSWERABLE) -> ChallengeSpec:
    """The dated cell at hops 0 with no lures."""

    return _cell(versions, status, mode=Mode.DATED)


def _candidate(
    *values: ValueClass,
    # How many sessions after the pair's last write the holder starts live,
    # from session 2 on: the ones a top-up may take.
    live_sessions: int = 3,
    # The slot point just after the base's last act on the entity, which a
    # conflict must follow where legality reads the relation.
    entity_touch: SlotPoint = LAST_WRITE,
    # The slot point just after each base READ of the pair, in order.
    reads: Sequence[SlotPoint] = (),
    contest_values: int = 2,
    writable: bool = True,
    # Whether a MUTATE writing it may be injected; as writable if unset.
    extendable: bool | None = None,
    askable: bool = True,
    nameable: bool = True,
    # Whether each of the backbone's lookalikes of the telescope is a lure.
    lookalikes: Sequence[bool] = (),
    # Whether a hop of its path reaches another entity besides the holder.
    forks: bool = False,
) -> Candidate:
    """A telescope's magnification at hops 0 holding the values in order."""

    chain = tuple(
        ValueNode(NodeId(f"value{number}"), value)
        for number, value in enumerate(values)
    )
    # The facts the rows read are set by hand, so the rest is arbitrary;
    # the room is one a backbone can leave, its last touch the latest of
    # the last write, the READs and the entity's.
    room = Room(
        LAST_WRITE,
        max((LAST_WRITE, entity_touch, *reads)),
        tuple(range(2, 2 + live_sessions)),
    )
    holder = HeldPair(
        SCOPE,
        TELESCOPE,
        MAGNIFICATION,
        chain,
        room=room,
        writable=writable,
        extendable=writable if extendable is None else extendable,
        askable=askable,
        reads=tuple(reads),
        # Every READ follows the one write, so closes the one window.
        read_windows=1 if reads else 0,
        contest_values=contest_values,
    )

    near = [NodeId(f"near{number}") for number in range(len(lookalikes))]
    # At hops 0 a lookalike's path ends on itself.
    backbone_lookalikes = tuple(
        Lookalike(entity, LookalikeOrigin.BACKBONE, lure, entity)
        for entity, lure in zip(near, lookalikes, strict=True)
    )

    return Candidate(
        SCOPE, TELESCOPE, nameable, holder, backbone_lookalikes, forks=forks
    )


def _judged(
    listed: Sequence[Candidate],
    spec: ChallengeSpec,
    asked: int | None = None,
) -> tuple[tuple[Candidate, ...], Mapping[FilterReason, int]]:
    """The candidates the filter keeps, and its refusals above 0 by reason."""

    # The latest version by default, as latest mode asks.
    recorder = Recorder()
    passed = kept(
        listed,
        spec,
        CONFIG.challenge,
        spec.versions - 1 if asked is None else asked,
        recorder,
    )

    return passed, refused(recorder.freeze(None))


def _refusal(
    candidate: Candidate,
    spec: ChallengeSpec,
    asked: int | None = None,
) -> FilterReason | None:
    """The one candidate's reason, or None if the filter keeps it."""

    passed, refusals = _judged([candidate], spec, asked)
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


def test_a_short_pair_whose_mutates_are_never_injected_has_no_room() -> None:
    # Written in the backbone, but by no step an injection may mirror.
    candidate = _candidate(LOW, extendable=False)

    assert _refusal(candidate, _cell(2)) is FilterReason.NO_ROOM_FOR_VERSIONS


def test_a_short_pair_with_fewer_later_sessions_than_missing_has_no_room() -> (
    None
):
    # Three versions are missing, and the core writes a pair once a session.
    candidate = _candidate(LOW, live_sessions=2)

    assert _refusal(candidate, _cell(4)) is FilterReason.NO_ROOM_FOR_VERSIONS


def test_a_short_pair_with_a_later_session_per_missing_version_is_kept() -> (
    None
):
    candidate = _candidate(LOW, live_sessions=3)

    assert _refusal(candidate, _cell(4)) is None


def test_a_pair_meeting_the_cell_is_kept_with_nothing_to_write_it() -> None:
    candidate = _candidate(LOW, HIGH, live_sessions=0, writable=False)

    assert _refusal(candidate, _cell(2)) is None


def test_a_gold_value_an_older_version_held_is_refused() -> None:
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _cell(3)) is FilterReason.GOLD_REPEATS_VERSION


def test_a_short_pair_asked_its_latest_is_not_judged_on_its_gold() -> None:
    # Gold is a top-up, which no earlier version holds.
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _cell(4)) is None


def test_dated_gold_an_older_version_held_is_refused() -> None:
    candidate = _candidate(LOW, HIGH, LOW, EXTREME)

    assert _refusal(candidate, _dated(4), asked=2) is (
        FilterReason.GOLD_REPEATS_VERSION
    )


def test_dated_gold_no_other_version_holds_is_kept() -> None:
    # The latest repeats an older value, but neither is asked.
    candidate = _candidate(LOW, HIGH, EXTREME, HIGH)

    assert _refusal(candidate, _dated(4), asked=0) is None


def test_dated_gold_a_later_version_holds_is_refused() -> None:
    # An answer naming the latest would otherwise score correct.
    candidate = _candidate(LOW, HIGH, EXTREME, LOW)

    assert _refusal(candidate, _dated(4), asked=0) is (
        FilterReason.GOLD_REPEATS_VERSION
    )


def test_a_short_pair_asked_a_backbone_version_is_judged_on_it() -> None:
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _dated(4), asked=0) is (
        FilterReason.GOLD_REPEATS_VERSION
    )


def test_a_version_a_top_up_writes_before_the_latest_is_kept() -> None:
    # The first top-up differs from every earlier version by its recipe, and
    # the second from it in turn.
    candidate = _candidate(LOW, HIGH)

    assert _refusal(candidate, _dated(4), asked=2) is None


def test_absent_gold_is_judged_as_under_answerable() -> None:
    # The source lure is the target, so its chain is the one read.
    candidate = _candidate(LOW, HIGH, EXTREME, LOW)

    assert _refusal(candidate, _dated(4, Status.ABSENT), asked=0) is (
        FilterReason.GOLD_REPEATS_VERSION
    )


def test_a_dated_conflict_is_not_judged_on_its_gold() -> None:
    # The version asked is the conflict, whose two values are new, though
    # the backbone's last value repeats its first.
    candidate = _candidate(LOW, HIGH, EXTREME, LOW)

    assert _refusal(candidate, _dated(4, Status.CONFLICTING), asked=3) is None


def test_a_conflict_with_two_values_and_a_session_left_is_kept() -> None:
    candidate = _candidate(LOW)

    assert _refusal(candidate, _cell(1, Status.CONFLICTING)) is None


def test_a_conflict_on_a_pair_meeting_the_cell_needs_one_session() -> None:
    # No top-up comes first, so the one live session is the conflict's.
    candidate = _candidate(LOW, HIGH, live_sessions=1)

    assert _refusal(candidate, _cell(2, Status.CONFLICTING)) is None


def test_a_conflict_with_no_untouched_live_session_has_no_room() -> None:
    # A READ of the pair in the last live session, sessions 2 to 4.
    candidate = _candidate(LOW, reads=(SlotPoint(4, 3),))

    assert _refusal(candidate, _cell(1, Status.CONFLICTING)) is (
        FilterReason.NO_ROOM_FOR_CONFLICT
    )


def test_a_conflict_after_top_ups_filling_the_later_sessions_has_no_room() -> (
    None
):
    # Two top-ups take the two later sessions, leaving none for the
    # conflict after them, though a top-up alone would have its room.
    candidate = _candidate(LOW, live_sessions=2)

    assert _refusal(candidate, _cell(3)) is None
    assert _refusal(candidate, _cell(3, Status.CONFLICTING)) is (
        FilterReason.NO_ROOM_FOR_CONFLICT
    )


def test_a_conflict_with_a_session_after_its_top_ups_is_kept() -> None:
    candidate = _candidate(LOW, live_sessions=3)

    assert _refusal(candidate, _cell(3, Status.CONFLICTING)) is None


def test_a_conflict_with_one_value_to_contest_to_has_no_room() -> None:
    candidate = _candidate(LOW, contest_values=1)

    assert _refusal(candidate, _cell(1, Status.CONFLICTING)) is (
        FilterReason.NO_ROOM_FOR_CONFLICT
    )


def test_a_conflict_on_a_pair_no_mutate_writes_has_no_room() -> None:
    # A once relation is one: no MUTATE writes it.
    candidate = _candidate(LOW, writable=False)

    assert _refusal(candidate, _cell(1, Status.CONFLICTING)) is (
        FilterReason.NO_ROOM_FOR_CONFLICT
    )


def test_the_conflict_row_ignores_an_answerable_cell() -> None:
    candidate = _candidate(
        LOW, entity_touch=LAST_SESSION_TOUCH, contest_values=0
    )

    assert _refusal(candidate, _cell(1)) is None


def test_a_conflicting_cell_is_never_judged_on_its_backbone_gold() -> None:
    # Gold is the conflict, whose values no earlier version holds.
    candidate = _candidate(LOW, HIGH, LOW)

    assert _refusal(candidate, _cell(3, Status.CONFLICTING)) is None


def test_more_backbone_lures_than_the_cell_holds_are_refused() -> None:
    candidate = _candidate(LOW, lookalikes=(True, True))

    assert _refusal(candidate, _cell(1, lures=1)) is (
        FilterReason.TOO_MANY_LURES
    )


def test_any_backbone_lure_is_refused_at_no_lures() -> None:
    candidate = _candidate(LOW, lookalikes=(True,))

    assert _refusal(candidate, _cell(1)) is FilterReason.TOO_MANY_LURES


def test_as_many_backbone_lures_as_the_cell_holds_are_kept() -> None:
    candidate = _candidate(LOW, lookalikes=(True, True))

    assert _refusal(candidate, _cell(1, lures=2)) is None


def test_fewer_backbone_lures_than_the_cell_holds_are_kept() -> None:
    # The rest are injected.
    candidate = _candidate(LOW, lookalikes=(True,))

    assert _refusal(candidate, _cell(1, lures=2)) is None


def test_a_lookalike_that_is_no_lure_is_not_counted() -> None:
    candidate = _candidate(LOW, lookalikes=(False, True, False))

    assert _refusal(candidate, _cell(1, lures=1)) is None


def test_a_named_entity_short_of_lures_no_recipe_injects_is_refused() -> None:
    candidate = replace(
        _candidate(LOW, lookalikes=(True,)), lures_injectable=False
    )

    assert _refusal(candidate, _cell(1, lures=2)) is (
        FilterReason.NO_LURE_RECIPE
    )


def test_a_cell_the_backbones_lures_meet_needs_no_lure_recipe() -> None:
    candidate = replace(
        _candidate(LOW, lookalikes=(True,)), lures_injectable=False
    )

    assert _refusal(candidate, _cell(1, lures=1)) is None


def test_no_lure_recipe_is_judged_before_room_for_a_conflict() -> None:
    candidate = replace(
        _candidate(LOW, entity_touch=LAST_SESSION_TOUCH), lures_injectable=False
    )

    assert _refusal(candidate, _cell(1, Status.CONFLICTING, lures=1)) is (
        FilterReason.NO_LURE_RECIPE
    )


def test_too_many_lures_is_judged_after_room_for_versions() -> None:
    candidate = _candidate(LOW, writable=False, lookalikes=(True,))

    assert _refusal(candidate, _cell(2)) is FilterReason.NO_ROOM_FOR_VERSIONS


def test_too_many_lures_is_judged_before_room_for_a_conflict() -> None:
    candidate = _candidate(
        LOW, entity_touch=LAST_SESSION_TOUCH, lookalikes=(True,)
    )

    assert _refusal(candidate, _cell(1, Status.CONFLICTING)) is (
        FilterReason.TOO_MANY_LURES
    )


def test_a_path_that_forks_is_refused() -> None:
    candidate = _candidate(LOW, forks=True)

    assert _refusal(candidate, _cell(1)) is FilterReason.PATH_FORKS


def test_a_forking_path_is_judged_after_every_other_row() -> None:
    # Gold repeats an older version, the last row before the fork's.
    candidate = _candidate(LOW, HIGH, LOW, forks=True)

    assert _refusal(candidate, _cell(3)) is FilterReason.GOLD_REPEATS_VERSION
