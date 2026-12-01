import pytest

from mbench.challenge.construction import (
    Candidate,
    SlotPoint,
    candidates,
)
from mbench.core.folds.graph import fold_trace
from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, Log, SessionRow
from mbench.packs.spec import LoadedPack
from tests.challenge.building import backbone_lookalike
from tests.challenge.writer import (
    CONDITION_CONTESTABLE,
    CONTESTABLE_SERIAL_PACK,
    LOOKALIKE_MAGNIFICATION_ASKED,
    LOOKALIKE_PACK,
    PACK,
    SERIAL,
    Writer,
)
from tests.packs.base.behaviour import LOGBOOK
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    OBSERVATORY,
    OPTICS,
    TELESCOPE,
)
from tests.packs.base.values import (
    A1,
    A2,
    B1,
    C9,
    EXTREME,
    HIGH,
    LOW,
    SERIALS,
    SOUTH,
    Serial,
)


def _enumerated(writer: Writer) -> tuple[Candidate, ...]:
    """The candidates enumerated on the writer's log, in their order."""

    return _enumerated_on(writer.log, writer.pack)


def _enumerated_on(log: Log, pack: LoadedPack) -> tuple[Candidate, ...]:
    """The candidates enumerated on the log under the pack, in their order."""

    return candidates(log, fold_trace(log.records, pack), pack, hops=0)


def _listed(writer: Writer) -> dict[tuple[NodeId, str], Candidate]:
    """The candidates enumerated on the writer's log, by held pair."""

    return {
        (candidate.holder.entity, candidate.holder.relation): candidate
        for candidate in _enumerated(writer)
    }


def test_candidates_are_listed_by_creation_then_declared_relation() -> None:
    writer = Writer()
    first = writer.install(1, magnification=LOW)
    second = writer.install(1, SOUTH)
    # A later write on the first leaves it first: creation orders them.
    writer.refocus(first, 2, HIGH)

    listed = [
        (candidate.holder.entity, candidate.holder.relation)
        for candidate in _enumerated(writer)
    ]

    # Every relation of a telescope holds a value from its install.
    relations = list(PACK.entity_types[TELESCOPE].relations)
    assert listed == [(first, relation) for relation in relations] + [
        (second, relation) for relation in relations
    ]


def test_at_hops_0_the_named_entity_holds_the_pair() -> None:
    writer = Writer()
    scope = writer.install(1)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    assert (candidate.named, candidate.named_type) == (scope, TELESCOPE)
    assert candidate.holder.type == TELESCOPE


def test_a_candidate_carries_the_point_after_its_pairs_last_base_write() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.install(2, SOUTH)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 3)

    listed = _listed(writer)

    # An install makes seven records, its event and six disclosures, so
    # session 2's refocus takes seqs 7 and 8 after the second install's.
    # The read in session 3 re-states the magnification but writes nothing.
    assert listed[scope, MAGNIFICATION].holder.room.last_write == SlotPoint(
        2, 8
    )
    assert listed[scope, MIRROR_SIZE].holder.room.last_write == SlotPoint(1, 6)


def test_a_candidate_carries_the_base_sessions_after_its_last_write() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 3)
    writer.read(scope, 4)

    listed = _listed(writer)

    assert listed[scope, MAGNIFICATION].holder.room.live_sessions == (3, 4)
    assert listed[scope, CONDITION].holder.room.live_sessions == (2, 3, 4)


def test_a_candidate_counts_only_the_sessions_its_holder_starts_live() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2)
    # Retired partway through session 3, so it starts the session live.
    writer.retire(scope, 3)
    # Another telescope only runs the log on to sessions 4 and 5, which the
    # retired one doesn't start live.
    writer.refocus(writer.install(4, SOUTH), 5, HIGH)

    listed = _listed(writer)

    assert listed[scope, MAGNIFICATION].holder.room.live_sessions == (2, 3)
    assert listed[scope, CONDITION].holder.room.live_sessions == ()


def test_a_candidate_last_touched_by_its_last_write_has_it_as_last_touch() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)

    room = _listed(writer)[scope, MAGNIFICATION].holder.room

    assert room.last_touch == room.last_write


def test_a_candidates_last_touch_follows_a_later_read_of_its_pair() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.read(scope, 3)

    room = _listed(writer)[scope, MAGNIFICATION].holder.room

    # A READ makes six records, its disclosures.
    assert room.last_touch == SlotPoint(3, 5)


def test_a_candidates_last_touch_follows_the_entity_if_legality_reads_it() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    listed = _listed(writer)
    refocused = listed[scope, MAGNIFICATION].holder.room.last_write

    # Legality reads the condition, which a conflict would seal, so the
    # refocus touching the telescope binds it; not the mirror size.
    assert listed[scope, CONDITION].holder.room.last_touch == refocused
    mirror_size = listed[scope, MIRROR_SIZE].holder.room
    assert mirror_size.last_touch == mirror_size.last_write


def test_a_candidate_knows_whether_a_mutate_can_write_its_pair() -> None:
    writer = Writer()
    scope = writer.install(1)

    listed = _listed(writer)

    assert listed[scope, MAGNIFICATION].holder.writable
    assert not listed[scope, MIRROR_SIZE].holder.writable


def test_a_candidate_carries_its_pairs_reads_and_the_windows_they_close() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.read(scope, 1)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 3)
    writer.read(scope, 4)

    listed = _listed(writer)
    magnification = listed[scope, MAGNIFICATION].holder
    mirror_size = listed[scope, MIRROR_SIZE].holder

    # An install makes seven records and a READ six, its disclosures, so
    # session 1's READ takes seqs 7 to 12 and each later one 0 to 5.
    reads = (SlotPoint(1, 12), SlotPoint(3, 5), SlotPoint(4, 5))
    assert magnification.reads == reads
    # The install's value is read once, the refocus's twice.
    assert magnification.read_windows == 2
    # Nothing writes the mirror size after the install, so its three READs
    # all close the one window after it.
    assert (mirror_size.reads, mirror_size.read_windows) == (reads, 1)


def test_a_near_entity_with_another_value_on_the_asked_relation_is_a_lure() -> (
    None
):
    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    twin = writer.install(2, A2, magnification=HIGH)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    assert candidate.lookalikes == (backbone_lookalike(twin, lure=True),)
    assert candidate.lures == (backbone_lookalike(twin, lure=True),)


def test_every_entity_near_the_named_one_is_a_lookalike_and_no_far_one() -> (
    None
):
    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    first = writer.install(2, B1, magnification=HIGH)
    writer.install(2, C9, magnification=HIGH)
    second = writer.install(3, A2, magnification=EXTREME)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    # In the base log's order of creation, not their codes'.
    assert candidate.lookalikes == (
        backbone_lookalike(first, lure=True),
        backbone_lookalike(second, lure=True),
    )


def test_a_lookalike_sharing_the_asked_relations_value_is_no_lure() -> None:
    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    twin = writer.install(2, A2, magnification=HIGH)

    listed = _listed(writer)

    # Every install writes a small mirror, so the two mirror sizes agree.
    assert listed[scope, MIRROR_SIZE].lookalikes == (
        backbone_lookalike(twin, lure=False),
    )
    assert listed[scope, MIRROR_SIZE].lures == ()


def test_a_lookalike_holding_any_value_the_pair_held_is_no_lure() -> None:
    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    # Its latest value is none the pair held, but its first is the pair's.
    twin = writer.install(2, A2, magnification=HIGH)
    writer.refocus(twin, 3, EXTREME)
    older = writer.install(3, B1, magnification=LOW)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    assert candidate.lookalikes == (
        backbone_lookalike(twin, lure=False),
        backbone_lookalike(older, lure=False),
    )


def test_a_lookalike_holding_nothing_on_the_asked_relation_is_no_lure() -> None:
    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    twin = writer.install(2, A2, magnification=None)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    assert candidate.lookalikes == (backbone_lookalike(twin, lure=False),)


def test_a_pair_is_contested_to_no_value_its_lures_hold() -> None:
    writer = Writer(LOOKALIKE_MAGNIFICATION_ASKED)
    scope = writer.install(1, A1, magnification=LOW)
    writer.install(1, A2, magnification=HIGH)

    candidate = _listed(writer)[scope, MAGNIFICATION]

    # A magnification takes one of three values; low is the pair's own and
    # high its lure's, which leaves one where a conflict needs two.
    assert candidate.holder.contest_values == 1


def test_a_command_with_no_record_leaves_every_candidate_as_it_was() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.read(scope, 2)
    # Last, a write of the magnification alone: the telescope's last touch,
    # which its condition's room reads, comes after its last READ.
    writer.refocus(scope, 3, HIGH)
    # A command accepted with no record, just after the install: it
    # writes, touches and READs nothing.
    silent = AcceptedCommand(
        ReadCommand(1, OBSERVATORY.name, LOGBOOK, scope), ()
    )
    log = writer.log
    install, *rest = log.accepted

    with_silent = Log((install, silent, *rest), log.sessions)

    assert _enumerated_on(with_silent, PACK) == _enumerated_on(log, PACK)


def test_a_session_holding_no_record_is_one_the_holder_starts_live() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.read(scope, 2)
    # Scenario generation gives the log a row for every session, so the
    # last may hold no record.
    log = writer.log
    longer = Log(log.accepted, {**log.sessions, 3: SessionRow(3)})

    (candidate,) = (
        candidate
        for candidate in _enumerated_on(longer, PACK)
        if candidate.holder.relation == MAGNIFICATION
    )

    assert candidate.holder.room.live_sessions == (2, 3)


def test_a_type_no_question_names_has_no_legal_near_edit() -> None:
    writer = Writer()
    camera = writer.attach(writer.install(1), 2)

    candidate = _listed(writer)[camera, OPTICS]

    assert candidate.legal_near_edit is False


@pytest.mark.parametrize(
    ("pack", "serial", "relation", "count"),
    [
        # No step sampler moves a mirror size, so it has no value to go to.
        pytest.param(PACK, None, MIRROR_SIZE, 0, id="no step sampler"),
        # Four serials are left, but a conflict takes two: the count stops.
        pytest.param(
            CONTESTABLE_SERIAL_PACK, SERIALS[0], SERIAL, 2, id="values left"
        ),
        # From observing, the observatory may send it for repair or retire it.
        pytest.param(
            CONDITION_CONTESTABLE, None, CONDITION, 2, id="status moves"
        ),
    ],
)
def test_a_pair_counts_up_to_two_values_to_contest_to(
    pack: LoadedPack, serial: Serial | None, relation: str, count: int
) -> None:
    writer = Writer(pack)
    scope = writer.install(1, serial=serial)

    candidate = _listed(writer)[scope, relation]

    assert candidate.holder.contest_values == count
