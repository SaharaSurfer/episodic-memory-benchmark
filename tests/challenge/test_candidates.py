from mbench.challenge.construction import (
    Candidate,
    SlotPoint,
    candidates,
)
from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from tests.challenge.writer import PACK, Writer
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    TELESCOPE,
)
from tests.packs.base.values import HIGH, LOW, SOUTH


def _enumerated(writer: Writer) -> tuple[Candidate, ...]:
    """The candidates enumerated on the writer's log, in their order."""

    return candidates(writer.log, fold_trace(writer.log.records, PACK), PACK)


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
    assert listed[scope, MAGNIFICATION].holder.last_write == SlotPoint(2, 8)
    assert listed[scope, MIRROR_SIZE].holder.last_write == SlotPoint(1, 6)


def test_a_candidate_carries_the_base_sessions_after_its_last_write() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 3)
    writer.read(scope, 4)

    listed = _listed(writer)

    assert listed[scope, MAGNIFICATION].holder.live_sessions == (3, 4)
    assert listed[scope, CONDITION].holder.live_sessions == (2, 3, 4)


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

    assert listed[scope, MAGNIFICATION].holder.live_sessions == (2, 3)
    assert listed[scope, CONDITION].holder.live_sessions == ()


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
