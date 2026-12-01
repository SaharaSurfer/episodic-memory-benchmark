import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from mbench.challenge.construction import (
    Anchor,
    ConstructionReport,
    FilterReason,
    NoCandidateLeft,
    Selector,
    Stratum,
    construct_challenge,
)
from mbench.challenge.draw import EvidencePosition
from mbench.challenge.spec import ChallengeSpec, Mode
from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    TWO_VERSIONS,
    built,
    judged,
    refused,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    FOCAL_LENGTH_PACK,
    PACK,
    Writer,
    focal_length_writer,
)
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNT_CODE,
    TELESCOPE,
)
from tests.packs.base.samplers import FOCAL_LENGTH
from tests.packs.base.values import (
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    SOUTH,
    FocalLength,
)

# Task seeds drawn per hash seed, and the hash seeds compared.
DETERMINISM_SEEDS = 20
HASH_SEEDS = ("1", "2")
# Task seeds over which a dated draw asks both a fresh and a repeated value.
DATED_SEEDS = 20

ROOT = Path(__file__).resolve().parents[2]

# Prints each task seed's drawn pair, one a line, for a fresh process to run.
DRAW_AND_PRINT = f"""
from tests.challenge.building import ONE_VERSION
from tests.challenge.test_construction import _drawn_pair, _three_telescopes
base = _three_telescopes()
for seed in range({DETERMINISM_SEEDS}):
    print(_drawn_pair(base, ONE_VERSION, seed))
"""


def _two_versions() -> tuple[Log, NodeId]:
    """A telescope whose magnification went from low to high in session 2."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    return writer.log, scope


def _drawn_pair(
    base: Log, spec: ChallengeSpec, task_seed: int, pack: LoadedPack = PACK
) -> tuple[ValueClass, str]:
    """The (mount code, relation) of the target the task seed draws."""

    challenge = built(base, spec, pack=pack, task_seed=task_seed)
    selector = challenge.target_spec.selector

    return selector.anchor.values[MOUNT_CODE], selector.relation


def _drawn(
    base: Log, spec: ChallengeSpec, seeds: int, pack: LoadedPack = PACK
) -> Counter[tuple[ValueClass, str]]:
    """How often each (mount code, relation) is drawn over the task seeds."""

    return Counter(_drawn_pair(base, spec, seed, pack) for seed in range(seeds))


def _judged_by_pair(
    base: Log, spec: ChallengeSpec, pack: LoadedPack = PACK
) -> dict[tuple[NodeId, str], FilterReason | None]:
    """Per pair listed on the base at hops 0, the filter's reason."""

    # At hops 0 the entity named holds the pair.
    return {
        (named, relation): reason
        for (named, _, relation), reason in judged(base, spec, pack).items()
    }


def _three_telescopes() -> Log:
    """Three telescopes installed in session 1: nine pairs of one value."""

    writer = Writer()
    for mount in (NORTH, SOUTH, EAST):
        writer.install(1, mount)

    return writer.log


def test_a_pair_of_two_versions_gives_its_latest_value_and_session() -> None:
    base, _ = _two_versions()

    challenge = built(base, TWO_VERSIONS, pack=CONDITION_UNASKED)

    assert challenge.target_spec.selector == Selector(
        Anchor(TELESCOPE, {MOUNT_CODE: NORTH}), MAGNIFICATION
    )
    assert challenge.evaluation_key.gold == HIGH
    assert challenge.evaluation_key.evidence == (2,)


def test_a_later_mention_of_the_gold_value_is_evidence_too() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 4)

    challenge = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED)

    assert challenge.evaluation_key.evidence == (2, 4)


def test_a_mention_of_an_older_value_is_not_evidence() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    # Re-says the low magnification, which is not gold.
    writer.read(scope, 2)
    writer.refocus(scope, 3, HIGH)

    challenge = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED)

    assert challenge.evaluation_key.evidence == (3,)


def test_with_no_injection_the_merged_log_is_the_base_and_its_fold() -> None:
    base, _ = _two_versions()

    challenge = built(base, TWO_VERSIONS, pack=CONDITION_UNASKED)

    assert challenge.injection_log == ()
    # The base with dates written on its sessions, and nothing else changed.
    assert replace(challenge.merged_log, sessions=base.sessions) == base
    assert challenge.g_noisy == fold_trace(base.records, PACK)


def test_a_candidate_is_refused_by_the_first_row_it_fails() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 1)

    refusals = built(writer.log, ONE_VERSION).report.refusals

    # The telescope's mount code and two lenses, and the camera's model,
    # which also fails the nameable row but is counted only as unaskable.
    assert refusals[FilterReason.NOT_ASKABLE] == 4
    # The camera's optics, askable on a type no question names.
    assert refusals[FilterReason.NOT_NAMEABLE] == 1


def test_a_gold_value_equal_to_an_older_one_is_refused() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.refocus(scope, 3, LOW)
    writer.refocus(scope, 4, HIGH)

    outcome = construct_challenge(
        writer.log, PACK, CONFIG, replace(ONE_VERSION, versions=4), 0
    )

    # The magnification's fourth value repeats its second. The other kept
    # pairs need more top-ups than the one built yet, so nothing is left.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.refusals[FilterReason.GOLD_REPEATS_VERSION] == 1


def test_dated_gold_is_judged_on_the_version_the_seed_asks() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.refocus(scope, 3, EXTREME)
    writer.refocus(scope, 4, HIGH)
    dated = replace(ONE_VERSION, versions=4, mode=Mode.DATED)

    refusals = {
        construct_challenge(
            writer.log, PACK, CONFIG, dated, seed
        ).report.refusals[FilterReason.GOLD_REPEATS_VERSION]
        for seed in range(DATED_SEEDS)
    }

    # The latest value repeats the second, but the first and third are
    # fresh: which the seed asks decides whether the pair is refused.
    assert refusals == {0, 1}


def test_the_report_counts_every_candidate_and_the_target_is_kept() -> None:
    writer = Writer()
    first = writer.install(1, mount=NORTH, magnification=LOW)
    writer.install(1, mount=SOUTH)
    writer.refocus(first, 2, EXTREME)

    challenge = built(writer.log, ONE_VERSION)
    selector = challenge.target_spec.selector

    # Six relations on each telescope, every one holding a value: three are
    # unaskable, and the first's magnification holds two values.
    assert challenge.report.candidates == 12
    assert refused(challenge.report) == {
        FilterReason.NOT_ASKABLE: 6,
        FilterReason.TOO_MANY_VERSIONS: 1,
    }
    # Every kept pair already holds the cell's one version.
    assert challenge.report.no_injection == 5
    # Any kept pair holding one value may be drawn, but no refused one.
    drawable = {
        (NORTH, MIRROR_SIZE),
        (NORTH, CONDITION),
        (SOUTH, MIRROR_SIZE),
        (SOUTH, MAGNIFICATION),
        (SOUTH, CONDITION),
    }
    assert (selector.anchor.values[MOUNT_CODE], selector.relation) in drawable


def test_pairs_with_no_room_for_the_cells_versions_are_refused() -> None:
    base, _ = _two_versions()

    outcome = construct_challenge(
        base, PACK, CONFIG, replace(ONE_VERSION, versions=4), 0
    )

    # Of two sessions, none follows the magnification's last write and one
    # the condition's, and no MUTATE writes the mirror size.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report == ConstructionReport(
        candidates=6,
        refusals={
            **dict.fromkeys(FilterReason, 0),
            FilterReason.NOT_ASKABLE: 3,
            FilterReason.NO_ROOM_FOR_VERSIONS: 3,
        },
        no_injection=0,
        stratum=None,
        span=None,
        dated_position=None,
    )


def _drawn_in_a_fresh_process(hash_seed: str) -> str:
    """Each task seed's drawn pair, one a line, under the hash seed given."""

    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", DRAW_AND_PRINT],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

    return done.stdout


def test_the_draw_does_not_depend_on_the_hash_seed() -> None:
    # One process hashes strings one way throughout, so set order can only
    # differ between processes.
    first, second = map(_drawn_in_a_fresh_process, HASH_SEEDS)

    # Nine pairs, so a draw that read set order would differ somewhere.
    assert len(set(first.splitlines())) > 1
    assert first == second


def test_a_relation_with_one_candidate_gets_half_the_tasks() -> None:
    writer = Writer()
    scopes = [writer.install(1, mount) for mount in (NORTH, SOUTH, EAST)]
    for scope in scopes:
        writer.repair(scope, 2)
    for scope in scopes[1:]:
        writer.refocus(scope, 2, HIGH)

    drawn = _drawn(writer.log, ONE_VERSION, 300)

    # Kept: three mirror sizes and the north magnification; every condition
    # and the other magnifications hold two values. Uniform over candidates
    # would give the magnification one task in four.
    rare = (NORTH, MAGNIFICATION)
    assert set(drawn) == {
        rare,
        *((mount, MIRROR_SIZE) for mount in (NORTH, SOUTH, EAST)),
    }
    assert 120 <= drawn[rare] <= 180


def test_a_candidate_is_placed_in_the_third_of_its_latest_value() -> None:
    writer = Writer()
    scopes = [writer.install(1, mount) for mount in (NORTH, SOUTH, EAST)]
    writer.refocus(scopes[0], 2, HIGH)
    writer.refocus(scopes[1], 2, HIGH)
    writer.refocus(scopes[2], 9, HIGH)

    # Only the magnifications hold two values. Of nine sessions, two are
    # last set in the first third and the east one in the last.
    drawn = _drawn(writer.log, TWO_VERSIONS, 400, CONDITION_UNASKED)

    # Placed by the first value, all three would share the first third,
    # and the east one would get a task in three, as uniform over them does.
    assert set(drawn) == {
        (mount, MAGNIFICATION) for mount in (NORTH, SOUTH, EAST)
    }
    assert 170 <= drawn[EAST, MAGNIFICATION] <= 230


def test_a_pair_whose_holder_is_retired_is_refused_at_the_filter() -> None:
    writer = Writer()
    standing = writer.install(1, NORTH, magnification=LOW)
    retired = writer.install(1, SOUTH)
    writer.refocus(standing, 2, HIGH)
    writer.retire(retired, 2)
    writer.refocus(standing, 3, EXTREME)

    judged = _judged_by_pair(writer.log, replace(ONE_VERSION, versions=3))

    # The south condition is one short with a session left, but no write
    # follows a retirement; the south magnification is two short with one
    # session it starts live.
    assert judged[retired, CONDITION] is FilterReason.NO_ROOM_FOR_VERSIONS
    assert judged[retired, MAGNIFICATION] is FilterReason.NO_ROOM_FOR_VERSIONS


def test_a_candidate_with_no_legal_placement_is_passed_for_the_next() -> None:
    writer = focal_length_writer()
    full = writer.install(1, NORTH)
    stuck = writer.install(1, SOUTH)
    # The north one steps up to 900 mm; the south one up and back down.
    for session, north, south in ((2, 700, 700), (3, 800, 600)):
        writer.refit(full, session, FocalLength(Decimal(north)))
        writer.refit(stuck, session, FocalLength(Decimal(south)))
    writer.refit(full, 4, FocalLength(Decimal(900)))
    # A later session the south focal length could take a top-up in.
    writer.read(stuck, 5)

    four = replace(ONE_VERSION, versions=4)
    judged = _judged_by_pair(writer.log, four, FOCAL_LENGTH_PACK)
    drawn = _drawn(writer.log, four, 30, FOCAL_LENGTH_PACK)

    # The south focal length is one short with sessions left, so the filter
    # keeps it, but its one step from 600 mm is back to 700 mm, which it
    # held: every seed that draws it ahead of the north focal length, which
    # needs nothing, fails it and goes on.
    assert judged[stuck, FOCAL_LENGTH] is None
    assert set(drawn) == {(NORTH, FOCAL_LENGTH)}


def test_the_report_holds_the_realised_stratum_and_the_no_injection_count() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 5, HIGH)
    writer.read(scope, 9)

    report = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED).report

    # Gold was written in session 5 of 9.
    assert report.stratum == Stratum(
        TELESCOPE, MAGNIFICATION, EvidencePosition.MIDDLE
    )
    assert report.no_injection == 1
