import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import pytest

from mbench.challenge.construction import (
    Anchor,
    Challenge,
    ConstructionReport,
    EvaluationKey,
    FilterReason,
    NoCandidateLeft,
    Recorder,
    Selector,
    Stratum,
    candidates,
    construct_challenge,
    kept,
)
from mbench.challenge.draw import EvidencePosition
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import parse_config
from mbench.core.folds.graph import fold_trace
from mbench.core.legality.replay import replay
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack
from tests.benchmark_config import SMALL
from tests.challenge.writer import CONDITION_UNASKED, PACK, Writer
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNT_CODE,
    TELESCOPE,
)
from tests.packs.base.values import (
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    SOUTH,
)

CONFIG = parse_config(SMALL)

# Task seeds drawn per determinism check, and the hash seeds compared.
DETERMINISM_SEEDS = 20
HASH_SEEDS = ("1", "2")

ROOT = Path(__file__).resolve().parents[2]

# Prints each task seed's drawn pair, one a line, for a fresh process to run.
DRAW_AND_PRINT = f"""
from tests.challenge.test_construction import (
    _cell, _drawn_pair, _three_telescopes,
)
base = _three_telescopes()
for seed in range({DETERMINISM_SEEDS}):
    print(_drawn_pair(base, _cell(1), seed))
"""


def _cell(versions: int) -> ChallengeSpec:
    """The answerable, latest cell at hops 0 with no lures."""

    return ChallengeSpec(
        versions=versions,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    )


def _two_versions() -> tuple[Log, NodeId]:
    """A telescope whose magnification went from low to high in session 2."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    return writer.log, scope


def _built(
    base: Log,
    spec: ChallengeSpec,
    task_seed: int = 0,
    pack: LoadedPack = PACK,
) -> Challenge:
    """The challenge built on the base log, failing if none is."""

    outcome = construct_challenge(base, pack, CONFIG, spec, task_seed)
    assert isinstance(outcome, Challenge), outcome

    return outcome


def _drawn_pair(
    base: Log, spec: ChallengeSpec, task_seed: int, pack: LoadedPack = PACK
) -> tuple[ValueClass, str]:
    """The (mount code, relation) of the target the task seed draws."""

    selector = _built(base, spec, task_seed, pack).target_spec.selector

    return selector.anchor.values[MOUNT_CODE], selector.relation


def _drawn(
    base: Log, spec: ChallengeSpec, seeds: int, pack: LoadedPack = PACK
) -> Counter[tuple[ValueClass, str]]:
    """How often each (mount code, relation) is drawn over the task seeds."""

    return Counter(_drawn_pair(base, spec, seed, pack) for seed in range(seeds))


def _three_telescopes() -> Log:
    """Three telescopes installed in session 1: nine pairs of one value."""

    writer = Writer()
    for mount in (NORTH, SOUTH, EAST):
        writer.install(1, mount)

    return writer.log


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

    challenge = _built(base, _cell(versions=2), pack=CONDITION_UNASKED)

    assert challenge.target_spec.selector == Selector(
        Anchor(TELESCOPE, {MOUNT_CODE: NORTH}), MAGNIFICATION
    )
    assert challenge.evaluation_key == EvaluationKey(gold=HIGH, evidence=(2,))


def test_a_later_mention_of_the_gold_value_is_evidence_too() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 4)

    challenge = _built(writer.log, _cell(versions=2), pack=CONDITION_UNASKED)

    assert challenge.evaluation_key.evidence == (2, 4)


def test_a_mention_of_an_older_value_is_not_evidence() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    # Re-says the low magnification, which is not gold.
    writer.read(scope, 2)
    writer.refocus(scope, 3, HIGH)

    challenge = _built(writer.log, _cell(versions=2), pack=CONDITION_UNASKED)

    assert challenge.evaluation_key.evidence == (3,)


def test_nothing_the_target_spec_holds_is_the_gold_value() -> None:
    base, _ = _two_versions()

    challenge = _built(base, _cell(versions=2), pack=CONDITION_UNASKED)
    gold = challenge.evaluation_key.gold

    # The walk finds gold where it is held, so its absence below means it.
    assert gold in _reachable(challenge.evaluation_key)
    assert gold not in _reachable(challenge.target_spec)


def test_with_no_injection_the_merged_log_is_the_base_and_its_fold() -> None:
    base, _ = _two_versions()

    challenge = _built(base, _cell(versions=2), pack=CONDITION_UNASKED)

    assert challenge.injection_log == ()
    # The base with dates written on its sessions, and nothing else changed.
    assert replace(challenge.merged_log, sessions=base.sessions) == base
    assert challenge.g_noisy == fold_trace(base.records, PACK)
    # Trivial while the merged log is the base, but not once writes merge in.
    assert replay(challenge.merged_log, PACK) is None


def test_a_candidate_is_refused_by_the_first_row_it_fails() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 1)

    refusals = _built(writer.log, _cell(versions=1)).report.refusals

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

    outcome = construct_challenge(writer.log, PACK, CONFIG, _cell(4), 0)

    # The magnification's fourth value repeats its second. The other kept
    # pairs need more top-ups than the one built yet, so nothing is left.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.refusals[FilterReason.GOLD_REPEATS_VERSION] == 1


def test_the_report_counts_every_candidate_and_the_target_is_kept() -> None:
    writer = Writer()
    first = writer.install(1, mount=NORTH, magnification=LOW)
    writer.install(1, mount=SOUTH)
    writer.refocus(first, 2, EXTREME)

    challenge = _built(writer.log, _cell(1))
    selector = challenge.target_spec.selector

    # Six relations on each telescope, every one holding a value: three are
    # unaskable, and the first's magnification holds two values.
    assert challenge.report.candidates == 12
    assert challenge.report.refusals == {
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

    outcome = construct_challenge(base, PACK, CONFIG, _cell(versions=4), 0)

    # Of two sessions, none follows the magnification's last write and one
    # the condition's, and no MUTATE writes the mirror size.
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report == ConstructionReport(
        candidates=6,
        refusals={
            FilterReason.NOT_ASKABLE: 3,
            FilterReason.NO_ROOM_FOR_VERSIONS: 3,
        },
        no_injection=0,
        stratum=None,
        span=None,
    )


def test_equal_inputs_give_equal_challenges() -> None:
    base = _three_telescopes()
    again = _three_telescopes()

    # Nine pairs could each be built, so the draw has a choice to repeat.
    for seed in range(DETERMINISM_SEEDS):
        first = construct_challenge(base, PACK, CONFIG, _cell(1), seed)
        second = construct_challenge(again, PACK, CONFIG, _cell(1), seed)

        assert first == second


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

    drawn = _drawn(writer.log, _cell(1), 300)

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
    drawn = _drawn(writer.log, _cell(2), 400, CONDITION_UNASKED)

    # Placed by the first value, all three would share the first third,
    # and the east one would get a task in three, as uniform over them does.
    assert set(drawn) == {
        (mount, MAGNIFICATION) for mount in (NORTH, SOUTH, EAST)
    }
    assert 170 <= drawn[EAST, MAGNIFICATION] <= 230


def test_a_candidate_with_no_legal_placement_is_passed_for_the_next() -> None:
    writer = Writer()
    built = writer.install(1, NORTH, magnification=LOW)
    retired = writer.install(1, SOUTH)
    writer.refocus(built, 2, HIGH)
    writer.retire(retired, 2)
    writer.refocus(built, 3, EXTREME)

    g_base = fold_trace(writer.log.records, PACK)
    passed = kept(candidates(writer.log, g_base, PACK), _cell(3), Recorder())
    drawn = _drawn(writer.log, _cell(3), 30)

    # The south condition is one short with a session left, so the filter
    # keeps it, but no move leaves retired: every seed that draws it ahead
    # of the north magnification, which needs nothing, fails it and goes on.
    assert (retired, CONDITION) in {
        (candidate.holder.entity, candidate.holder.relation)
        for candidate in passed
    }
    assert set(drawn) == {(NORTH, MAGNIFICATION)}


def test_the_report_holds_the_realised_stratum_and_the_no_injection_count() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 5, HIGH)
    writer.read(scope, 9)

    report = _built(writer.log, _cell(2), pack=CONDITION_UNASKED).report

    # Gold was written in session 5 of 9.
    assert report.stratum == Stratum(
        TELESCOPE, MAGNIFICATION, EvidencePosition.MIDDLE
    )
    assert report.no_injection == 1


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
