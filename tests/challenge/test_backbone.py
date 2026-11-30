import random
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from operator import is_

import pytest

from mbench.challenge import construction
from mbench.challenge._backbone import Backbone
from mbench.challenge._decoys import place_decoys
from mbench.challenge._merge import SlotPoint, made
from mbench.challenge._session_level import shuffled_points
from mbench.challenge._targets import candidates
from mbench.challenge.construction import (
    Challenge,
    TargetFailure,
    construct_challenge,
)
from mbench.challenge.spec import Mode
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log, Record
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    ONE_LURE,
    near_edits,
    restarted,
    retries_at,
)
from tests.challenge.writer import WIDE_DECOY_PACK, Writer, crowded
from tests.packs.base.values import (
    HIGH,
    LOW,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
    WIDE_D9,
)

# Enough restarts that a lure lost to its draws is all but never lost to all.
MANY = 30


@dataclass
class _Reads:
    """What one construction read: folds of the base, listings, decoy runs."""

    folds: int = 0
    listed: Counter[int] = field(default_factory=Counter)
    decoy_runs: int = 0


def _watched[**P, R](
    monkeypatch: pytest.MonkeyPatch,
    real: Callable[P, R],
    seen: Callable[P, None],
    sparing: frozenset[str] = frozenset(),
) -> None:
    """Tell `seen` of every call to `real`, from any module but those spared."""

    def watched(*args: P.args, **kwargs: P.kwargs) -> R:
        seen(*args, **kwargs)
        return real(*args, **kwargs)

    # A module calls what it imported under its own name, so each copy is
    # replaced: one added later is watched too.
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] != "mbench" or name in sparing:
            continue
        for attribute, value in list(vars(module).items()):
            if value is real:
                monkeypatch.setattr(module, attribute, watched)


def _reads(monkeypatch: pytest.MonkeyPatch, base: Log) -> _Reads:
    """The reads construction makes of the base log, from now on."""

    reads = _Reads()
    base_records = base.records

    def fold(
        records: Iterable[Record], pack: LoadedPack, start: Graph | None = None
    ) -> None:
        # The merged logs folded per attempt hold other records. A log
        # rebuilds its records on each read, so they are matched one by one,
        # and an iterator is left for the fold to read.
        if (
            isinstance(records, Sequence)
            and len(records) == len(base_records)
            and all(map(is_, records, base_records))
        ):
            reads.folds += 1

    def listing(base: Log, g_base: Graph, pack: LoadedPack, hops: int) -> None:
        reads.listed[hops] += 1

    def decoys(*_: object, **__: object) -> None:
        reads.decoy_runs += 1

    # The partial merged log folds what it holds, which before any
    # injection is kept is the base's own records: a fold that stays.
    _watched(
        monkeypatch,
        fold_trace,
        fold,
        frozenset({"mbench.challenge._partial_log"}),
    )
    _watched(monkeypatch, candidates, listing)
    _watched(monkeypatch, place_decoys, decoys)

    return reads


def _two_targets() -> Log:
    """Two telescopes at one version each, their mount codes far apart."""

    writer = Writer(WIDE_DECOY_PACK)
    writer.install(1, WIDE_A1, magnification=LOW)
    writer.install(1, WIDE_D9, magnification=HIGH)

    return writer.log


def _initialised(log: Log) -> frozenset[NodeId]:
    """Every entity the log makes."""

    return frozenset(
        record.new_id for record in log.records if isinstance(record, InitEvent)
    )


def _no_cue_form(outcome: Outcome) -> Retry:
    """The record of a target given up as no cue form names its session."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        Level.TARGET,
        TargetFailure.NO_CUE_FORM,
        outcome,
        changes_content=True,
    )


def test_targets_placed_one_after_another_share_one_reading_of_the_backbone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _two_targets()
    drawn: list[object] = []
    real: Callable[..., object] = vars(construction)["drawn_cue"]

    # The first target placed, lure and decoys and all, finds no cue, so
    # the next is placed with decoys of its own.
    def first_none(*args: object) -> object:
        drawn.append(args)
        return None if len(drawn) == 1 else real(*args)

    monkeypatch.setattr(construction, "drawn_cue", first_none)
    reads = _reads(monkeypatch, base)

    outcome = construct_challenge(
        base, WIDE_DECOY_PACK, CONFIG, replace(ONE_LURE, mode=Mode.DATED), 0
    )

    assert isinstance(outcome, Challenge)
    assert retries_at(outcome, Level.TARGET) == (
        _no_cue_form(Outcome.SUCCEEDED),
    )
    assert reads.decoy_runs == 2
    assert reads.folds == 1
    # The cell is at hops 0: hops 1 is listed only for the decoys.
    assert reads.listed == {0: 1, 1: 1}


def test_a_restarted_task_reads_the_backbone_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, _ = crowded(WIDE_A2, WIDE_B1, pack=WIDE_DECOY_PACK)
    reads = _reads(monkeypatch, base)

    # Seed 0 loses its lure to a draw and builds it after a restart. A
    # failed attempt never reaches decoys, so they run once, and share the
    # filter's fold and listing.
    outcome = construct_challenge(
        base, WIDE_DECOY_PACK, near_edits(1, restarts=MANY), ONE_LURE, 0
    )

    assert isinstance(outcome, Challenge)
    assert restarted(Outcome.FAILED) in retries_at(outcome, Level.TARGET)
    assert reads.decoy_runs == 1
    assert reads.folds == 1
    assert reads.listed == {0: 1, 1: 1}


def test_a_backbone_lists_each_hops_once_as_candidates_would() -> None:
    base = _two_targets()
    backbone = Backbone.of(base, WIDE_DECOY_PACK)

    for hops in (0, 1):
        listed = backbone.listed(hops)

        assert listed == candidates(base, backbone.graph, WIDE_DECOY_PACK, hops)
        assert backbone.listed(hops) is listed


def test_the_entities_made_are_those_the_merged_log_has_and_the_base_not() -> (
    None
):
    base = _two_targets()

    challenge = construct_challenge(base, WIDE_DECOY_PACK, CONFIG, ONE_LURE, 0)

    assert isinstance(challenge, Challenge)
    entities = made(challenge.injection_log)
    assert entities
    assert entities == _initialised(challenge.merged_log) - _initialised(base)


def test_the_shuffled_points_are_every_boundary_of_the_sessions_once() -> None:
    # Session 3 has no boundary listed, so offers only its start; session
    # 4 is listed, but not asked for.
    groups = {1: (-1, 3, 5), 2: (4,), 4: (7,)}

    points = list(shuffled_points(groups, [1, 2, 3], random.Random(0)))

    assert sorted(points, key=lambda point: (point.session, point.after)) == [
        SlotPoint(1, -1),
        SlotPoint(1, 3),
        SlotPoint(1, 5),
        SlotPoint(2, 4),
        SlotPoint(3, -1),
    ]
    # One session's boundaries are drawn together.
    sessions = [point.session for point in points]
    assert sessions == sorted(sessions, key=sessions.index)
