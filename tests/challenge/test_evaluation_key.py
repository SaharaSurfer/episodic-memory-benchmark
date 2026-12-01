from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    Covariates,
    Injection,
    LookalikeOrigin,
    OtherHolder,
    Provenance,
    SlotKind,
    Version,
)
from mbench.challenge.cue import CueFallback, CueForm, FallbackReason
from mbench.challenge.draw import DatedPosition, position_of
from mbench.challenge.spec import Mode, Status
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import (
    FEW_SEEDS,
    HOP_LURE_TOP_UP,
    NO_LURE_UPDATES,
    ONE_LURE,
    TWO_VERSIONS,
    HopLureTopUp,
    built,
)
from tests.challenge.writer import (
    CONTESTABLE_SERIAL_PACK,
    LOOKALIKE_MAGNIFICATION_ASKED,
    WIDE_LOOKALIKE_PACK,
    Writer,
    serial_left_to_contest,
)
from tests.packs.base.values import (
    A1,
    A2,
    EXTREME,
    HIGH,
    LOW,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
    WIDE_B2,
    WIDE_D8,
    WIDE_D9,
)


def _built(scopes: HopLureTopUp, task_seed: int) -> Challenge:
    """The cell built on the backbone with the seed, no lure updated."""

    return built(
        scopes.log,
        HOP_LURE_TOP_UP,
        pack=HopLureTopUp.pack,
        task_seed=task_seed,
        config=NO_LURE_UPDATES,
    )


def _injected(challenge: Challenge, kind: SlotKind) -> Injection:
    """The challenge's one injection of the kind."""

    (injection,) = (
        injection
        for injection in challenge.injection_log
        if injection.slot.kind is kind
    )

    return injection


def test_the_oracle_set_holds_the_pair_the_hop_link_and_each_lures() -> None:
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = _built(scopes, seed)
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        assert lure.end is not None
        top_up = _injected(challenge, SlotKind.UPDATE).point.session
        camera = _injected(challenge, SlotKind.INIT).point.session
        # H's pair: its install and its top-up. The hop link: the named
        # camera's mounting. The lure's path: its camera's mounting; its
        # end pair: wherever its telescope's magnification was said.
        assert key.oracle_sessions == tuple(
            sorted({1, top_up, 2, camera, *scopes.said[lure.end]})
        )


def test_each_lookalike_has_its_origin_and_sessions_each_lure_its_values() -> (
    None
):
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = _built(scopes, seed)
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        assert lure.origin is LookalikeOrigin.INJECTED
        assert lure.end is not None
        camera = _injected(challenge, SlotKind.INIT).point.session
        # The camera appears where it was mounted, and nowhere else.
        assert key.appearances == {lure.entity: (camera,)}
        assert key.lure_values == {lure.entity: (scopes.values[lure.end],)}


def test_a_backbone_lookalike_appears_wherever_its_values_are_said() -> None:
    writer = Writer(LOOKALIKE_MAGNIFICATION_ASKED)
    first = writer.install(1, A1, magnification=LOW)
    second = writer.install(2, A2, magnification=HIGH)
    writer.read(second, 3)
    writer.refocus(first, 4, EXTREME)
    sessions = {first: (1, 4), second: (2, 3)}
    values: dict[NodeId, tuple[ValueClass, ...]] = {
        first: (LOW, EXTREME),
        second: (HIGH,),
    }

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log,
            ONE_LURE,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        key = challenge.evaluation_key

        # Each telescope is the other's lure.
        (lure,) = key.lookalikes
        assert lure.origin is LookalikeOrigin.BACKBONE
        assert key.appearances[lure.entity] == sessions[lure.entity]
        assert key.lure_values[lure.entity] == values[lure.entity]


def test_hs_older_values_and_every_other_holders_versions_match_g_noisy() -> (
    None
):
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = _built(scopes, seed)
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        (other,) = {scopes.south, scopes.east} - {lure.end}
        # The top-up takes a value no lure holds, which is the other's: what
        # the coincidence below counts.
        assert key.gold == scopes.values[other]

        # The install's low, before the top-up's gold.
        assert key.other_versions == (Version(LOW, Provenance.BACKBONE),)
        # The far telescope the lure didn't take: a far sibling.
        assert key.other_holders == (
            OtherHolder(
                other,
                Provenance.BACKBONE,
                (Version(scopes.values[other], Provenance.BACKBONE),),
            ),
        )
        assert key.covariates.coincidences == 1


def test_the_key_names_the_cell_and_its_covariates() -> None:
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = _built(scopes, seed)
        key = challenge.evaluation_key

        assert key.named == scopes.camera
        assert key.status is Status.ANSWERABLE
        assert key.hops == 1
        # The second of two, counted from one.
        assert key.version_asked == 2
        gold_session = _injected(challenge, SlotKind.UPDATE).point.session
        assert key.covariates == Covariates(
            evidence_position=position_of(gold_session, 6),
            dated_position=DatedPosition.LAST,
            hop_filter_reads=False,
            coincidences=1,
        )
        report = challenge.report
        assert report.stratum is not None
        assert report.stratum.position is key.covariates.evidence_position
        assert key.cue_form is None
        assert key.cue_fallbacks == ()


def test_a_dated_key_holds_the_cue_form_and_its_fallbacks() -> None:
    scopes = HopLureTopUp()
    dated = replace(HOP_LURE_TOP_UP, mode=Mode.DATED)
    drawn: set[CueForm] = set()

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            dated,
            pack=HopLureTopUp.pack,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        key = challenge.evaluation_key
        cue = challenge.target_spec.cue
        assert cue is not None
        # The top-up's session shares its month with a neighbour, so no
        # coarse cue names it.
        assert CueForm.COARSE not in challenge.report.cue_forms

        assert key.cue_form is cue.form
        # An event outranks the month, so passes over nothing; an exact
        # date passes over the month it couldn't use.
        assert key.cue_fallbacks == (
            (CueFallback(CueForm.COARSE, FallbackReason.MONTH_SHARED),)
            if cue.form is CueForm.EXACT
            else ()
        )
        drawn.add(cue.form)

    assert {CueForm.EXACT, CueForm.EVENT_OWN} <= drawn


def test_under_absent_the_source_lure_is_scored_as_a_lure() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    first = writer.install(1, WIDE_A1, magnification=LOW)
    writer.refocus(first, 2, EXTREME)
    second = writer.install(2, WIDE_B1, magnification=HIGH)
    values: dict[NodeId, tuple[ValueClass, ...]] = {
        first: (LOW, EXTREME),
        second: (HIGH,),
    }
    sessions = {first: (1, 2), second: (2,)}
    # Two versions, which only the first telescope holds.
    absent = replace(ONE_LURE, versions=2, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log, absent, pack=WIDE_LOOKALIKE_PACK, task_seed=seed
        )
        key = challenge.evaluation_key

        assert key.absence is not None
        source = key.absence.source_lure
        (lure,) = key.lookalikes
        # An answer of the old named entity's value is caught on it.
        assert key.lure_values == {
            lure.entity: values[lure.entity],
            source: values[source],
        }
        assert key.appearances == {
            lure.entity: sessions[lure.entity],
            source: sessions[source],
        }
        # The named entity doesn't exist, so it has no versions to give,
        # though the source lure held two.
        assert key.named is None
        assert key.other_versions == ()
        assert key.status is Status.ABSENT
        assert key.covariates.coincidences is None


def test_a_lookalike_appears_where_a_link_to_it_was_made() -> None:
    writer = Writer(LOOKALIKE_MAGNIFICATION_ASKED)
    first = writer.install(1, A1, magnification=LOW)
    second = writer.install(2, A2, magnification=HIGH)
    # A camera mounted on the second names it, though nothing of its own.
    writer.attach(second, 3)
    sessions = {first: (1,), second: (2, 3)}

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log,
            ONE_LURE,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        key = challenge.evaluation_key

        # Each telescope is the other's lure.
        (lure,) = key.lookalikes
        assert key.appearances[lure.entity] == sessions[lure.entity]


def test_other_holders_are_listed_by_creation() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    # D8 and D9 look alike only each other, so either is the other's lure.
    writer.install(1, WIDE_D8, magnification=LOW)
    writer.install(1, WIDE_D9, magnification=HIGH)
    # Created a session apart, so their ids, drawn at random, don't order
    # them.
    far = [
        writer.install(session, mount, magnification=EXTREME)
        for session, mount in enumerate(
            (WIDE_A1, WIDE_A2, WIDE_B1, WIDE_B2), start=2
        )
    ]
    assert sorted(far) != far

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log,
            ONE_LURE,
            pack=WIDE_LOOKALIKE_PACK,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        holders = [
            holder.entity
            for holder in challenge.evaluation_key.other_holders
            if holder.entity in far
        ]

        # Enough far telescopes stay other holders for an order to check.
        assert len(holders) >= 2
        assert holders == [entity for entity in far if entity in holders]


def test_a_conflict_is_asked_as_the_version_after_the_cells() -> None:
    base, _ = serial_left_to_contest()
    # One version topped up to two, then the conflict.
    cell = replace(TWO_VERSIONS, status=Status.CONFLICTING)

    for seed in FEW_SEEDS:
        challenge = built(
            base, cell, pack=CONTESTABLE_SERIAL_PACK, task_seed=seed
        )

        assert challenge.evaluation_key.version_asked == 3
