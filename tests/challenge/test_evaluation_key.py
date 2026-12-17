import datetime
from dataclasses import replace
from decimal import Decimal

from mbench.challenge.construction import (
    AskedRelation,
    Challenge,
    Covariates,
    Injection,
    Lookalike,
    LookalikeOrigin,
    OtherHolder,
    Provenance,
    SlotKind,
    Version,
)
from mbench.challenge.cue import CueFallback, CueForm, FallbackReason
from mbench.challenge.draw import DatedPosition, position_of
from mbench.challenge.spec import Mode, Status
from mbench.config import DateRange
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Log
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import (
    EVENTS_ALONE,
    FEW_SEEDS,
    HOP_LURE_TOP_UP,
    NO_LURE_UPDATES,
    ONE_LURE,
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    HopLureTopUp,
    built,
    contests,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    CONTESTABLE_SERIAL_PACK,
    LOOKALIKE_CAMERA_MODEL_ASKED,
    LOOKALIKE_MAGNIFICATION_ASKED,
    NAMED_CAMERA_CONDITION_ASKED,
    NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
    NEAR_NAMED_CAMERA_INSTALL_DAY_UNASKED,
    REFOCUSED_NAMED_CAMERA_MAGNIFICATION_ASKED,
    SERIAL,
    WIDE_LOOKALIKE_PACK,
    Writer,
    serial_left_to_contest,
)
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MOUNT_CODE,
    TELESCOPE,
)
from tests.packs.base.samplers import INSTALLED_ON
from tests.packs.base.values import (
    A1,
    A2,
    EXTREME,
    HIGH,
    LOW,
    NAMED_REFLEX,
    NORTH,
    P1,
    P2,
    PINHOLE,
    REFLEX,
    SOUTH,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
    WIDE_B2,
    WIDE_D8,
    WIDE_D9,
    Z9,
)

ONE_HOP = replace(ONE_VERSION, hops=1)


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


def test_the_oracle_set_holds_where_n_and_each_lures_lookalike_were_made() -> (
    None
):
    # Two lookalike telescopes, each with a camera mounted later: N is
    # either, behind a backward hop to its camera, the other its lure.
    writer = Writer(LOOKALIKE_CAMERA_MODEL_ASKED)
    first = writer.install(1, A1)
    second = writer.install(2, A2)
    writer.attach(first, 3, model=PINHOLE)
    writer.attach(second, 4, model=REFLEX)

    for seed in FEW_SEEDS:
        key = built(
            writer.log,
            replace(ONE_LURE, hops=1),
            pack=LOOKALIKE_CAMERA_MODEL_ASKED,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        ).evaluation_key

        (lure,) = key.lookalikes
        assert {key.named, lure.entity} == {first, second}
        # Each camera's model and mounting are said in its own session; each
        # telescope's anchor only in the session making it.
        assert key.oracle_sessions == (1, 2, 3, 4)


def test_the_oracle_set_holds_where_another_events_entity_was_made() -> None:
    # The south telescope, made in session 1, is sent for repair in session
    # 3, beside the north one's refocus: a cue may name that move.
    writer = Writer(CONDITION_UNASKED)
    south = writer.install(1, SOUTH)
    north = writer.install(2, NORTH)
    writer.refocus(north, 3, HIGH)
    writer.repair(south, 3)
    dated = replace(TWO_VERSIONS, mode=Mode.DATED)

    # Where each telescope, by its mount code, was made.
    made: dict[ValueClass, int] = {SOUTH: 1, NORTH: 2}
    named_moves = 0
    for seed in range(SEEDS):
        challenge = built(
            writer.log,
            dated,
            pack=CONDITION_UNASKED,
            task_seed=seed,
            config=EVENTS_ALONE,
        )
        cue = challenge.target_spec.cue
        assert cue is not None
        if cue.form is not CueForm.EVENT_OTHER:
            continue
        assert cue.event is not None and cue.event.entity is not None
        mount = cue.event.entity.values[MOUNT_CODE]

        # Under the graph oracle the event is an edge on a bare id, which
        # only the session making its entity names.
        assert made[mount] in challenge.evaluation_key.oracle_sessions
        named_moves += (mount, cue.event.relation) == (SOUTH, CONDITION)

    assert named_moves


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
        # No gold node exists, and no hop link to it.
        assert key.gold_sessions == ()
        assert key.link_session is None
        assert key.evidence == ()
        assert key.status is Status.ABSENT
        assert key.covariates.coincidences is None


def test_lookalike_sessions_join_the_lures_and_the_source_lures() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    first = writer.install(1, WIDE_A1, magnification=LOW)
    second = writer.install(2, WIDE_B1, magnification=HIGH)
    writer.refocus(first, 3, EXTREME)
    absent = replace(ONE_LURE, versions=2, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        key = built(
            writer.log, absent, pack=WIDE_LOOKALIKE_PACK, task_seed=seed
        ).evaluation_key

        # One telescope is the lure, the other the source lure, which
        # appear in sessions 1 and 3, and 2.
        assert key.appearances.keys() == {first, second}
        assert key.lookalike_sessions == (1, 2, 3)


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


def test_at_latest_golds_is_the_one_value() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    key = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED).evaluation_key

    assert key.golds == frozenset({HIGH})


def test_under_conflicting_golds_is_the_two_values_the_conflict_said() -> None:
    base, scope = serial_left_to_contest()
    cell = replace(TWO_VERSIONS, status=Status.CONFLICTING)

    for seed in FEW_SEEDS:
        challenge = built(
            base, cell, pack=CONTESTABLE_SERIAL_PACK, task_seed=seed
        )

        # The contest is followed by its two disclosures, a and b.
        (contest,) = contests(challenge, (scope, SERIAL))
        first, second = challenge.merged_log.records[contest + 1 : contest + 3]
        assert isinstance(first, Disclosure)
        assert isinstance(second, Disclosure)
        assert first.value != second.value
        assert challenge.evaluation_key.golds == {first.value, second.value}


def test_under_absent_golds_is_empty() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    writer.install(1, WIDE_A1, magnification=LOW)
    writer.install(2, WIDE_B1, magnification=HIGH)
    absent = replace(ONE_LURE, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        key = built(
            writer.log, absent, pack=WIDE_LOOKALIKE_PACK, task_seed=seed
        ).evaluation_key

        assert key.golds == frozenset()


def test_at_hops_0_the_gold_nodes_sessions_are_its_creating_one() -> None:
    writer = Writer()
    writer.install(1)

    key = built(writer.log, ONE_VERSION).evaluation_key

    # Whichever relation is asked, its one value was written at the install.
    assert key.gold_sessions == (1,)
    assert key.link_session is None
    assert key.evidence == (1,)


def test_a_gold_node_re_said_later_has_both_sessions_in_order() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.read(scope, 4)

    key = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED).evaluation_key

    assert key.gold_sessions == (2, 4)
    assert key.link_session is None
    assert key.evidence == (2, 4)


def test_at_hops_1_the_link_session_is_the_inits_that_wrote_the_link() -> None:
    writer = Writer(NAMED_CAMERA_CONDITION_ASKED)
    scope = writer.install(1, NORTH)
    writer.attach(scope, 3, model=NAMED_REFLEX)

    key = built(
        writer.log, ONE_HOP, pack=NAMED_CAMERA_CONDITION_ASKED
    ).evaluation_key

    # The telescope's condition was said at its install only; the camera's
    # INIT in session 3 wrote the link.
    assert key.gold_sessions == (1,)
    assert key.link_session == 3
    assert key.evidence == (1, 3)


def test_h_created_where_the_link_was_disclosed_is_in_both_parts() -> None:
    writer = Writer()
    scope = writer.install(1, NORTH)
    writer.attach(scope, 2)

    key = built(writer.log, ONE_HOP).evaluation_key

    # The camera, H, is created by the INIT that writes its link.
    assert key.gold_sessions == (2,)
    assert key.link_session == 2
    assert key.evidence == (2,)


def test_under_conflicting_the_gold_nodes_sessions_are_the_conflicts() -> None:
    base, scope = serial_left_to_contest()
    cell = replace(TWO_VERSIONS, status=Status.CONFLICTING)

    for seed in FEW_SEEDS:
        challenge = built(
            base, cell, pack=CONTESTABLE_SERIAL_PACK, task_seed=seed
        )
        key = challenge.evaluation_key

        (contest,) = contests(challenge, (scope, SERIAL))
        session = challenge.merged_log.records[contest].session
        assert key.gold_sessions == (session,)
        assert key.link_session is None
        assert key.evidence == (session,)


def test_under_conflicting_at_hops_1_the_links_session_is_beside() -> None:
    pack = REFOCUSED_NAMED_CAMERA_MAGNIFICATION_ASKED
    writer = Writer(pack)
    scope = writer.install(1, NORTH, magnification=LOW)
    # The camera named, whose INIT in session 3 writes the link.
    camera = writer.attach(scope, 3, model=P1)
    for session in range(4, 8):
        writer.read(camera, session)
    cell = replace(ONE_HOP, status=Status.CONFLICTING)

    for seed in FEW_SEEDS:
        challenge = built(writer.log, cell, pack=pack, task_seed=seed)
        key = challenge.evaluation_key

        (contest,) = contests(challenge, (scope, MAGNIFICATION))
        session = challenge.merged_log.records[contest].session
        # The install's magnification is older than the conflict, so its
        # session is not gold's.
        assert key.gold_sessions == (session,)
        assert key.link_session == 3
        assert key.evidence == tuple(sorted({session, 3}))


def test_at_hops_0_the_named_entitys_type_and_relation_are_asked() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    key = built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED).evaluation_key

    assert key.named == scope
    assert key.asked == AskedRelation(TELESCOPE, MAGNIFICATION)


def test_at_hops_1_the_holders_type_is_asked_not_the_named_ones() -> None:
    writer = Writer(NAMED_CAMERA_CONDITION_ASKED)
    scope = writer.install(1, NORTH)
    camera = writer.attach(scope, 3, model=NAMED_REFLEX)

    key = built(
        writer.log, ONE_HOP, pack=NAMED_CAMERA_CONDITION_ASKED
    ).evaluation_key

    # The camera is named; the telescope it is mounted on holds the value.
    assert key.named == camera
    assert key.asked == AskedRelation(TELESCOPE, CONDITION)


def test_under_absent_the_pair_the_build_targeted_is_asked() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    first = writer.install(1, WIDE_A1, magnification=LOW)
    writer.refocus(first, 2, EXTREME)
    writer.install(2, WIDE_B1, magnification=HIGH)
    absent = replace(ONE_LURE, versions=2, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        key = built(
            writer.log, absent, pack=WIDE_LOOKALIKE_PACK, task_seed=seed
        ).evaluation_key

        # No entity holds the value asked, but its type and relation stand.
        assert key.named is None
        assert key.asked == AskedRelation(TELESCOPE, MAGNIFICATION)


# The first session's date, every scenario's: under the install day packs
# sessions are a day apart, so session k is dated k - 1 days after it.
FIRST = datetime.date(2022, 3, 10)
ONE_DAY_FIRST = replace(
    NO_LURE_UPDATES,
    challenge=replace(
        NO_LURE_UPDATES.challenge, first_date=DateRange(FIRST, FIRST)
    ),
)


def _days(days: int) -> DayOffset:
    """An install day this many days from its install's session."""

    return DayOffset(Decimal(days))


def _date(session: int, days: int) -> CalendarDate:
    """The day an offset written in the session names."""

    return CalendarDate(FIRST + datetime.timedelta(session - 1 + days))


class _OneCamera:
    """A named camera's telescope among three others, by install day.

    The first, a session before the held one at a day back, and the last,
    three sessions after it at five days back, name the held one's day by
    other offsets; the third, two sessions after it at its offset, names
    another day. Only the held one has a camera, which looks like no other.
    """

    def __init__(self) -> None:
        writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED)
        self.day_before = writer.install(1, WIDE_A1, installed_on=_days(-1))
        self.held = writer.install(2, WIDE_A2, installed_on=_days(-2))
        writer.attach(self.held, 3, model=Z9)
        self.same_offset = writer.install(4, WIDE_B1, installed_on=_days(-2))
        self.day_after = writer.install(5, WIDE_B2, installed_on=_days(-5))
        self.key = built(
            writer.log,
            ONE_HOP,
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            config=ONE_DAY_FIRST,
        ).evaluation_key


def test_gold_on_a_day_offset_is_its_init_sessions_date_plus_the_offset() -> (
    None
):
    key = _OneCamera().key

    # Two days back of session 2, the 11th.
    assert key.gold == CalendarDate(datetime.date(2022, 3, 9))


def test_holders_dates_are_counted_from_their_own_inits_sessions() -> None:
    scopes = _OneCamera()

    def held_on(session: int, days: int) -> tuple[Version, ...]:
        """The one version of a telescope installed so."""

        return (Version(_date(session, days), Provenance.BACKBONE),)

    assert scopes.key.other_holders == (
        OtherHolder(scopes.day_before, Provenance.BACKBONE, held_on(1, -1)),
        OtherHolder(scopes.same_offset, Provenance.BACKBONE, held_on(4, -2)),
        OtherHolder(scopes.day_after, Provenance.BACKBONE, held_on(5, -5)),
    )
    # Gold's offset two sessions on names another day; other offsets on
    # either side name gold's.
    assert _date(1, -1) == _date(5, -5) == scopes.key.gold != _date(4, -2)


def test_the_coincidences_count_holders_of_golds_day_not_its_offset() -> None:
    key = _OneCamera().key

    # The two telescopes at gold's day, and not the one at gold's offset.
    assert key.covariates.coincidences == 2


class _TwoCameras:
    """Two telescopes, each with a camera like the other's, by install day.

    The first is installed in session 1 two days back; the second in
    session 3 one day back.
    """

    def __init__(self) -> None:
        writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED)
        first = writer.install(1, WIDE_A1, installed_on=_days(-2))
        first_camera = writer.attach(first, 2, model=P1)
        second = writer.install(3, WIDE_B1, installed_on=_days(-1))
        second_camera = writer.attach(second, 4, model=P2)
        self.log = writer.log
        self.dates = {first: _date(1, -2), second: _date(3, -1)}
        self.by_camera = {
            first_camera: self.dates[first],
            second_camera: self.dates[second],
        }


def test_a_lures_value_is_counted_from_its_own_end_pairs_init() -> None:
    scopes = _TwoCameras()

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            replace(ONE_HOP, lures=1),
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        )
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        assert lure.end is not None
        (end_init,) = (
            record
            for record in challenge.merged_log.records
            if isinstance(record, InitEvent) and record.new_id == lure.end
        )
        offset = end_init.writes[INSTALLED_ON]
        assert isinstance(offset, DayOffset)
        # Counted from the lure's end's install, not from H's.
        assert key.lure_values == {
            lure.entity: (_date(end_init.session, int(offset.payload)),)
        }
        assert key.gold in scopes.dates.values()


def test_under_absent_the_source_lures_value_is_a_calendar_date() -> None:
    scopes = _TwoCameras()
    # The other camera is counted as a lure of the false anchor.
    absent = replace(ONE_HOP, lures=1, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        key = built(
            scopes.log,
            absent,
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        ).evaluation_key

        assert key.absence is not None
        source = key.absence.source_lure
        assert key.gold is None
        # Each camera's telescope's day, the source lure's and the lure's.
        assert key.lure_values == {
            camera: (scopes.by_camera[camera],) for camera in scopes.by_camera
        }
        assert source in scopes.by_camera


def _two_cameras(
    first: tuple[int, int], second: tuple[int, int]
) -> tuple[Log, dict[NodeId, NodeId]]:
    """Telescopes installed (session, days back), cameras alike; by camera."""

    # The cameras are mounted in the two sessions after the later install.

    writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED)
    scopes = [
        writer.install(session, mount, installed_on=_days(days))
        for (session, days), mount in ((first, WIDE_A1), (second, WIDE_B1))
    ]
    last = max(first[0], second[0])
    cameras = {
        writer.attach(scope, last + 1 + index, model=model): scope
        for index, (scope, model) in enumerate(
            zip(scopes, (P1, P2), strict=True)
        )
    }

    return writer.log, cameras


def test_a_backbone_lookalike_at_golds_offset_on_another_day_is_a_lure() -> (
    None
):
    # Both telescopes two days back, of sessions 1 and 3.
    log, cameras = _two_cameras((1, -2), (3, -2))

    for seed in FEW_SEEDS:
        key = built(
            log,
            replace(ONE_HOP, lures=1),
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        ).evaluation_key

        # Counted, so none is injected.
        (lure,) = key.lookalikes
        assert lure == Lookalike(
            lure.entity, LookalikeOrigin.BACKBONE, True, cameras[lure.entity]
        )
        (day,) = key.lure_values[lure.entity]
        assert {key.gold, day} == {_date(1, -2), _date(3, -2)}


def test_a_backbone_lure_that_could_name_golds_day_is_kept_off_it() -> None:
    # Session 1's day, and two days back of session 3: one day, were the
    # sessions a day apart.
    log, _ = _two_cameras((1, 0), (3, -2))

    for seed in FEW_SEEDS:
        key = built(
            log,
            replace(ONE_HOP, lures=1),
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        ).evaluation_key

        (lure,) = key.lookalikes
        assert lure.origin is LookalikeOrigin.BACKBONE and lure.lure
        (day,) = key.lure_values[lure.entity]
        # Only the later side is open: session 3 is pushed a day further
        # from session 1, so the second telescope's day is the 11th.
        assert {key.gold, day} == {
            CalendarDate(FIRST),
            CalendarDate(FIRST + datetime.timedelta(1)),
        }


def test_a_backbone_lookalike_pinned_to_golds_day_is_no_lure() -> None:
    # Both installed in session 1, two days back.
    log, cameras = _two_cameras((1, -2), (1, -2))

    key = built(
        log,
        ONE_HOP,
        pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
        config=ONE_DAY_FIRST,
    ).evaluation_key

    (lookalike,) = key.lookalikes
    assert lookalike == Lookalike(
        lookalike.entity,
        LookalikeOrigin.BACKBONE,
        False,
        cameras[lookalike.entity],
    )
    assert key.gold == _date(1, -2)
    assert key.lure_values == {}


def _end_offset(challenge: Challenge, end: NodeId) -> DayOffset:
    """The install day the INIT that made the end wrote."""

    (init,) = (
        record
        for record in challenge.merged_log.records
        if isinstance(record, InitEvent) and record.new_id == end
    )
    offset = init.writes[INSTALLED_ON]
    assert isinstance(offset, DayOffset)

    return offset


def test_an_injected_lures_day_is_never_golds_its_offset_may_be() -> None:
    writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED)
    # D8 looks only like D9, which a lure of it takes.
    scope = writer.install(1, WIDE_D8, installed_on=_days(-3))
    for session in range(2, 6):
        writer.read(scope, session)
    offsets = []

    for seed in range(SEEDS):
        challenge = built(
            writer.log,
            ONE_LURE,
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        )
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        assert lure.origin is LookalikeOrigin.INJECTED and lure.end
        (day,) = key.lure_values[lure.entity]
        assert key.gold == _date(1, -3) != day
        offsets.append(_end_offset(challenge, lure.end))

    # Gold's offset is no longer kept off a lure's end.
    assert _days(-3) in offsets


def test_a_far_holder_is_kept_off_golds_day_or_skipped() -> None:
    writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED)
    held = writer.install(1, WIDE_A1, installed_on=_days(-1))
    # Far from the held telescope: one on its day, one that could be.
    pinned = writer.install(1, WIDE_D8, installed_on=_days(-1))
    writer.attach(held, 2, model=P1)
    open_day = writer.install(3, WIDE_D9, installed_on=_days(-3))
    writer.read(held, 4)
    far_ends = []

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log,
            replace(ONE_HOP, lures=1),
            pack=NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED,
            task_seed=seed,
            config=ONE_DAY_FIRST,
        )
        key = challenge.evaluation_key

        (lure,) = key.lookalikes
        assert lure.origin is LookalikeOrigin.INJECTED and lure.end
        assert lure.end != pinned
        (day,) = key.lure_values[lure.entity]
        assert key.gold == _date(1, -1) != day
        if lure.end == open_day:
            far_ends.append(day)

    # Session 3 is pushed a day further from session 1, so the open
    # holder's day is the 10th, not gold's 9th.
    assert far_ends and set(far_ends) == {CalendarDate(FIRST)}


def test_a_key_asking_no_day_offset_holds_no_calendar_date() -> None:
    writer = Writer(NEAR_NAMED_CAMERA_INSTALL_DAY_UNASKED)
    scope = writer.install(
        1, WIDE_A1, magnification=LOW, installed_on=_days(-2)
    )
    writer.attach(scope, 2, model=Z9)
    other = writer.install(
        3, WIDE_B1, magnification=HIGH, installed_on=_days(-1)
    )

    key = built(
        writer.log,
        ONE_HOP,
        pack=NEAR_NAMED_CAMERA_INSTALL_DAY_UNASKED,
        config=ONE_DAY_FIRST,
    ).evaluation_key

    # Each telescope holds an install day, but the magnification is asked.
    assert key.asked == AskedRelation(TELESCOPE, MAGNIFICATION)
    assert key.gold == LOW
    assert key.other_holders == (
        OtherHolder(
            other, Provenance.BACKBONE, (Version(HIGH, Provenance.BACKBONE),)
        ),
    )
