from collections import Counter
from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    DecoyFailure,
    NearEditFailure,
    SlotKind,
    construct_challenge,
)
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    ConflictingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.log import (
    Disclosure,
    Log,
)
from mbench.core.regeneration_log import Level, Outcome
from mbench.packs.loader import load
from mbench.packs.spec import DecoyEntry, LoadedPack, SingleInit
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    assert_shares,
    built,
    retries_at,
    writes_per_entity,
)
from tests.challenge.writer import (
    DECOY_LOOKALIKE_PACK,
    DECOY_PACK,
    LURE_UPDATE_DECOYS,
    PACK,
    REFOCUSED_AFTER_ATTACHING,
    TOP_UP_DECOYS,
    Writer,
    one_version_backbone,
    twin_backbone,
    two_of_three,
)
from tests.packs.base.behaviour import DECOY_WEIGHTS, with_decoy_weights
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    REFOCUS_TELESCOPE,
)
from tests.packs.base.values import EAST, HIGH, SOUTH
from tests.scenario.scripted import UNIFORM_TIERS

# The synthetic weights with no lone install, so every INIT decoy needs an
# existing entity to bind: a camera's telescope, or a lure's named one.
NO_LONE_INSTALL = load(
    with_decoy_weights({**DECOY_WEIGHTS, INSTALL_TELESCOPE: 0})
)

NUMBERS = CONFIG.challenge
# The slots every task has, whatever its cell.
BUDGET = {
    SlotKind.UPDATE: NUMBERS.update_slots,
    SlotKind.INIT: NUMBERS.init_slots,
    SlotKind.DOUBLE_DISCLOSURE: NUMBERS.double_disclosure_slots,
}
# The update decoys, each one MUTATE.
UPDATE_ENTRIES = (RecipeName.TOP_UP, RecipeName.LURE_UPDATE)

# Two cells on `twin_backbone(room=True)`, apart in versions and in lures:
# the first injects a lure, the second tops the pair up.
CELLS = (replace(ONE_VERSION, lures=2), replace(TWO_VERSIONS, lures=1))


def _filled(challenge: Challenge) -> dict[SlotKind, int]:
    """Per kind, the slots used and the slots left empty, together."""

    report = challenge.report

    return {
        kind: report.used_slots.get(kind, 0) + report.empty_slots.get(kind, 0)
        for kind in BUDGET
    }


def _needed(challenge: Challenge) -> Counter[SlotKind]:
    """Per kind, the slots the cell's own injections took, decoys aside."""

    return Counter(
        injection.slot.kind
        for injection in challenge.injection_log
        if injection.decoy is None
    )


def _drawn(challenge: Challenge, kind: SlotKind) -> list[DecoyEntry]:
    """The entries the kind's decoys drew, in order, placed or not."""

    return [
        decoy.entry for decoy in challenge.report.decoys if decoy.kind is kind
    ]


def _placed(challenge: Challenge, kind: SlotKind) -> list[bool]:
    """Whether each of the kind's decoys was placed, in order."""

    return [
        decoy.placed for decoy in challenge.report.decoys if decoy.kind is kind
    ]


def _three_scopes() -> Log:
    """Three telescopes far apart, two refocused later, over six sessions."""

    writer = Writer(DECOY_PACK)
    writer.install(1)
    south = writer.install(2, SOUTH)
    east = writer.install(3, EAST)
    writer.refocus(south, 4, HIGH)
    writer.refocus(east, 6, HIGH)

    return writer.log


def _days(log: Log) -> dict[int, int]:
    """Per session of the dated log, its days after the first session."""

    dates = {index: row.date for index, row in log.sessions.items()}
    first = dates[1]
    assert first is not None

    return {
        index: (date - first).days
        for index, date in dates.items()
        if date is not None
    }


def test_a_write_placed_later_leaves_an_earlier_steps_eta() -> None:
    base = _three_scopes()
    moved = 0

    # About one seed in five has a decoy write on an entity between an
    # earlier-placed step on it and the write that step counted from. That
    # its window holds is a property; the dates are drawn last, here.
    for task_seed in range(160, 200):
        outcome = construct_challenge(
            base, DECOY_PACK, CONFIG, TWO_VERSIONS, task_seed
        )
        if not isinstance(outcome, Challenge):
            continue
        writes = writes_per_entity(outcome.merged_log.records)
        days = _days(outcome.merged_log)

        for injection in outcome.injection_log:
            (mirrored, *_) = injection.mirrored or (None,)
            counted_from = injection.counted_from
            # A first step has no ETA.
            if mirrored is None or mirrored.step == 0 or counted_from is None:
                continue
            command = injection.accepted.command
            assert isinstance(
                command,
                MutateCommand
                | AgreeingDoubleDisclosureCommand
                | ConflictingDoubleDisclosureCommand,
            )
            session = injection.point.session
            latest = max(s for s in writes[command.referent] if s < session)
            if counted_from == latest:
                continue
            moved += 1

            # Its ETA still counts from the write it was placed after.
            eta = DECOY_PACK.intents[mirrored.intent].steps[mirrored.step].eta
            assert eta is not None
            assert isinstance(eta.lo, int)
            assert isinstance(eta.hi, int)
            assert eta.lo <= days[session] - days[counted_from] <= eta.hi

    assert moved > 0


def test_with_no_far_entity_every_decoy_slot_is_left_empty_and_logged() -> None:
    # One telescope, which the question names, and its camera, one link
    # from it: nothing is far.
    base, _ = one_version_backbone()

    challenge = built(base, ONE_VERSION, pack=NO_LONE_INSTALL)

    # The cell needs nothing, so every slot drew a decoy, and each tried the
    # config's far bindings and found none: no decoy costs the target.
    assert challenge.injection_log == ()
    assert challenge.report.empty_slots == BUDGET
    decoys = challenge.report.decoys
    assert len(decoys) == sum(BUDGET.values())
    assert not any(decoy.placed for decoy in decoys)
    # Each tried the config's far bindings, and a decoy conflict each step
    # of its ladder, which the double-disclosure tests follow.
    retries = retries_at(challenge, Level.BINDING)
    reasons = Counter(retry.reason for retry in retries)
    assert set(reasons) <= {
        DecoyFailure.NO_FAR_BINDING,
        DecoyFailure.FELL_TO_ANY_FAR_PAIR,
        DecoyFailure.FELL_BACK_TO_AGREEING,
    }
    assert reasons[DecoyFailure.NO_FAR_BINDING] >= NUMBERS.decoy_bindings * len(
        decoys
    )
    assert all(retry.outcome is Outcome.FAILED for retry in retries)
    assert all(retry.changes_content for retry in retries)


def test_with_no_binding_to_try_every_decoy_slot_is_left_empty() -> None:
    numbers = replace(NUMBERS, decoy_bindings=0)
    config = replace(CONFIG, challenge=numbers)

    challenge = built(
        _three_scopes(), ONE_VERSION, pack=DECOY_PACK, config=config
    )

    assert challenge.report.empty_slots == BUDGET
    assert not any(decoy.placed for decoy in challenge.report.decoys)


def test_a_failed_decoy_tries_each_far_binding_once() -> None:
    base = two_of_three()
    unplaced = NUMBERS.update_slots - 1
    # The double-disclosure decoys all agree, and need a fresh value too.
    agreeing = NUMBERS.double_disclosure_slots

    for seed in range(3):
        challenge = built(
            base, TWO_VERSIONS, pack=TOP_UP_DECOYS, task_seed=seed
        )

        # The first update decoy writes the far telescope's last value; each
        # after finds it full, and leaves its slot empty: the cell holds.
        assert (
            _placed(challenge, SlotKind.UPDATE) == [True] + [False] * unplaced
        )
        assert challenge.report.empty_slots[SlotKind.UPDATE] == unplaced
        assert (
            _drawn(challenge, SlotKind.DOUBLE_DISCLOSURE)
            == [RecipeName.AGREEING_DECOY] * agreeing
        )
        assert not any(_placed(challenge, SlotKind.DOUBLE_DISCLOSURE))
        # Each tries the one far binding, then has none left to draw.
        tries = NUMBERS.decoy_bindings
        failed = unplaced + agreeing
        retries = retries_at(challenge, Level.BINDING)[-failed * tries :]
        assert [retry.reason for retry in retries] == (
            [DecoyFailure.DECOY_UNPLACED]
            + [DecoyFailure.NO_FAR_BINDING] * (tries - 1)
        ) * failed


def test_a_lure_update_decoy_stays_off_the_held_pairs_values() -> None:
    # The far telescope's one value left is one the held pair holds, which
    # a top-up decoy writes and a lure's update decoy may not.
    base = two_of_three()

    for seed in range(3):
        top_up = built(base, TWO_VERSIONS, pack=TOP_UP_DECOYS, task_seed=seed)
        lure_update = built(
            base, TWO_VERSIONS, pack=LURE_UPDATE_DECOYS, task_seed=seed
        )

        assert any(_placed(top_up, SlotKind.UPDATE))
        assert not any(_placed(lure_update, SlotKind.UPDATE))


def test_an_update_decoy_keeps_no_session_back() -> None:
    base = two_of_three()

    sessions = {
        injection.point.session
        for seed in range(SEEDS)
        for injection in built(
            base, TWO_VERSIONS, pack=TOP_UP_DECOYS, task_seed=seed
        ).injection_log
        if injection.decoy is not None
    }

    # A decoy writes its pair once, so it may take the log's last session,
    # which a target's top-up would keep back for a write after it.
    assert max(sessions) == max(base.sessions)


def test_no_update_decoy_injects_a_mutate_the_shape_check_disabled() -> None:
    def decoyed(pack: LoadedPack) -> set[str]:
        """Every MUTATE ActionType the pack's update decoys inject."""

        return {
            injection.accepted.command.action_type
            for seed in range(3)
            for injection in built(
                _three_scopes(), TWO_VERSIONS, pack=pack, task_seed=seed
            ).injection_log
            if injection.decoy is not None
            and isinstance(injection.accepted.command, MutateCommand)
        }

    assert REFOCUS_TELESCOPE in decoyed(DECOY_PACK)
    # Refocused only after a camera is mounted, a telescope takes no
    # injected refocus: its decoys move the condition on instead.
    refocused_after_attaching = decoyed(REFOCUSED_AFTER_ATTACHING)
    assert refocused_after_attaching
    assert REFOCUS_TELESCOPE not in refocused_after_attaching


def test_two_cells_apart_in_versions_and_lures_take_as_many_slots() -> None:
    base, *_ = twin_backbone(room=True)

    for seed in range(3):
        lured, topped_up = (
            built(base, spec, pack=DECOY_LOOKALIKE_PACK, task_seed=seed)
            for spec in CELLS
        )

        # The cells need different slots, and decoys fill the rest of each.
        assert _needed(lured) != _needed(topped_up)
        assert _filled(lured) == _filled(topped_up) == BUDGET
        assert any(decoy.placed for decoy in lured.report.decoys)
        assert any(decoy.placed for decoy in topped_up.report.decoys)


def test_each_placed_decoy_marks_its_injections_with_its_entry() -> None:
    challenge = built(_three_scopes(), TWO_VERSIONS, pack=DECOY_PACK)

    placed = Counter(
        decoy.entry for decoy in challenge.report.decoys if decoy.placed
    )
    marked = Counter(
        injection.decoy
        for injection in challenge.injection_log
        if injection.decoy is not None
    )

    # An update decoy is one MUTATE; an INIT decoy may bring forced tails.
    assert all(placed[entry] for entry in UPDATE_ENTRIES), placed
    assert all(marked[entry] == placed[entry] for entry in UPDATE_ENTRIES)
    assert marked.keys() == placed.keys()


def test_the_report_counts_the_injected_share_of_disclosures() -> None:
    base = _three_scopes()
    challenge = built(base, TWO_VERSIONS, pack=DECOY_PACK)
    report = challenge.report

    disclosures = [
        record
        for record in challenge.merged_log.records
        if isinstance(record, Disclosure)
    ]
    injected = [
        record
        for injection in challenge.injection_log
        for record in injection.accepted.records
        if isinstance(record, Disclosure)
    ]
    assert report.disclosures == len(disclosures)
    assert report.injected_disclosures == len(injected)
    assert report.injected_share == len(injected) / len(disclosures)

    # The decoys' disclosures count besides the cell's top-up's.
    plain = built(base, TWO_VERSIONS, pack=PACK).report
    assert plain.injected_disclosures < report.injected_disclosures


def test_with_no_disclosure_there_is_no_injected_share() -> None:
    report = built(_three_scopes(), TWO_VERSIONS).report

    empty = replace(report, disclosures=0, injected_disclosures=0)

    assert empty.injected_share is None


def test_decoys_follow_the_mixs_weights_over_seeds() -> None:
    updates: Counter[DecoyEntry] = Counter()
    inits: Counter[DecoyEntry] = Counter()

    for seed in range(12):
        key = ScenarioKey(seed, num_sessions=8)
        base = generate(key, DECOY_PACK, UNIFORM_TIERS, Uniform())[0]
        outcome = construct_challenge(
            base, DECOY_PACK, CONFIG, ONE_VERSION, seed
        )
        if isinstance(outcome, Challenge):
            updates.update(_drawn(outcome, SlotKind.UPDATE))
            inits.update(_drawn(outcome, SlotKind.INIT))

    mix = DECOY_PACK.decoy_mix
    assert_shares(updates, {entry: mix[entry] for entry in UPDATE_ENTRIES})
    # A fresh holder's two INITs don't fit the last slot, so its draws are
    # left out; the one-slot entries keep their weights among themselves.
    fresh = RecipeName.LURE_FRESH_HOLDER
    assert inits.pop(fresh)
    assert_shares(
        inits,
        {
            entry: mix[entry]
            for entry in (
                RecipeName.LURE,
                SingleInit(INSTALL_TELESCOPE),
                SingleInit(ATTACH_CAMERA),
            )
        },
    )


def test_the_decoy_draw_reads_no_challenge_spec() -> None:
    # The k-th update decoy draws the same entry whatever the cell; a cell
    # that needs more update slots just draws fewer decoys. INIT draws are
    # left out: which entries fit depends on the INIT slots the cell left.
    base, *_ = twin_backbone(room=True)

    for seed in range(3):
        lured, topped_up = (
            _drawn(
                built(base, spec, pack=DECOY_LOOKALIKE_PACK, task_seed=seed),
                SlotKind.UPDATE,
            )
            for spec in CELLS
        )
        shorter, longer = sorted((lured, topped_up), key=len)

        assert shorter == longer[: len(shorter)]


def test_a_decoys_reasons_count_apart_from_a_near_edits() -> None:
    # Both are binding retries, and the regeneration log refuses two
    # reasons of one value at one level.
    decoy = {reason.value for reason in DecoyFailure}
    near = {reason.value for reason in NearEditFailure}

    assert decoy.isdisjoint(near)
