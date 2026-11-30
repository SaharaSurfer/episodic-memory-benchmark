from collections import Counter
from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    ConflictStep,
    Decoy,
    DecoyFailure,
    Injection,
    SlotKind,
)
from mbench.challenge.spec import Status
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    ConflictingDoubleDisclosureCommand,
)
from mbench.core.records.ids import NodeId
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import DecoyEntry
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    assert_shares,
    built,
    retries_at,
)
from tests.challenge.writer import (
    AGREEING_CONDITION_DECOYS,
    AGREEING_REFOCUSED_AFTER_ATTACHING,
    CONDITION_CONFLICT_DECOYS,
    CONFLICT_DECOYS,
    QUARTER_CONFLICT_DECOYS,
    STATUS_CONFLICT_DECOYS,
    UNCONTESTABLE_CONFLICT_DECOYS,
    contestable_scopes,
)
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MOUNT_CODE,
    REFOCUS_TELESCOPE,
)

NUMBERS = CONFIG.challenge
SEEDS = range(4)
CONFLICTING = replace(ONE_VERSION, status=Status.CONFLICTING)


def _double_disclosure_decoys(challenge: Challenge) -> list[Decoy]:
    """The decoys drawn for double-disclosure slots, in order."""

    return [
        decoy
        for decoy in challenge.report.decoys
        if decoy.kind is SlotKind.DOUBLE_DISCLOSURE
    ]


def _placed(challenge: Challenge) -> list[Injection]:
    """The double-disclosure decoys' injections, in placement order."""

    return [
        injection
        for injection in challenge.injection_log
        if injection.decoy is not None
        and injection.slot.kind is SlotKind.DOUBLE_DISCLOSURE
    ]


def _contested(
    challenge: Challenge,
) -> list[ConflictingDoubleDisclosureCommand]:
    """Each placed decoy conflict, checked to be one."""

    commands = []
    for injection in _placed(challenge):
        command = injection.accepted.command
        assert isinstance(command, ConflictingDoubleDisclosureCommand)
        assert injection.decoy is RecipeName.CONFLICT
        commands.append(command)

    return commands


def _mount(challenge: Challenge, entity: NodeId) -> ValueClass:
    """The telescope's mount code, its anchor, read off G_noisy."""

    *_, latest = challenge.g_noisy.update_chain((entity, MOUNT_CODE))

    return latest.value


def _asked_mount(challenge: Challenge) -> ValueClass:
    """The mount code of the telescope the question names."""

    return challenge.target_spec.selector.anchor.values[MOUNT_CODE]


def _steps(challenge: Challenge) -> list[ConflictStep | None]:
    """The ladder step each double-disclosure decoy was placed at."""

    return [decoy.step for decoy in _double_disclosure_decoys(challenge)]


def test_a_decoy_conflict_takes_a_far_entity_on_the_asked_relation() -> None:
    base = contestable_scopes(CONFLICT_DECOYS)

    for seed in SEEDS:
        challenge = built(
            base, ONE_VERSION, pack=CONFLICT_DECOYS, task_seed=seed
        )

        # Both slots draw a conflict, and each finds a far telescope's
        # magnification: there are two, one for each.
        assert (
            _steps(challenge)
            == [ConflictStep.ASKED_RELATION] * NUMBERS.double_disclosure_slots
        )
        contested = _contested(challenge)
        assert len(contested) == NUMBERS.double_disclosure_slots
        assert all(command.relation == MAGNIFICATION for command in contested)
        # Two far telescopes, neither the one asked.
        mounts = {_mount(challenge, command.referent) for command in contested}
        assert len(mounts) == 2
        assert _asked_mount(challenge) not in mounts


def test_a_decoy_conflict_on_an_asked_status_takes_a_far_entitys() -> None:
    base = contestable_scopes(STATUS_CONFLICT_DECOYS)

    for seed in SEEDS:
        challenge = built(
            base, ONE_VERSION, pack=STATUS_CONFLICT_DECOYS, task_seed=seed
        )

        # Each takes a far telescope's condition, which seals the whole
        # telescope; the property suite checks the seal.
        assert (
            _steps(challenge)
            == [ConflictStep.ASKED_RELATION] * NUMBERS.double_disclosure_slots
        )
        contested = _contested(challenge)
        assert len(contested) == NUMBERS.double_disclosure_slots
        assert all(command.relation == CONDITION for command in contested)
        mounts = {_mount(challenge, command.referent) for command in contested}
        assert len(mounts) == 2
        assert _asked_mount(challenge) not in mounts


def test_with_no_far_entity_of_the_asked_type_to_contest_any_far_pair_is() -> (
    None
):
    # A far telescope's condition has one move left to contest, so the
    # conflict takes its magnification, a far pair that isn't once.
    base = contestable_scopes(CONDITION_CONFLICT_DECOYS)

    for seed in SEEDS:
        challenge = built(
            base, ONE_VERSION, pack=CONDITION_CONFLICT_DECOYS, task_seed=seed
        )

        assert (
            _steps(challenge)
            == [ConflictStep.ANY_FAR_PAIR] * NUMBERS.double_disclosure_slots
        )
        contested = _contested(challenge)
        assert len(contested) == NUMBERS.double_disclosure_slots
        assert all(command.relation == MAGNIFICATION for command in contested)

        # Each climb is logged, with the step it reached succeeding.
        climbs = [
            retry
            for retry in retries_at(challenge, Level.BINDING)
            if retry.reason is DecoyFailure.FELL_TO_ANY_FAR_PAIR
        ]
        assert [retry.outcome for retry in climbs] == [
            Outcome.SUCCEEDED
        ] * NUMBERS.double_disclosure_slots


def test_with_no_far_pair_to_contest_the_slot_agrees() -> None:
    # The owner states every change, so no pair may be contested.
    pack = UNCONTESTABLE_CONFLICT_DECOYS
    base = contestable_scopes(pack)

    for seed in SEEDS:
        challenge = built(base, ONE_VERSION, pack=pack, task_seed=seed)

        decoys = _double_disclosure_decoys(challenge)
        assert [(decoy.entry, decoy.step) for decoy in decoys] == [
            (RecipeName.CONFLICT, ConflictStep.AGREEING)
        ] * NUMBERS.double_disclosure_slots
        placed = _placed(challenge)
        assert len(placed) == NUMBERS.double_disclosure_slots
        for injection in placed:
            assert injection.decoy is RecipeName.AGREEING_DECOY
            command = injection.accepted.command
            assert isinstance(command, AgreeingDoubleDisclosureCommand)

        reasons = [
            (retry.reason, retry.outcome)
            for retry in retries_at(challenge, Level.BINDING)
            if retry.reason
            in (
                DecoyFailure.FELL_TO_ANY_FAR_PAIR,
                DecoyFailure.FELL_BACK_TO_AGREEING,
            )
        ]
        assert (
            reasons
            == [
                (DecoyFailure.FELL_TO_ANY_FAR_PAIR, Outcome.FAILED),
                (DecoyFailure.FELL_BACK_TO_AGREEING, Outcome.SUCCEEDED),
            ]
            * NUMBERS.double_disclosure_slots
        )


def test_an_agreeing_decoy_is_never_on_a_status() -> None:
    pack = AGREEING_CONDITION_DECOYS

    for seed in SEEDS:
        # With a far magnification, each agreeing decoy takes one.
        magnified = built(
            contestable_scopes(pack), ONE_VERSION, pack=pack, task_seed=seed
        )
        assert len(_placed(magnified)) == NUMBERS.double_disclosure_slots

        # With none, the only far pair that isn't once is a condition, a
        # status: the agreeing decoys find no binding, and their slots are
        # left empty.
        unmagnified = built(
            contestable_scopes(pack, magnified=False),
            ONE_VERSION,
            pack=pack,
            task_seed=seed,
        )
        decoys = _double_disclosure_decoys(unmagnified)
        assert [(decoy.entry, decoy.placed) for decoy in decoys] == [
            (RecipeName.AGREEING_DECOY, False)
        ] * NUMBERS.double_disclosure_slots
        assert not _placed(unmagnified)
        assert (
            unmagnified.report.empty_slots[SlotKind.DOUBLE_DISCLOSURE]
            == NUMBERS.double_disclosure_slots
        )


def test_under_conflicting_the_targets_conflict_leaves_one_decoy_slot() -> None:
    base = contestable_scopes(CONFLICT_DECOYS)

    for seed in SEEDS:
        challenge = built(
            base, CONFLICTING, pack=CONFLICT_DECOYS, task_seed=seed
        )

        own, decoy = (
            injection
            for injection in challenge.injection_log
            if injection.slot.kind is SlotKind.DOUBLE_DISCLOSURE
        )
        assert own.decoy is None
        assert decoy.decoy is RecipeName.CONFLICT
        assert {own.slot.index, decoy.slot.index} == {0, 1}
        assert len(_double_disclosure_decoys(challenge)) == 1


def test_decoy_conflicts_are_drawn_by_the_conflict_weight_over_seeds() -> None:
    pack = QUARTER_CONFLICT_DECOYS
    base = contestable_scopes(pack)
    drawn: Counter[DecoyEntry] = Counter()

    for seed in range(40):
        challenge = built(base, ONE_VERSION, pack=pack, task_seed=seed)
        drawn.update(
            decoy.entry for decoy in _double_disclosure_decoys(challenge)
        )

    mix = pack.decoy_mix
    assert_shares(
        drawn,
        {
            entry: mix[entry]
            for entry in (RecipeName.CONFLICT, RecipeName.AGREEING_DECOY)
        },
    )


def test_no_agreeing_decoy_mirrors_a_mutate_the_shape_check_disabled() -> None:
    pack = AGREEING_REFOCUSED_AFTER_ATTACHING

    for seed in SEEDS:
        # A far magnification takes each agreeing decoy, by a refocus.
        agreed = built(
            contestable_scopes(AGREEING_CONDITION_DECOYS),
            ONE_VERSION,
            pack=AGREEING_CONDITION_DECOYS,
            task_seed=seed,
        )
        commands = [injection.accepted.command for injection in _placed(agreed)]
        assert len(commands) == NUMBERS.double_disclosure_slots
        for command in commands:
            assert isinstance(command, AgreeingDoubleDisclosureCommand)
            assert command.action_type == REFOCUS_TELESCOPE

        # Refocused only after a camera is mounted, a magnification takes
        # none, and a condition, a status, never does: the slots are empty.
        unagreed = built(
            contestable_scopes(pack), ONE_VERSION, pack=pack, task_seed=seed
        )
        assert not _placed(unagreed)
        assert (
            unagreed.report.empty_slots[SlotKind.DOUBLE_DISCLOSURE]
            == NUMBERS.double_disclosure_slots
        )
