from dataclasses import replace

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    DROP,
    DisclosureStep,
    Existing,
    InitStep,
    Intent,
    MutateStep,
)
from mbench.packs.loader import load
from mbench.packs.spec import Framing, LoadedDisclosureStep
from tests.packs.base.behaviour import (
    LOGBOOK,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    BASE_PACK,
    INSTALL_TELESCOPE,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
    STARGAZER,
    TELESCOPE,
)

ASK_ABOUT = "ask_about"


def _repair_errand(name: str, *steps: MutateStep) -> Intent:
    """An errand on one telescope taking these steps in turn."""

    # Each in a later session, as each repair writes the status.
    first, *later = steps
    windowed = (replace(step, after=(1, 2), then=DROP) for step in later)

    return Intent(
        name, roles={SCOPE: Existing(TELESCOPE)}, steps=(first, *windowed)
    )


def _repair_step(initiator: str, source: str | None = None) -> MutateStep:
    """The repair of the scope, by the initiator, stated by the source."""

    return MutateStep(
        REPAIR_TELESCOPE, referent=SCOPE, initiator=initiator, source=source
    )


def _asking(step: DisclosureStep) -> Intent:
    """An errand asking about one telescope with this step."""

    return Intent(ASK_ABOUT, roles={SCOPE: Existing(TELESCOPE)}, steps=(step,))


def test_an_action_type_has_a_framing_per_initiator_of_its_steps() -> None:
    # Neither step names a source, so each takes its initiator's default.
    by_astronomer = _repair_errand(
        "by_astronomer", _repair_step(ASTRONOMER.name)
    )
    by_both = _repair_errand(
        "by_both", _repair_step(OBSERVATORY.name), _repair_step(ASTRONOMER.name)
    )

    loaded = load(with_intents(by_astronomer, by_both))

    assert loaded.framings[REPAIR_TELESCOPE] == (
        Framing(ASTRONOMER.name, STARGAZER.id),
        Framing(OBSERVATORY.name, LOGBOOK),
    )


def test_a_step_naming_a_source_keeps_it_as_a_framing_of_its_own() -> None:
    intent = _repair_errand(
        "said_and_logged",
        _repair_step(ASTRONOMER.name),
        _repair_step(ASTRONOMER.name, source=LOGBOOK),
    )

    loaded = load(with_intents(intent))

    assert loaded.framings[REPAIR_TELESCOPE] == (
        Framing(ASTRONOMER.name, STARGAZER.id),
        Framing(ASTRONOMER.name, LOGBOOK),
    )


def test_a_pack_with_no_behaviour_block_has_empty_framing_lists() -> None:
    loaded = load(BASE_PACK)

    assert loaded.framings[REFOCUS_TELESCOPE] == ()


def test_a_disclosure_step_loads_with_its_role_source_and_initiator() -> None:
    step = DisclosureStep(SCOPE, initiator=ASTRONOMER.name, source=LOGBOOK)

    loaded = load(with_intents(_asking(step)))

    assert loaded.intents[ASK_ABOUT].steps == (
        LoadedDisclosureStep(SCOPE, initiator=ASTRONOMER.name, source=LOGBOOK),
    )


def test_a_disclosure_step_adds_no_framing() -> None:
    # The pack's steps never pair the astronomer with the logbook, so a
    # framing taken from the disclosure could not hide among them.
    step = DisclosureStep(SCOPE, initiator=ASTRONOMER.name, source=LOGBOOK)

    loaded = load(with_intents(_asking(step)))

    assert loaded.framings == load(SYNTHETIC_PACK).framings


def test_a_role_a_disclosure_step_reads_but_lacks_is_undeclared() -> None:
    # An actor's name, so the test fails if roles were checked against actors.
    step = DisclosureStep(
        ASTRONOMER.name, initiator=ASTRONOMER.name, source=LOGBOOK
    )

    error = load_error(with_intents(_asking(step)))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (ASK_ABOUT, ASTRONOMER.name)


def test_a_disclosure_step_may_read_a_role_another_step_creates() -> None:
    intent = Intent(
        "install_and_ask",
        roles={},
        steps=(
            InitStep(
                INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
            ),
            DisclosureStep(SCOPE, initiator=ASTRONOMER.name, source=LOGBOOK),
        ),
    )

    assert "install_and_ask" in load(with_intents(intent)).intents


def test_the_contestable_initiators_read_the_framings_the_intents_give() -> (
    None
):
    # The astronomer owns the world and its speaker states every repair; the
    # logbook states every return, the observatory's.
    loaded = load(SYNTHETIC_PACK)

    assert loaded.contestable_initiators[REPAIR_TELESCOPE] == frozenset()
    assert loaded.contestable_initiators[RETURN_TELESCOPE] == {OBSERVATORY.name}
