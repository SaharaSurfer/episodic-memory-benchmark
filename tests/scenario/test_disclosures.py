from mbench.core.records.commands import ReadCommand
from mbench.core.records.log import READ, Disclosure, IntentStep
from mbench.packs.loader import load
from tests.packs.base.behaviour import (
    ASK_ABOUT,
    ATTACH,
    INSTALL,
    LOGBOOK,
    RETIRE_LIVE,
    with_intents,
)
from tests.packs.base.pack import ATTACH_CAMERA, INSTALL_TELESCOPE, OBSERVATORY
from tests.scenario.scripted import First, created, generate_in_band


def test_a_picked_disclosure_step_reads_its_entity_with_its_framing() -> None:
    generated = generate_in_band(
        [INSTALL.name, First(ASK_ABOUT.name)],
        load(with_intents(ASK_ABOUT)),
        (12, 20),
    )

    (telescope,) = created(generated.base_log, INSTALL_TELESCOPE)
    install, ask = generated.base_log.accepted
    restated = [
        record
        for record in ask.records
        if isinstance(record, Disclosure) and record.action_type == READ
    ]
    (session,) = generated.report.sessions

    assert ask.command == ReadCommand(
        session=1,
        initiator=OBSERVATORY.name,
        source=LOGBOOK,
        entity=telescope.new_id,
    )
    assert ask.intent_step == IntentStep(ASK_ABOUT.name, step=0, instance=2)
    # The READ's disclosures are offered, and said, like any others.
    assert generated.chooser_log.picks[1].chosen.disclosures == len(restated)
    assert session.length == len(restated) + sum(
        isinstance(record, Disclosure) for record in install.records
    )


def test_an_open_typed_role_binds_live_entities_of_any_type() -> None:
    # Two telescopes, one retired, and a camera on the other, then a fresh
    # session's first offer.
    generated = generate_in_band(
        [
            INSTALL.name,
            INSTALL.name,
            First(RETIRE_LIVE.name),
            First(ATTACH.name),
        ],
        load(with_intents(ASK_ABOUT, RETIRE_LIVE)),
        (6, 7),
        num_sessions=4,
    )

    retired = generated.chooser_log.picks[2].chosen.binding
    (camera,) = created(generated.base_log, ATTACH_CAMERA)
    in_use = {
        (event.new_id,)
        for event in created(generated.base_log, INSTALL_TELESCOPE)
    } - {retired}
    last = generated.offers[-1]

    assert last.session == 4
    assert {
        candidate.binding
        for candidate in last.legal
        if candidate.intent == ASK_ABOUT.name
    } == in_use | {(camera.new_id,)}
