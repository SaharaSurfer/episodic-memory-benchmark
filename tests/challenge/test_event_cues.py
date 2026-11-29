from dataclasses import fields, replace

import pytest

from mbench.challenge.cue import (
    EVENT_FORMS,
    CueEvent,
    CueForm,
    DatedCue,
    cue_forms,
)
from mbench.challenge.spec import Mode
from mbench.config import CueWeights
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import CONFIG, ONE_VERSION, built
from tests.challenge.disclosed import FIRST_DATE, Disclosed
from tests.challenge.writer import PACK, Writer
from tests.packs.base.pack import CONDITION, MAGNIFICATION
from tests.packs.base.values import (
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    OBSERVING,
    REPAIRING,
    RETIRED,
    SOUTH,
)

ASKED = NodeId("asked")
OTHER = NodeId("other")
THIRD = NodeId("third")
# The asked telescope's magnification, the pair every case here asks about.
PAIR = (ASKED, MAGNIFICATION)


def _installed(disclosed: Disclosed, entity: str, session: int) -> NodeId:
    """Install a telescope observing at low magnification; its node's id."""

    disclosed.say(session, entity, CONDITION, OBSERVING)

    return disclosed.say(session, entity, MAGNIFICATION, LOW)


def _event_cues(
    disclosed: Disclosed,
    asked: NodeId,
    barred: frozenset[NodeId] = frozenset(),
) -> list[DatedCue]:
    """The event cues naming the asked node's session, the pair's its own."""

    cues = cue_forms(
        disclosed.log,
        disclosed.graph,
        PACK,
        PAIR,
        frozenset({disclosed.node(asked)}),
        barred,
    )

    return [cue for cue in cues if cue.form in EVENT_FORMS]


def _events(cues: list[DatedCue], form: CueForm) -> list[CueEvent | None]:
    """The events the cues of the form name, in order."""

    return [cue.event for cue in cues if cue.form is form]


def test_an_init_of_the_version_asked_is_its_own_event() -> None:
    disclosed = Disclosed()
    asked = _installed(disclosed, ASKED, 1)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OWN) == [CueEvent(ASKED)]


def test_another_init_in_the_session_names_the_entity_it_created() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)
    _installed(disclosed, OTHER, 2)

    cues = _event_cues(disclosed, asked)

    # Its two first values are its INIT's, so they name one event.
    assert _events(cues, CueForm.EVENT_OTHER) == [CueEvent(OTHER)]


def _status_moves(*statuses: ValueClass) -> Disclosed:
    """The asked telescope refocused in the last session, as the other moves.

    The other is installed observing in session 1 and moves to each status
    in turn, a session each.
    """

    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 1)
    for session, status in enumerate(statuses, start=2):
        disclosed.say(session, OTHER, CONDITION, status)

    return disclosed


def test_a_status_move_to_a_status_held_once_is_an_event() -> None:
    disclosed = _status_moves(REPAIRING, RETIRED)
    asked = disclosed.say(3, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OTHER) == [
        CueEvent(OTHER, CONDITION, RETIRED)
    ]


def test_a_status_move_back_to_an_earlier_status_is_no_event() -> None:
    disclosed = _status_moves(REPAIRING, OBSERVING)
    asked = disclosed.say(3, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    # Observing twice, so "when it was put back in use" names two sessions.
    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_a_status_move_to_a_status_held_again_later_is_no_event() -> None:
    disclosed = _status_moves(REPAIRING, OBSERVING, REPAIRING)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_a_pairs_one_update_after_its_first_value_is_an_event() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 1)
    disclosed.say(2, OTHER, MAGNIFICATION, HIGH)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OWN) == [CueEvent(ASKED, MAGNIFICATION)]
    assert _events(cues, CueForm.EVENT_OTHER) == [
        CueEvent(OTHER, MAGNIFICATION)
    ]


def test_a_pair_updated_twice_after_its_first_value_has_no_event() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 1)
    disclosed.say(2, OTHER, MAGNIFICATION, HIGH)
    disclosed.say(2, ASKED, MAGNIFICATION, HIGH)
    disclosed.say(3, OTHER, MAGNIFICATION, EXTREME)
    asked = disclosed.say(3, ASKED, MAGNIFICATION, EXTREME)

    # "When the magnification was changed" names sessions 2 and 3 alike.
    assert _event_cues(disclosed, asked) == []


def test_a_first_value_written_after_its_entitys_init_is_no_event() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    disclosed.say(1, OTHER, CONDITION, OBSERVING)
    disclosed.say(2, OTHER, MAGNIFICATION, LOW)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    # "When its magnification was first given" is told from no other write
    # by anything the graph shows, as an INIT or an update would be.
    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_a_version_asked_written_after_its_entitys_init_has_no_own_event() -> (
    None
):
    disclosed = Disclosed()
    disclosed.say(1, ASKED, CONDITION, OBSERVING)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, LOW)

    assert _event_cues(disclosed, asked) == []


def test_a_session_of_several_events_offers_each_in_a_stable_order() -> None:
    disclosed = _status_moves(REPAIRING, RETIRED)
    _installed(disclosed, THIRD, 3)
    disclosed.say(3, OTHER, MAGNIFICATION, HIGH)
    asked = disclosed.say(3, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OWN) == [CueEvent(ASKED, MAGNIFICATION)]
    assert _events(cues, CueForm.EVENT_OTHER) == [
        CueEvent(OTHER, CONDITION, RETIRED),
        CueEvent(OTHER, MAGNIFICATION),
        CueEvent(THIRD),
    ]


def test_another_event_on_a_barred_entity_is_never_named() -> None:
    disclosed = _status_moves(REPAIRING, RETIRED)
    asked = disclosed.say(3, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked, barred=frozenset({OTHER}))

    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_another_event_on_the_asked_entity_is_never_named() -> None:
    disclosed = _status_moves()
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)
    disclosed.say(2, ASKED, CONDITION, RETIRED)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_a_contested_write_is_never_named() -> None:
    disclosed = _status_moves()
    disclosed.say(2, OTHER, CONDITION, REPAIRING)
    disclosed.say(2, OTHER, CONDITION, RETIRED)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    # Each half writes a status the chain holds once, yet both together
    # show that two were given.
    assert _events(cues, CueForm.EVENT_OTHER) == []


def test_a_conflict_asked_as_its_two_halves_has_no_own_event() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 2)
    halves = (
        disclosed.say(2, ASKED, MAGNIFICATION, HIGH),
        disclosed.say(2, ASKED, MAGNIFICATION, EXTREME),
    )
    graph = disclosed.graph

    cues = cue_forms(
        disclosed.log,
        graph,
        PACK,
        PAIR,
        frozenset(disclosed.node(half) for half in halves),
        frozenset(),
    )

    # Asked as two versions, it has no one write of its own to be named by;
    # the other's INIT in the conflict session is still named.
    assert [cue.form for cue in cues] == [
        CueForm.EVENT_OTHER,
        CueForm.EXACT,
    ]


def test_an_event_writing_the_value_asked_is_never_named() -> None:
    disclosed = _status_moves(REPAIRING, RETIRED)
    disclosed.say(3, ASKED, CONDITION, RETIRED)
    graph = disclosed.graph
    (asked,) = graph.latest((ASKED, CONDITION))

    cues = cue_forms(
        disclosed.log,
        graph,
        PACK,
        (ASKED, CONDITION),
        frozenset({asked}),
        frozenset(),
    )

    # "When it was retired" asking its status, or "when the other one was
    # retired", would each say the answer.
    assert [cue.form for cue in cues] == [CueForm.EXACT]


def test_a_cues_event_holds_entity_relation_and_value_alone() -> None:
    assert [field.name for field in fields(CueEvent)] == [
        "entity",
        "relation",
        "value",
    ]


def test_an_event_form_needs_an_event_and_a_date_form_none() -> None:
    with pytest.raises(ValueError, match="event_own cue with event None"):
        DatedCue(CueForm.EVENT_OWN, FIRST_DATE)
    with pytest.raises(ValueError, match="exact cue with event"):
        DatedCue(CueForm.EXACT, FIRST_DATE, CueEvent(ASKED))


# Only the event forms weigh anything, so every cue drawn is an event.
EVENTS_ALONE = replace(
    CONFIG,
    challenge=replace(
        CONFIG.challenge,
        cue_weights=CueWeights(event=1, coarse=0, exact=0, exact_share=0),
    ),
)


def test_a_built_cue_at_one_version_always_offers_its_own_init() -> None:
    writer = Writer()
    installed = {
        session: writer.install(session, mount)
        for session, mount in enumerate((NORTH, SOUTH, EAST), start=1)
    }

    drawn = []
    for seed in range(10):
        challenge = built(
            writer.log,
            replace(ONE_VERSION, mode=Mode.DATED),
            task_seed=seed,
            config=EVENTS_ALONE,
        )
        cue = challenge.target_spec.cue
        assert cue is not None
        (session,) = challenge.evaluation_key.evidence

        # Every relation of a telescope at one version was written by its
        # INIT alone.
        assert CueForm.EVENT_OWN in challenge.report.cue_forms
        if cue.form is CueForm.EVENT_OWN:
            assert cue.event == CueEvent(installed[session])
        drawn.append(cue.form)

    assert CueForm.EVENT_OWN in drawn
