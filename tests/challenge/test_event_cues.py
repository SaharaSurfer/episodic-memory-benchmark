from dataclasses import fields, replace

import pytest

from mbench.challenge.construction import Anchor
from mbench.challenge.cue import (
    EVENT_FORMS,
    CueEvent,
    CueForm,
    DatedCue,
    cue_forms,
)
from mbench.challenge.spec import Mode
from mbench.core.folds.graph import Pair
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from tests.challenge.building import EVENTS_ALONE, ONE_VERSION, built
from tests.challenge.disclosed import FIRST_DATE, Disclosed
from tests.challenge.writer import PACK, Writer
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNT_CODE,
    TELESCOPE,
)
from tests.packs.base.samplers import INSTALLED_ON, install_day_pack_dated_by
from tests.packs.base.values import (
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    OBSERVING,
    REPAIRING,
    RETIRED,
    SMALL,
    SOUTH,
    STORED,
    MountCode,
)

ASKED = NodeId("asked")
OTHER = NodeId("other")
THIRD = NodeId("third")
# The asked telescope's magnification, the pair every case here asks about.
PAIR = (ASKED, MAGNIFICATION)
# How a cue names the other telescopes: by the mount code each is installed
# with, its name.
OTHER_ANCHOR = Anchor(TELESCOPE, {MOUNT_CODE: MountCode("other")})
THIRD_ANCHOR = Anchor(TELESCOPE, {MOUNT_CODE: MountCode("third")})


def _installed(disclosed: Disclosed, entity: str, session: int) -> NodeId:
    """Install a telescope observing at low magnification; its node's id.

    Its mount code is its name, so no two telescopes share an anchor.
    """

    disclosed.say(session, entity, MOUNT_CODE, MountCode(entity))
    disclosed.say(session, entity, CONDITION, OBSERVING)

    return disclosed.say(session, entity, MAGNIFICATION, LOW)


def _event_cues(
    disclosed: Disclosed,
    asked: NodeId,
    barred: frozenset[NodeId] = frozenset(),
    pair: Pair = PAIR,
) -> list[DatedCue]:
    """The event cues naming the asked node's session on the pair."""

    cues = cue_forms(
        disclosed.log,
        disclosed.graph,
        PACK,
        pair,
        frozenset({disclosed.node(asked)}),
        barred,
    )

    return [cue for cue in cues if cue.form in EVENT_FORMS]


def _events(cues: list[DatedCue], form: CueForm) -> list[CueEvent | None]:
    """The events the cues of the form name, in order."""

    return [cue.event for cue in cues if cue.form is form]


# The asked telescope's values after its first, in the order written.
LATER_VALUES: dict[str, list[ValueClass]] = {
    MAGNIFICATION: [HIGH, EXTREME, LOW],
    CONDITION: [REPAIRING, RETIRED, STORED],
}


def _event_cues_at(relation: str, versions: int, asked: int) -> list[DatedCue]:
    """The event cues of the asked telescope's relation at its version asked."""

    # Its INIT is in session 1, each later version in a session of its own.
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    for session, value in enumerate(
        LATER_VALUES[relation][: versions - 1], start=2
    ):
        disclosed.say(session, ASKED, relation, value)

    # Another telescope's INIT in every session is an event besides its own.
    for session in range(1, versions + 1):
        _installed(disclosed, f"other-{session}", session)

    pair = (ASKED, relation)
    node = disclosed.graph.update_chain(pair)[asked]

    return _event_cues(disclosed, node.id, pair=pair)


# Versions 1, 2 and 4, each asking its first and its last version, with the
# own event a value pair offers: its INIT's, or its one update's.
OWN_EVENTS: dict[tuple[int, int], CueEvent | None] = {
    (1, 0): CueEvent(),
    (2, 0): CueEvent(),
    (2, 1): CueEvent(relation=MAGNIFICATION),
    (4, 0): CueEvent(),
    (4, 3): None,
}
VERSIONS_ASKED = list(OWN_EVENTS)
VERSIONS_ASKED_IDS = ["1-first", "2-first", "2-last", "4-first", "4-last"]


@pytest.mark.parametrize(
    ("versions", "asked"), VERSIONS_ASKED, ids=VERSIONS_ASKED_IDS
)
def test_a_value_pair_offers_its_own_event_at_its_init_or_one_update(
    versions: int, asked: int
) -> None:
    cues = _event_cues_at(MAGNIFICATION, versions, asked)

    # The first version is its INIT's, unique whatever follows; a later one
    # is unique only as the pair's one update. Its cue target holds no
    # entity: the selector names it.
    own = OWN_EVENTS[versions, asked]
    assert _events(cues, CueForm.EVENT_OWN) == ([] if own is None else [own])


@pytest.mark.parametrize(
    ("versions", "asked"), VERSIONS_ASKED, ids=VERSIONS_ASKED_IDS
)
def test_a_status_pair_never_offers_its_own_event(
    versions: int, asked: int
) -> None:
    cues = _event_cues_at(CONDITION, versions, asked)

    # Every status event fixes what it writes, an INIT its type's entry
    # status, so "the condition when it was installed" says the answer.
    assert _events(cues, CueForm.EVENT_OWN) == []
    assert _events(cues, CueForm.EVENT_OTHER)


def test_a_once_relation_never_offers_its_own_event() -> None:
    # The asked telescope's mirror size, which no MUTATE writes, is set by
    # its INIT, in the session of another telescope's.
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    asked = disclosed.say(1, ASKED, MIRROR_SIZE, SMALL)
    _installed(disclosed, OTHER, 1)

    cues = cue_forms(
        disclosed.log,
        disclosed.graph,
        PACK,
        (ASKED, MIRROR_SIZE),
        frozenset({disclosed.node(asked)}),
        frozenset(),
    )

    # Set when the telescope is installed, "its mirror size when it was
    # installed" reads oddly; the other INIT and the dates still name it.
    assert [cue.form for cue in cues] == [
        CueForm.EVENT_OTHER,
        CueForm.COARSE,
        CueForm.EXACT,
    ]


def test_another_init_in_the_session_names_the_entity_it_created() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)
    _installed(disclosed, OTHER, 2)

    cues = _event_cues(disclosed, asked)

    # Its two first values are its INIT's, so they name one event.
    assert _events(cues, CueForm.EVENT_OTHER) == [CueEvent(OTHER_ANCHOR)]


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
        CueEvent(OTHER_ANCHOR, CONDITION, RETIRED)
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

    assert _events(cues, CueForm.EVENT_OWN) == [
        CueEvent(relation=MAGNIFICATION)
    ]
    assert _events(cues, CueForm.EVENT_OTHER) == [
        CueEvent(OTHER_ANCHOR, MAGNIFICATION)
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

    assert _events(cues, CueForm.EVENT_OWN) == [
        CueEvent(relation=MAGNIFICATION)
    ]
    assert _events(cues, CueForm.EVENT_OTHER) == [
        CueEvent(OTHER_ANCHOR, CONDITION, RETIRED),
        CueEvent(OTHER_ANCHOR, MAGNIFICATION),
        CueEvent(THIRD_ANCHOR),
    ]


def test_another_event_whose_anchor_names_two_entities_is_never_named() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 1)
    # A third telescope with the other's mount code, so "the telescope
    # other" could be either.
    disclosed.say(2, THIRD, MOUNT_CODE, MountCode("other"))
    disclosed.say(2, OTHER, CONDITION, RETIRED)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = _event_cues(disclosed, asked)

    assert _events(cues, CueForm.EVENT_OTHER) == []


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


def test_another_entitys_move_to_the_status_asked_is_named() -> None:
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

    # Refusing "when the other one was retired" would tell that the answer
    # is not retired; "when it was retired" says it, so is never offered.
    assert [(cue.form, cue.event) for cue in cues] == [
        (CueForm.EVENT_OTHER, CueEvent(OTHER_ANCHOR, CONDITION, RETIRED)),
        (CueForm.EXACT, None),
    ]


@pytest.mark.parametrize(
    ("pack", "named"),
    [(PACK, True), (load(install_day_pack_dated_by(INSTALLED_ON)), False)],
    ids=["undated", "own-dated"],
)
def test_another_event_is_named_only_if_its_entity_has_no_own_date(
    pack: LoadedPack, named: bool
) -> None:
    # Session 2 holds the other's INIT and the third's move, its only
    # events besides the asked telescope's own update.
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, THIRD, 1)
    _installed(disclosed, OTHER, 2)
    disclosed.say(2, THIRD, CONDITION, RETIRED)
    asked = disclosed.say(2, ASKED, MAGNIFICATION, HIGH)

    cues = cue_forms(
        disclosed.log,
        disclosed.graph,
        pack,
        PAIR,
        frozenset({disclosed.node(asked)}),
        frozenset(),
    )

    # Both twins show an own date beside its entity's events, which a
    # reader may date the cue by, apart from the session saying them.
    others = [
        CueEvent(OTHER_ANCHOR),
        CueEvent(THIRD_ANCHOR, CONDITION, RETIRED),
    ]
    assert _events(list(cues), CueForm.EVENT_OTHER) == (others if named else [])
    # Its own write is the asked telescope's, which the selector names.
    assert _events(list(cues), CueForm.EVENT_OWN) == [
        CueEvent(relation=MAGNIFICATION)
    ]


def test_a_cues_event_holds_entity_relation_and_value_alone() -> None:
    assert [field.name for field in fields(CueEvent)] == [
        "entity",
        "relation",
        "value",
    ]


# An event form needs an event and a date form none; only another event's
# cue target names its entity.
@pytest.mark.parametrize(
    ("form", "event"),
    [
        (CueForm.EVENT_OWN, None),
        (CueForm.EXACT, CueEvent(OTHER_ANCHOR)),
        (CueForm.EVENT_OWN, CueEvent(OTHER_ANCHOR)),
        (CueForm.EVENT_OTHER, CueEvent()),
    ],
    ids=["own-unset", "exact-set", "own-named", "other-unnamed"],
)
def test_a_cue_whose_event_does_not_fit_its_form_is_refused(
    form: CueForm, event: CueEvent | None
) -> None:
    with pytest.raises(ValueError, match=f"{form} cue with event"):
        DatedCue(form, FIRST_DATE, event)


def test_an_own_cue_names_the_session_of_the_entity_it_is_read_on() -> None:
    disclosed = Disclosed()
    _installed(disclosed, ASKED, 1)
    _installed(disclosed, OTHER, 2)
    cue = DatedCue(CueForm.EVENT_OWN, FIRST_DATE, CueEvent())

    # "When it was installed" names the session of whatever "it" is.
    assert cue.names(disclosed.log, disclosed.graph, ASKED) == {1}
    assert cue.names(disclosed.log, disclosed.graph, OTHER) == {2}


def test_only_a_value_pair_offers_its_own_init_in_a_built_cue() -> None:
    writer = Writer()
    mounts = dict(enumerate((NORTH, SOUTH, EAST), start=1))
    for session, mount in mounts.items():
        writer.install(session, mount)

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
        # INIT alone, which on its status says the entry status, and on a
        # once relation, its mirror size, reads oddly.
        relation = challenge.target_spec.selector.relation
        assert (CueForm.EVENT_OWN in challenge.report.cue_forms) == (
            relation == MAGNIFICATION
        )
        # An own event names no entity, and another never the one asked.
        if cue.form is CueForm.EVENT_OWN:
            assert cue.event == CueEvent()
        if cue.form is CueForm.EVENT_OTHER:
            assert cue.event is not None
            assert cue.event.entity != Anchor(
                TELESCOPE, {MOUNT_CODE: mounts[session]}
            )
        drawn.append(cue.form)

    assert CueForm.EVENT_OWN in drawn
