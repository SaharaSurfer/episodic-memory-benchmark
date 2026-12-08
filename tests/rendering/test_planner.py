from dataclasses import replace

import pytest

from mbench.packs.spec import SourceKind
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
    broker_view,
)
from mbench.rendering.planner import PlannedTurn, TurnKind, plan_session
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES

ACCOUNT = EntityView(
    handle="E1",
    type="DEPOSIT_ACCOUNT",
    mention="the savings account ending 4471",
    anchor_parts=("savings", "ending 4471"),
)
CARD = EntityView(
    handle="E2",
    type="CARD",
    mention="the debit card ending 8203",
    anchor_parts=("debit", "ending 8203"),
)
OPENING = Frame(
    action_type="OPEN_DEPOSIT_ACCOUNT",
    verb="opened {referent}",
    initiator="CLIENT",
    source="customer",
    source_kind=SourceKind.SPEAKER,
)
LETTER = Frame(
    action_type="CHANGE_ACCOUNT_FEE",
    verb="changed the monthly fee on {referent}",
    initiator="BANK",
    source="letter",
    source_kind=SourceKind.DOCUMENT,
)


def test_a_unit_holds_at_most_disclosures_per_turn(
    benchmark: Benchmark,
) -> None:
    session = _session(*[(ACCOUNT, OPENING)] * 4)

    assert plan_session(session, benchmark.pack, 3) == (
        PlannedTurn("customer", TurnKind.STATE, ("d1", "d2", "d3")),
        PlannedTurn("customer", TurnKind.STATE, ("d4",)),
    )


@pytest.mark.parametrize(
    ("entity", "frame"),
    [
        pytest.param(CARD, OPENING, id="entity"),
        pytest.param(
            ACCOUNT,
            replace(OPENING, action_type="CHANGE_ACCOUNT_FEE"),
            id="action type",
        ),
        pytest.param(
            ACCOUNT, replace(OPENING, initiator="BANK"), id="initiator"
        ),
        pytest.param(
            ACCOUNT,
            replace(OPENING, source="email", source_kind=SourceKind.DOCUMENT),
            id="source",
        ),
    ],
)
def test_a_change_of_frame_or_entity_starts_a_unit(
    entity: EntityView, frame: Frame, benchmark: Benchmark
) -> None:
    session = _session((ACCOUNT, OPENING), (entity, frame))

    assert [
        turn.labels for turn in plan_session(session, benchmark.pack, 3)
    ] == [
        ("d1",),
        ("d2",),
    ]


def test_a_speaker_states_its_own_and_a_document_falls_to_its_initiator(
    benchmark: Benchmark,
) -> None:
    session = _session(
        (ACCOUNT, OPENING),
        (ACCOUNT, replace(OPENING, source="operator")),
        (ACCOUNT, LETTER),
        (ACCOUNT, replace(LETTER, initiator="CLIENT")),
    )

    assert plan_session(session, benchmark.pack, 3) == (
        PlannedTurn("customer", TurnKind.STATE, ("d1",)),
        PlannedTurn("operator", TurnKind.STATE, ("d2",)),
        PlannedTurn("operator", TurnKind.STATE, ("d3",)),
        PlannedTurn("customer", TurnKind.STATE, ("d4",)),
    )


def test_a_document_whose_initiator_has_no_speaker_raises(
    benchmark: Benchmark,
) -> None:
    session = _session((ACCOUNT, replace(LETTER, initiator="REGULATOR")))

    with pytest.raises(ValueError, match="REGULATOR"):
        plan_session(session, benchmark.pack, 3)


@pytest.mark.parametrize("name", list(PLACES))
def test_every_label_is_in_one_turn_in_the_log_s_order(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    count = benchmark.config.broker.disclosures_per_turn

    for session in broker_view(
        built[name].challenge.merged_log, benchmark.pack
    ):
        plan = plan_session(session, benchmark.pack, count)

        assert [label for turn in plan for label in turn.labels] == [
            disclosure.label for disclosure in session.disclosures
        ]


def _session(*said: tuple[EntityView, Frame]) -> SessionView:
    """A session of fee disclosures, each of the entity and frame given."""

    return SessionView(
        label="S-01",
        date="20 June 2024",
        disclosures=tuple(
            DisclosureView(
                f"d{number}",
                entity,
                "hasMonthlyFee",
                "$5.00",
                None,
                frame,
                False,
            )
            for number, (entity, frame) in enumerate(said, start=1)
        ),
    )
