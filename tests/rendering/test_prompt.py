import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import fields, replace
from pathlib import Path

import pytest
from jinja2 import UndefinedError

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmRequest, ResponseSchema, Role
from mbench.packs.spec import LoadedPack, Persona, SourceKind
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
    broker_view,
)
from mbench.rendering.checks import HEDGES, Rejection, SoftRejection
from mbench.rendering.planner import Plan, PlannedTurn, TurnKind, plan_session
from mbench.rendering.prompt import (
    TEMPLATES,
    TurnRequests,
    prompt_templates,
)
from mbench.rendering.session_so_far import SessionSoFar
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES
from tests.rendering.scripts import stating
from tests.testpack.pack import LOADED_PACK

SETTINGS = BrokerSettings(
    model="lab/model-1",
    provider="host/fp8",
    sampling={"temperature": 1.3},
    disclosures_per_turn=3,
    turn_regenerations=3,
    session_rerenders=2,
    soft_retries=2,
)

PERSONAS = {
    "customer": Persona("Ada Lindqvist", "A retired ferry pilot."),
    "operator": Persona("Tomas Reyes", "A night-school maths teacher."),
}

ACCOUNT = EntityView(
    handle="E1",
    type="DEPOSIT_ACCOUNT",
    mention="the savings account ending 4471",
    anchor_parts=("savings", "ending 4471"),
)

# A fee the bank changed, as its letter says, and a rate re-said.
FEE_AND_RATE = SessionView(
    label="S-01",
    date="3 March 2024",
    disclosures=(
        DisclosureView(
            label="d1",
            entity=ACCOUNT,
            relation="hasMonthlyFee",
            said="$5.00",
            target=None,
            frame=Frame(
                action_type="CHANGE_ACCOUNT_FEE",
                verb="changed the monthly fee on {referent}",
                initiator="BANK",
                source="letter",
                source_kind=SourceKind.DOCUMENT,
            ),
            rider=False,
        ),
        DisclosureView(
            label="d2",
            entity=ACCOUNT,
            relation="hasInterestRate",
            said="3.90%",
            target=None,
            frame=Frame(
                action_type="READ",
                verb=None,
                initiator="CLIENT",
                source="customer",
                source_kind=SourceKind.SPEAKER,
            ),
            rider=False,
        ),
    ),
)

CARD = EntityView(
    handle="E2",
    type="PAYMENT_CARD",
    mention="the debit card ending 3307",
    anchor_parts=("debit", "ending 3307"),
)

# A raise's topic: a rider, a fee said twice, and a link.
RIDER_DOUBLE_LINK = SessionView(
    label="S-02",
    date="9 April 2024",
    disclosures=(
        DisclosureView(
            label="d1",
            entity=ACCOUNT,
            relation="lastFour",
            said="ending 4471",
            target=None,
            frame=FEE_AND_RATE.disclosures[1].frame,
            rider=True,
        ),
        replace(FEE_AND_RATE.disclosures[0], label="d2"),
        replace(FEE_AND_RATE.disclosures[0], label="d3", said="$7.00"),
        DisclosureView(
            label="d4",
            entity=CARD,
            relation="hasCorrespondingAccount",
            said=None,
            target=ACCOUNT,
            frame=FEE_AND_RATE.disclosures[1].frame,
            rider=False,
        ),
    ),
)

# The fee the bank changed, as the customer tells it: the operator, who
# doesn't ask, raises it and the customer states it.
BANK_FEE_TOLD = replace(
    FEE_AND_RATE,
    disclosures=(
        replace(
            FEE_AND_RATE.disclosures[0],
            frame=replace(
                FEE_AND_RATE.disclosures[0].frame,
                source="customer",
                source_kind=SourceKind.SPEAKER,
            ),
        ),
    ),
)

# The operator's turn stating FEE_AND_RATE, none of its marks set.
FEE_STATE = PlannedTurn("operator", TurnKind.STATE, FEE_AND_RATE.disclosures)

# The account named by its two anchor parts, then its fee.
RIDERS_AND_FEE = SessionView(
    label="S-03",
    date="5 May 2024",
    disclosures=(
        replace(
            RIDER_DOUBLE_LINK.disclosures[0],
            relation="kind",
            said="savings",
        ),
        replace(RIDER_DOUBLE_LINK.disclosures[0], label="d2"),
        replace(FEE_AND_RATE.disclosures[0], label="d3"),
    ),
)

NAMING_LINE = (
    '- d1, d2: the first time you name it, call it "the savings account'
    ' ending 4471". Naming it that way states these facts.\n'
)

TOLD_LINE = (
    "Say each fact as a statement: this turn tells the other person, it"
    " does not ask them anything.\n"
)

# The conflict rule, as the system message's last rule.
CONFLICT_RULE = (
    "7. In this conversation two sources give different figures for the"
    " same thing. Nobody knows which one applies and nobody settles it:"
    " never choose one figure, never give a reason to trust one source over"
    " the other, and never promise to find out or fix it.\n"
)


# The line each mark appends at the end of a task.
MARK_LINES = {
    "brief": (
        "That thing, the savings account ending 4471, was named just now:"
        ' call it briefly ("that one", "it", or a short noun), not by its'
        " full name again."
    ),
    "lead": (
        "Nobody asked about this: bring it up with a few words that change"
        " the subject, the way a person does in conversation. Leave what was"
        " just said as it is: no comment on it, no verdict on it."
    ),
    "purpose_first": (
        "This is your first turn after the greeting: begin by saying in a"
        " few words why you got in touch."
    ),
}

# Core words the templates use in their own sense that some pack also
# uses: English function words, and words of the rules and tasks as they
# were measured ("one to four sentences", "say each fact as a statement"),
# which are never reworded. Exactly the words the templates share today.
CORE_WORDS = frozenset(
    {
        *("a", "and", "as", "for", "has", "in", "is", "no", "of", "on"),
        *("that", "the", "to", "was", "with"),
        *(
            "about",
            "amount",
            "applies",
            "ask",
            "change",
            "changed",
            "date",
            "day",
            "four",
            "kind",
        ),
        *("last", "mark", "name", "number", "open", "product", "statement"),
    }
)


@pytest.fixture(scope="module")
def requests() -> TurnRequests:
    """The requests of SETTINGS, its templates loaded once."""

    return TurnRequests(SETTINGS)


@pytest.mark.parametrize("name", PLACES)
def test_a_built_state_turn_ends_with_a_line_per_label(
    name: str,
    built: dict[str, Task],
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    pack = benchmark.pack
    rendered = 0
    for plan, turn in _turns((built[name],), pack):
        if turn.kind is not TurnKind.STATE:
            continue
        user = _request(requests, turn, plan, pack).messages[1]

        # The riders' one naming line and a line per other disclosure come
        # just before the line that says each fact is told.
        lines = user.content.splitlines()
        told = lines.index(TOLD_LINE.strip())
        riders = turn.riders
        facts = [each for each in turn.disclosures if not each.rider]
        lines = lines[told - len(facts) - bool(riders) : told]
        if riders:
            naming = lines.pop(0)
            labels = ", ".join(rider.label for rider in riders)
            assert naming.startswith(f"- {labels}: ")
            assert f'"{riders[0].entity.mention}"' in naming
        for disclosure, line in zip(facts, lines, strict=True):
            assert line.startswith(f"- {disclosure.label}: ")
            if disclosure.target is None:
                assert f'"{disclosure.said}"' in line
            else:
                assert disclosure.target.mention in line
        rendered += 1

    assert rendered > 0


def test_a_slot_left_unfilled_raises(tmp_path: Path) -> None:
    (tmp_path / "greeting.j2").write_text("Dear {{ name }},\n")

    with pytest.raises(UndefinedError):
        prompt_templates(tmp_path).get_template("greeting.j2").render()


def test_a_speaker_has_one_system_message_in_a_session(
    built: dict[str, Task], benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    systems: dict[tuple[str, str, str], list[str]] = {}
    for name, task in built.items():
        for plan, turn in _turns((task,), pack):
            request = _request(requests, turn, plan, pack)
            key = (name, plan.session.label, turn.speaker)
            systems.setdefault(key, []).append(request.messages[0].content)

    assert max(len(each) for each in systems.values()) > 1
    assert all(len(set(each)) == 1 for each in systems.values())


@pytest.mark.parametrize(
    ("speaker", "who"),
    [
        pytest.param("operator", "you (the bank)", id="own-side"),
        pytest.param("customer", "the bank", id="other-side"),
    ],
)
def test_a_frame_says_you_when_the_speakers_side_acted(
    speaker: str,
    who: str,
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    turn = PlannedTurn(speaker, TurnKind.STATE, _of(FEE_AND_RATE, "d1", "d2"))

    request = _request(
        requests, turn, Plan(FEE_AND_RATE, (turn,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        "every one of them:\n"
        '- d1: the monthly fee on the savings account ending 4471 is "$5.00".'
        f" [What happened: {who} changed the monthly fee on the savings"
        " account ending 4471. Say it as what the letter says"
        ' ("the letter says ...").]\n'
        '- d2: the interest rate on the savings account ending 4471 is "3.90%".'
        " [Nothing changed: this re-states the current value.]\n"
        "Say each fact as a statement: this turn tells the other person, it"
        " does not ask them anything.\n"
    )


@pytest.mark.parametrize(
    ("labels", "facts"),
    [
        pytest.param(
            ("d1", "d2", "d3"),
            NAMING_LINE
            + "- d3: the monthly fee on the savings account ending 4471 is"
            ' "$5.00". [What happened: you (the bank) changed the monthly fee'
            " on the savings account ending 4471. Say it as what the letter"
            ' says ("the letter says ...").]\n',
            id="with-a-fact",
        ),
        pytest.param(("d1", "d2"), NAMING_LINE, id="riders-only"),
    ],
)
def test_riders_are_said_by_one_naming_line_first(
    labels: tuple[str, ...],
    facts: str,
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    turn = PlannedTurn("operator", TurnKind.STATE, _of(RIDERS_AND_FEE, *labels))

    request = _request(
        requests, turn, Plan(RIDERS_AND_FEE, (turn,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        "every one of them:\n" + facts + TOLD_LINE
    )


def test_a_link_line_names_its_target_by_each_anchor_part(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    turn = PlannedTurn("customer", TurnKind.STATE, _of(RIDER_DOUBLE_LINK, "d4"))

    request = _request(
        requests, turn, Plan(RIDER_DOUBLE_LINK, (turn,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        "every one of them:\n"
        "- d4: the debit card ending 3307 is linked to the savings account"
        ' ending 4471 (name it as "savings", "ending 4471"). [Nothing'
        " changed: this re-states the current value.]\n" + TOLD_LINE
    )


@pytest.mark.parametrize(
    ("second", "first_says", "second_says"),
    [
        pytest.param(
            "statement", "the letter", "the statement", id="two-documents"
        ),
        pytest.param("letter", "one letter", "another letter", id="one-twice"),
    ],
)
def test_a_pair_says_what_each_source_says(
    second: str,
    first_says: str,
    second_says: str,
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    session = _fee_pair("$7.00", second)
    turn = PlannedTurn("operator", TurnKind.STATE, _of(session, "d1", "d2"))

    request = _request(requests, turn, Plan(session, (turn,)), benchmark.pack)

    frame = (
        " [What happened: you (the bank) changed the monthly fee on the"
        " savings account ending 4471. Two sources give it: say what each"
        " one says.]\n"
    )
    assert request.messages[1].content.endswith(
        "every one of them:\n"
        '- d1: the monthly fee on the savings account ending 4471 is "$5.00"'
        f" according to {first_says}.{frame}"
        '- d2: the monthly fee on the savings account ending 4471 is "$7.00"'
        f" according to {second_says}.{frame}" + TOLD_LINE
    )


def test_a_link_pair_says_its_sources_after_naming_the_target(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    # The bank issued the card on the account, as the customer says, a
    # speaker with no noun, and as a letter says.
    issued = replace(
        RIDER_DOUBLE_LINK.disclosures[3],
        frame=Frame(
            action_type="ISSUE_CARD",
            verb="issued {referent}",
            initiator="BANK",
            source="customer",
            source_kind=SourceKind.SPEAKER,
        ),
    )
    session = SessionView(
        label="S-05",
        date="8 July 2024",
        disclosures=(
            replace(issued, label="d1"),
            replace(
                issued,
                label="d2",
                frame=replace(
                    issued.frame,
                    source="letter",
                    source_kind=SourceKind.DOCUMENT,
                ),
            ),
        ),
    )
    turn = PlannedTurn("customer", TurnKind.STATE, _of(session, "d1", "d2"))

    request = _request(requests, turn, Plan(session, (turn,)), benchmark.pack)

    line = (
        "the debit card ending 3307 is linked to the savings account ending"
        ' 4471 (name it as "savings", "ending 4471") according to the {}.'
        " [What happened: the bank issued the debit card ending 3307. Two"
        " sources give it: say what each one says.]\n"
    )
    assert request.messages[1].content.endswith(
        "every one of them:\n"
        + "- d1: "
        + line.format("customer")
        + "- d2: "
        + line.format("letter")
        + TOLD_LINE
    )


@pytest.mark.parametrize(
    ("second", "ruled"),
    [
        pytest.param("$7.00", True, id="conflict"),
        pytest.param("$5.00", False, id="agreeing"),
    ],
)
def test_only_a_session_with_a_conflict_has_its_rule(
    second: str, ruled: bool, benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    session = _fee_pair(second, "statement")
    plan = plan_session(session, pack, SETTINGS.disclosures_per_turn)

    systems = {
        turn.speaker: _request(requests, turn, plan, pack).messages[0].content
        for turn in plan.turns
    }

    assert set(systems) == {"customer", "operator"}
    assert all(
        system.endswith(CONFLICT_RULE) is ruled for system in systems.values()
    )


@pytest.mark.parametrize(
    ("kind", "task"),
    [
        pytest.param(
            TurnKind.NOTICE,
            "Point out that the two figures just given for the monthly fee on"
            " the savings account ending 4471 are different, and ask which"
            " one applies. Do not pick one, guess, or give a reason to prefer"
            " either. State no new facts.\n",
            id="notice",
        ),
        pytest.param(
            TurnKind.UNRESOLVED,
            "Say that you can't tell which of the two figures for the monthly"
            " fee on the savings account ending 4471 applies. Do not pick"
            " one, give a reason to favour either source, or promise to"
            " check, fix or follow up. State no new facts.\n",
            id="unresolved",
        ),
    ],
)
def test_a_conflict_s_turns_name_what_it_is_about_and_no_value(
    kind: TurnKind, task: str, benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    session = _fee_pair("$7.00", "statement")
    plan = plan_session(session, pack, SETTINGS.disclosures_per_turn)
    turn = next(turn for turn in plan.turns if turn.kind is kind)

    user = _request(requests, turn, plan, pack).messages[1].content

    assert _task(user) == task
    assert "$5.00" not in user
    assert "$7.00" not in user


def test_no_template_or_hedge_holds_a_pack_word(benchmark: Benchmark) -> None:
    pack_words = _pack_words(benchmark.pack) | _pack_words(LOADED_PACK)

    for path in _core_texts():
        leaked = _template_words(path.read_text()) & pack_words
        assert leaked <= CORE_WORDS, (path.name, leaked - CORE_WORDS)


def test_the_request_carries_the_brokers_values_and_the_turn_schema(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    turn = PlannedTurn(
        "operator", TurnKind.STATE, _of(FEE_AND_RATE, "d1", "d2")
    )

    request = _request(
        requests, turn, Plan(FEE_AND_RATE, (turn,)), benchmark.pack
    )

    assert (request.model, request.provider, request.sampling) == (
        "lab/model-1",
        "host/fp8",
        {"temperature": 1.3},
    )
    assert [message.role for message in request.messages] == [
        Role.SYSTEM,
        Role.USER,
    ]
    assert request.response_schema == ResponseSchema(
        name="turn",
        schema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "cited": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text", "cited"],
            "additionalProperties": False,
        },
    )


def test_every_turn_kind_of_a_built_session_renders(
    built: dict[str, Task], benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    kinds = set()
    for plan, turn in _turns(built.values(), pack):
        request = _request(requests, turn, plan, pack)
        assert _task(request.messages[1].content)
        kinds.add(turn.kind)

    assert kinds == set(TurnKind)


def test_a_raise_names_its_topic_by_no_value_and_no_label(
    built: dict[str, Task], benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    raised = 0
    for plan, turn in _turns(built.values(), pack):
        if turn.kind is not TurnKind.RAISE:
            continue
        task = _task(_request(requests, turn, plan, pack).messages[1].content)

        # A rider's value is its entity's mention, which names the topic.
        for disclosure in turn.disclosures:
            said = disclosure.said
            assert disclosure.rider or said is None or said not in task
        assert not _words(task) & {each.label for each in turn.disclosures}
        raised += 1

    assert raised > 0


def test_a_raise_names_each_thing_once(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    turn = PlannedTurn(
        "customer",
        TurnKind.RAISE,
        _of(RIDER_DOUBLE_LINK, "d1", "d2", "d3", "d4"),
    )

    request = _request(
        requests, turn, Plan(RIDER_DOUBLE_LINK, (turn,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        "as customer.\n"
        "Ask the other person about the savings account ending 4471; the"
        " monthly fee on the savings account ending 4471; what the debit card"
        " ending 3307 is linked to, in your own words, so that they can state"
        ' the facts in their next turn. "cited" stays empty in this turn.\n'
    )


def test_a_raise_by_a_speaker_who_doesn_t_ask_brings_its_topic_up(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    plan = plan_session(BANK_FEE_TOLD, pack, SETTINGS.disclosures_per_turn)
    raise_ = next(turn for turn in plan.turns if turn.kind is TurnKind.RAISE)
    assert raise_.speaker == "operator"
    assert not pack.speakers[raise_.speaker].asks

    task = _task(_request(requests, raise_, plan, pack).messages[1].content)

    assert task == (
        "Bring up the monthly fee on the savings account ending 4471 as the"
        " next thing to go over, in your own words, and hand over so that"
        " the other person can state the facts in their next turn. This turn"
        ' asks nothing: no question. State no facts about it. "cited" stays'
        " empty in this turn.\n"
    )


def test_an_ack_shows_it_was_heard_with_no_thanks(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    plan = plan_session(BANK_FEE_TOLD, pack, SETTINGS.disclosures_per_turn)
    ack = next(turn for turn in plan.turns if turn.kind is TurnKind.ACK)

    task = _task(_request(requests, ack, plan, pack).messages[1].content)

    assert task == (
        "Show in a few words that you heard it, the way a listener does, and"
        " let them go on: no thanks, no question, no comment on it. State no"
        " facts and name no thing; don't repeat any detail they gave.\n"
    )


@pytest.mark.parametrize(
    ("mark", "turn"),
    [
        ("brief", replace(FEE_STATE, brief=ACCOUNT.mention)),
        ("lead", replace(FEE_STATE, lead=True)),
        ("purpose_first", replace(FEE_STATE, purpose_first=True)),
    ],
)
def test_a_marked_turn_ends_with_its_marks_line(
    mark: str,
    turn: PlannedTurn,
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    request = _request(
        requests, turn, Plan(FEE_AND_RATE, (turn,)), benchmark.pack
    )

    content = request.messages[1].content
    assert content.endswith(
        "it does not ask them anything.\n" + MARK_LINES[mark] + "\n"
    )
    others = set(MARK_LINES) - {mark}
    assert not any(MARK_LINES[other] in content for other in others)


def test_a_raise_marked_twice_ends_with_both_lines_in_order(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    turn = PlannedTurn(
        "customer",
        TurnKind.RAISE,
        _of(FEE_AND_RATE, "d2"),
        brief=ACCOUNT.mention,
        purpose_first=True,
    )

    request = _request(
        requests, turn, Plan(FEE_AND_RATE, (turn,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        '"cited" stays empty in this turn.\n'
        + MARK_LINES["brief"]
        + "\n"
        + MARK_LINES["purpose_first"]
        + "\n"
    )


def test_an_unmarked_turn_has_no_marks_line(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    request = _request(
        requests, FEE_STATE, Plan(FEE_AND_RATE, (FEE_STATE,)), benchmark.pack
    )

    assert request.messages[1].content.endswith(
        "it does not ask them anything.\n"
    )


def test_the_occasion_comes_after_the_date_and_before_the_opener(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    assert pack.occasion is not None
    turn = PlannedTurn("customer", TurnKind.STATE, _of(FEE_AND_RATE, "d2"))

    request = _request(requests, turn, Plan(FEE_AND_RATE, (turn,)), pack)

    assert request.messages[1].content.startswith(
        f"Conversation on 3 March 2024. {pack.occasion} The customer raises"
        " the first topic.\n"
    )


def test_every_user_message_holds_the_occasion_once(
    built: dict[str, Task], benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    assert pack.occasion is not None
    for plan, turn in _turns(built.values(), pack):
        user = _request(requests, turn, plan, pack).messages[1]
        assert user.content.count(pack.occasion) == 1


def test_a_session_s_turns_differ_only_from_the_transcript_on(
    built: dict[str, Task], benchmark: Benchmark, requests: TurnRequests
) -> None:
    pack = benchmark.pack
    heads: dict[tuple[str, str], set[str]] = {}
    for name, task in built.items():
        for plan, turn in _turns((task,), pack):
            user = _request(requests, turn, plan, pack).messages[1]
            head, transcript, _ = user.content.partition("Conversation so far:")
            assert transcript
            heads.setdefault((name, plan.session.label), set()).add(head)

    assert all(len(each) == 1 for each in heads.values())


def test_no_template_or_hedge_names_a_channel() -> None:
    # "Call it" names a thing, as rule 3 and the brief line do; any other
    # call, calling or called names how the two talk, which no core text
    # says.
    channel = re.compile(r"\bcall(?!\s+it\b)|\bcalling\b|\bcalled\b", re.I)

    for path in _core_texts():
        assert not channel.search(path.read_text()), path.name


@pytest.mark.parametrize(
    "rejection",
    [
        *(Rejection(reason, ("d1",)) for reason in RenderingFailure),
        pytest.param(
            Rejection(
                RenderingFailure.VALUE_NOT_VERBATIM,
                ("2019",),
                stray_numbers=True,
            ),
            id="value_not_verbatim-stray",
        ),
        *(SoftRejection(reason, ("so I think",)) for reason in SoftFailure),
    ],
    ids=lambda rejection: rejection.reason.value,
)
def test_every_reason_has_its_sentence(
    rejection: Rejection | SoftRejection,
    benchmark: Benchmark,
    requests: TurnRequests,
) -> None:
    first = _request(
        requests, FEE_STATE, Plan(FEE_AND_RATE, (FEE_STATE,)), benchmark.pack
    )

    feedback = requests.retry(first, "{}", rejection).messages[-1].content

    opening = "Your previous attempt was rejected: "
    closing = " Write the turn again, following every rule."
    assert feedback.startswith(opening)
    assert feedback.endswith(closing)
    # Sliced, not stripped: with no arm the two share one space.
    assert feedback[len(opening) : -len(closing)].strip()


def _core_texts() -> list[Path]:
    """Every template file, then the hedge list: the broker's core texts."""

    templates = sorted(path for path in TEMPLATES.rglob("*") if path.is_file())

    return [*templates, HEDGES]


def _request(
    requests: TurnRequests, turn: PlannedTurn, plan: Plan, pack: LoadedPack
) -> LlmRequest:
    """The turn's request, with the turns before it said as placeholders."""

    so_far = SessionSoFar()
    for index, said in enumerate(plan.turns[: plan.turns.index(turn)]):
        so_far = so_far.accept(stating(said, f"Turn {index}."), said)

    return requests.request(
        turn, plan=plan, pack=pack, personas=PERSONAS, so_far=so_far
    )


def _fee_pair(second: str, source: str) -> SessionView:
    """A fee the bank changed to $5.00 by its letter, then by `source`."""

    first = FEE_AND_RATE.disclosures[0]

    return SessionView(
        label="S-04",
        date="7 June 2024",
        disclosures=(
            first,
            replace(
                first,
                label="d2",
                said=second,
                frame=replace(first.frame, source=source),
            ),
        ),
    )


def _turns(
    tasks: Iterable[Task], pack: LoadedPack
) -> Iterator[tuple[Plan, PlannedTurn]]:
    """Each planned turn of the tasks, with its plan."""

    for task in tasks:
        for session in broker_view(task.challenge.merged_log, pack):
            plan = plan_session(session, pack, SETTINGS.disclosures_per_turn)
            for turn in plan.turns:
                yield plan, turn


def _of(session: SessionView, *labels: str) -> tuple[DisclosureView, ...]:
    """The session's disclosures of the labels, in the order given."""

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }

    return tuple(by_label[label] for label in labels)


def _task(user: str) -> str:
    """The user message's task: what follows "Now write your next turn"."""

    _, marker, rest = user.partition("Now write your next turn, as ")
    assert marker

    return rest.partition("\n")[2]


def _words(text: str) -> set[str]:
    """The text's words, lower-cased, a camel-case name split at its humps."""

    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)

    return {word.lower() for word in re.findall(r"[A-Za-z]+", text)}


def _template_words(source: str) -> set[str]:
    """The words a template sends: its text and its tags' string literals."""

    tag = re.compile(r"\{([{%#]).*?[}%#]\}", re.DOTALL)
    literals = [
        literal
        for match in tag.finditer(source)
        for literal in re.findall(r'"([^"]*)"', match.group())
    ]

    return _words(tag.sub(" ", source)) | _words(" ".join(literals))


def _pack_words(pack: LoadedPack) -> set[str]:
    """Every word of the pack's wording, names, ids and pools."""

    assert pack.wording is not None

    # A phrase's slots are the core's names for what fills them.
    phrases = [
        re.sub(r"\{[^{}]*\}", " ", text)
        for field in fields(pack.wording)
        for text in _strings(getattr(pack.wording, field.name))
    ]
    names = [
        *pack.entity_types,
        *pack.action_types,
        *pack.actors,
        *pack.speakers,
        *pack.sources,
        *pack.intents,
        *pack.pools,
        *pack.role_filters,
        *(
            relation
            for entity_type in pack.entity_types.values()
            for relation in entity_type.relations
        ),
    ]
    values = [
        member.render()
        for pool in pack.pools.values()
        for member in pool.members
    ]

    return _words(" ".join([*phrases, *names, *values]))


def _strings(table: object) -> Iterator[str]:
    """Every string a wording table holds, its keys' included."""

    if isinstance(table, str):
        yield table
    elif isinstance(table, Mapping):
        for key, value in table.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(table, tuple):
        for item in table:
            yield from _strings(item)
    else:
        # A status value of a key, or a direction.
        render = getattr(table, "render", None)
        yield render() if render is not None else str(table)
