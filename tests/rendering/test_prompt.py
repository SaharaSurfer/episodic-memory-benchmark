import re
from collections.abc import Iterator, Mapping
from dataclasses import fields
from pathlib import Path

import pytest
from jinja2 import UndefinedError

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmRequest, ResponseSchema, Role
from mbench.packs.spec import LoadedPack, Persona, SourceKind
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
    broker_view,
)
from mbench.rendering.planner import PlannedTurn, TurnKind, plan_session
from mbench.rendering.prompt import (
    TEMPLATES,
    SaidTurn,
    TurnRequests,
    prompt_templates,
)
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES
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

# Core words the templates use in their own sense that some pack also
# uses: English function words, and words of the rules and tasks as they
# were measured ("one to four sentences", "say each fact as a statement"),
# which are never reworded. Exactly the words the templates share today.
CORE_WORDS = frozenset(
    {
        *("a", "and", "as", "for", "has", "in", "is", "no", "of", "on"),
        *("that", "the", "to", "with"),
        *("amount", "ask", "changed", "date", "day", "four", "kind"),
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
    for session, plan, turn in _value_states(built[name], pack):
        said = {d.label: d.said for d in session.disclosures}
        user = _request(requests, turn, session, plan, pack).messages[1]

        # The last line says each fact is told; the fact lines come before.
        lines = user.content.splitlines()[-1 - len(turn.labels) : -1]
        for label, line in zip(turn.labels, lines, strict=True):
            assert line.startswith(f"- {label}: ")
            assert f'"{said[label]}"' in line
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
    systems: dict[tuple[str, str], list[str]] = {}
    for session, plan, turn in _value_states(built["answerable"], pack):
        request = _request(requests, turn, session, plan, pack)
        key = (session.label, turn.speaker)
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
    turn = PlannedTurn(speaker, TurnKind.STATE, ("d1", "d2"))

    request = _request(requests, turn, FEE_AND_RATE, (turn,), benchmark.pack)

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


def test_no_template_holds_a_pack_word(benchmark: Benchmark) -> None:
    pack_words = _pack_words(benchmark.pack) | _pack_words(LOADED_PACK)

    for path in sorted(TEMPLATES.rglob("*")):
        if path.is_file():
            leaked = _template_words(path.read_text()) & pack_words
            assert leaked <= CORE_WORDS, (path.name, leaked - CORE_WORDS)


def test_the_request_carries_the_brokers_values_and_the_turn_schema(
    benchmark: Benchmark, requests: TurnRequests
) -> None:
    turn = PlannedTurn("operator", TurnKind.STATE, ("d1", "d2"))

    request = _request(requests, turn, FEE_AND_RATE, (turn,), benchmark.pack)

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


def _request(
    requests: TurnRequests,
    turn: PlannedTurn,
    session: SessionView,
    plan: tuple[PlannedTurn, ...],
    pack: LoadedPack,
) -> LlmRequest:
    """The turn's request, with the turns before it said as placeholders."""

    before = plan[: plan.index(turn)]

    return requests.request(
        turn,
        session=session,
        plan=plan,
        pack=pack,
        personas=PERSONAS,
        transcript=tuple(
            SaidTurn(said.speaker, f"Turn {index}.")
            for index, said in enumerate(before)
        ),
    )


def _value_states(
    task: Task, pack: LoadedPack
) -> Iterator[tuple[SessionView, tuple[PlannedTurn, ...], PlannedTurn]]:
    """Each state turn of the task that states values only, with its plan."""

    # A rider or a link has no fact line of its own yet.
    for session in broker_view(task.challenge.merged_log, pack):
        by_label = {d.label: d for d in session.disclosures}
        plan = plan_session(session, pack, SETTINGS.disclosures_per_turn)
        for turn in plan:
            stated = [by_label[label] for label in turn.labels]
            if turn.kind is TurnKind.STATE and all(
                not d.rider and d.said is not None for d in stated
            ):
                yield session, plan, turn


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
