import json
from collections.abc import Callable, Sequence
from string import ascii_lowercase

from mbench.core.llm_client.client import LlmResponse
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.planner import PlannedTurn, TurnKind, plan_session
from mbench.rendering.renderer import RenderInput
from tests.core.llm_client.fake_client import answered

# The replies for one planned turn, given the turn's (session, turn) place,
# the turn and its session.
Replies = Callable[[tuple[int, int], PlannedTurn, SessionView], Sequence[str]]


def passing_text(turn: PlannedTurn, session: SessionView, at: int) -> str:
    """A turn's text holding every form the checks may require of it."""

    # `at` is the turn's place in its session's plan: it gives the turn an
    # opening of its own, so the soft checks pass it too.
    by_label = {d.label: d for d in session.disclosures}
    forms: list[str] = []
    for label in turn.labels:
        disclosure = by_label[label]
        # Each entity's anchor, whether or not it is its first naming.
        forms.extend(disclosure.entity.anchor_parts)
        if turn.kind is not TurnKind.STATE:
            continue
        if disclosure.target is not None:
            forms.extend(disclosure.target.anchor_parts)
        else:
            assert disclosure.said is not None
            forms.append(disclosure.said)

    opening = f"So {_word(at)},"
    if not forms:
        return f"{opening} a {turn.kind} turn."

    return f"{opening} {', '.join(dict.fromkeys(forms))}."


def passing_reply(turn: PlannedTurn, session: SessionView, at: int) -> str:
    """A reply the checks accept: the passing text, citing what it states."""

    return reply_of(turn, passing_text(turn, session, at))


def reply_of(turn: PlannedTurn, text: str) -> str:
    """A reply of the text, citing what the turn states."""

    cited = turn.labels if turn.kind is TurnKind.STATE else ()

    return json.dumps({"text": text, "cited": cited})


def passing_script(
    input: RenderInput, disclosures_per_turn: int
) -> list[LlmResponse]:
    """A passing response for every planned turn of the task, in order."""

    return script_with(input, disclosures_per_turn, (0, 0), ())


def script_with(
    input: RenderInput,
    disclosures_per_turn: int,
    at: tuple[int, int],
    bad: Sequence[str],
) -> list[LlmResponse]:
    """The passing script, the bad replies said first at (session, turn)."""

    def replies(
        place: tuple[int, int], turn: PlannedTurn, session: SessionView
    ) -> list[str]:
        """The bad replies at their place, then the turn's passing one."""

        passing = passing_reply(turn, session, place[1])

        return [*bad, passing] if place == at else [passing]

    return scripted(input, disclosures_per_turn, replies)


def script_at(
    input: RenderInput,
    disclosures_per_turn: int,
    at: tuple[int, int],
    replies: Sequence[str],
) -> list[LlmResponse]:
    """The passing script, the replies at (session, turn) for its own."""

    def replacing(
        place: tuple[int, int], turn: PlannedTurn, session: SessionView
    ) -> Sequence[str]:
        """The replies at their place; elsewhere the turn's passing reply."""

        if place == at:
            return replies
        return [passing_reply(turn, session, place[1])]

    return scripted(input, disclosures_per_turn, replacing)


def scripted(
    input: RenderInput, disclosures_per_turn: int, replies: Replies
) -> list[LlmResponse]:
    """Every planned turn's replies for the task, in order."""

    script: list[LlmResponse] = []
    for session_at, session in enumerate(
        broker_view(input.merged_log, input.pack)
    ):
        plan = plan_session(session, input.pack, disclosures_per_turn)
        for turn_at, turn in enumerate(plan):
            script.extend(
                answered(reply)
                for reply in replies((session_at, turn_at), turn, session)
            )

    return script


def failed_render(
    input: RenderInput,
    disclosures_per_turn: int,
    at: tuple[int, int],
    bad: Sequence[str],
) -> list[LlmResponse]:
    """One render of a session failing at (session, turn): passing, then bad."""

    session = broker_view(input.merged_log, input.pack)[at[0]]
    plan = plan_session(session, input.pack, disclosures_per_turn)

    return [
        *(
            answered(passing_reply(turn, session, turn_at))
            for turn_at, turn in enumerate(plan[: at[1]])
        ),
        *(answered(reply) for reply in bad),
    ]


def _word(at: int) -> str:
    """Letters only, a word of its own per index: a, ..., z, ba, bb, ..."""

    word = ""
    while True:
        at, digit = divmod(at, len(ascii_lowercase))
        word = ascii_lowercase[digit] + word
        if not at:
            return word
