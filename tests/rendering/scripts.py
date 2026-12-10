import json
from collections.abc import Sequence

from mbench.core.llm_client.client import LlmResponse
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.planner import PlannedTurn, TurnKind, plan_session
from mbench.rendering.renderer import RenderInput
from tests.core.llm_client.fake_client import answered


def passing_text(turn: PlannedTurn, session: SessionView) -> str:
    """A turn's text holding every form the checks may require of it."""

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

    if not forms:
        return f"So, a {turn.kind} turn."

    return f"So, {', '.join(dict.fromkeys(forms))}."


def passing_reply(turn: PlannedTurn, session: SessionView) -> str:
    """A reply the checks accept: the passing text, citing what it states."""

    cited = turn.labels if turn.kind is TurnKind.STATE else ()

    return json.dumps({"text": passing_text(turn, session), "cited": cited})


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

    script: list[LlmResponse] = []
    for session_at, session in enumerate(
        broker_view(input.merged_log, input.pack)
    ):
        plan = plan_session(session, input.pack, disclosures_per_turn)
        for turn_at, turn in enumerate(plan):
            if (session_at, turn_at) == at:
                script.extend(answered(reply) for reply in bad)
            script.append(answered(passing_reply(turn, session)))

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
        *(answered(passing_reply(turn, session)) for turn in plan[: at[1]]),
        *(answered(reply) for reply in bad),
    ]
