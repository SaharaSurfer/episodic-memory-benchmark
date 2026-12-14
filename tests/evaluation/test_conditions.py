from dataclasses import dataclass

import pytest

from mbench.evaluation.conditions import (
    Condition,
    Format,
    Material,
    Preface,
    Scope,
    user_message,
)
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.session_texts import SessionTexts
from mbench.written_form import read_form, written_form

TEXTS = SubjectTexts(
    format_note="Read the graph.",
    intro="Read the history.",
    answer_instruction="Answer in JSON.",
)

GRAPH = SessionTexts({0: "graph 0", 1: "graph 1", 2: "graph 2"})
DIALOGUE = SessionTexts({0: "talk 0", 1: "talk 1\nmore", 2: "talk 2"})

# Given out of order, to show the sessions still come in index order.
ORACLE = [2, 0]


def test_the_five_conditions_come_in_order_each_with_its_format_and_scope() -> (
    None
):
    assert [
        (condition, condition.twin_format, condition.scope)
        for condition in Condition
    ] == [
        (Condition.CLOSED_BOOK, None, None),
        (Condition.GRAPH_ORACLE, Format.GRAPH, Scope.ORACLE),
        (Condition.DIALOGUE_ORACLE, Format.DIALOGUE, Scope.ORACLE),
        (Condition.GRAPH_FULL, Format.GRAPH, Scope.FULL),
        (Condition.DIALOGUE_FULL, Format.DIALOGUE, Scope.FULL),
    ]


def test_a_condition_is_written_as_its_name_and_read_back() -> None:
    @dataclass(frozen=True)
    class Asked:
        condition: Condition

    forms = [written_form(Asked(condition)) for condition in Condition]

    assert forms == [
        {"condition": name}
        for name in [
            "closed_book",
            "graph_oracle",
            "dialogue_oracle",
            "graph_full",
            "dialogue_full",
        ]
    ]
    assert [read_form(form, Asked).condition for form in forms] == list(
        Condition
    )


@pytest.mark.parametrize(
    ("condition", "material"),
    [
        pytest.param(
            Condition.CLOSED_BOOK,
            Material(preface=None, sessions=()),
            id="closed book: nothing",
        ),
        pytest.param(
            Condition.GRAPH_ORACLE,
            Material(
                preface=Preface("Read the graph.", "\n"),
                sessions=("graph 0", "graph 2"),
            ),
            id="graph oracle: the note and the oracle blocks",
        ),
        pytest.param(
            Condition.DIALOGUE_ORACLE,
            Material(
                preface=Preface("Read the history.", "\n\n"),
                sessions=("talk 0", "talk 2"),
            ),
            id="dialogue oracle: the intro and the oracle sessions",
        ),
        pytest.param(
            Condition.GRAPH_FULL,
            Material(
                preface=Preface("Read the graph.", "\n"),
                sessions=("graph 0", "graph 1", "graph 2"),
            ),
            id="graph full: the note and every block",
        ),
        pytest.param(
            Condition.DIALOGUE_FULL,
            Material(
                preface=Preface("Read the history.", "\n\n"),
                sessions=("talk 0", "talk 1\nmore", "talk 2"),
            ),
            id="dialogue full: the intro and every session",
        ),
    ],
)
def test_a_condition_yields_its_preface_and_its_sessions(
    condition: Condition, material: Material
) -> None:
    assert condition.material(TEXTS, GRAPH, DIALOGUE, ORACLE) == material


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        pytest.param(
            Condition.CLOSED_BOOK,
            "When was it?\n\nAnswer in JSON.",
            id="closed book: the question and the instruction",
        ),
        pytest.param(
            Condition.GRAPH_ORACLE,
            "Read the graph.\n\n"
            "graph 0\ngraph 2\n\n"
            "When was it?\n\nAnswer in JSON.",
            id="graph oracle: blocks a newline apart",
        ),
        pytest.param(
            Condition.DIALOGUE_ORACLE,
            "Read the history.\n\n"
            "talk 0\n\ntalk 2\n\n"
            "When was it?\n\nAnswer in JSON.",
            id="dialogue oracle: sessions a blank line apart",
        ),
        pytest.param(
            Condition.GRAPH_FULL,
            "Read the graph.\n\n"
            "graph 0\ngraph 1\ngraph 2\n\n"
            "When was it?\n\nAnswer in JSON.",
            id="graph full",
        ),
        pytest.param(
            Condition.DIALOGUE_FULL,
            "Read the history.\n\n"
            "talk 0\n\ntalk 1\nmore\n\ntalk 2\n\n"
            "When was it?\n\nAnswer in JSON.",
            id="dialogue full",
        ),
    ],
)
def test_a_condition_s_material_makes_one_user_message(
    condition: Condition, message: str
) -> None:
    material = condition.material(TEXTS, GRAPH, DIALOGUE, ORACLE)

    assert (
        user_message(material, "When was it?", TEXTS.answer_instruction)
        == message
    )


def test_material_with_sessions_and_no_preface_is_refused() -> None:
    with pytest.raises(ValueError, match="sessions need a preface"):
        Material(preface=None, sessions=("talk 0",))
