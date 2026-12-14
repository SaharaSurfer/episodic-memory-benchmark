import pytest

from mbench.evaluation.conditions import Condition, Format, Material, Scope
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.session_texts import SessionTexts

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
        (condition, condition.format, condition.scope)
        for condition in Condition
    ] == [
        (Condition.CLOSED_BOOK, None, None),
        (Condition.GRAPH_ORACLE, Format.GRAPH, Scope.ORACLE),
        (Condition.DIALOGUE_ORACLE, Format.DIALOGUE, Scope.ORACLE),
        (Condition.GRAPH_FULL, Format.GRAPH, Scope.FULL),
        (Condition.DIALOGUE_FULL, Format.DIALOGUE, Scope.FULL),
    ]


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
                preface="Read the graph.", sessions=("graph 0", "graph 2")
            ),
            id="graph oracle: the note and the oracle blocks",
        ),
        pytest.param(
            Condition.DIALOGUE_ORACLE,
            Material(
                preface="Read the history.", sessions=("talk 0", "talk 2")
            ),
            id="dialogue oracle: the intro and the oracle sessions",
        ),
        pytest.param(
            Condition.GRAPH_FULL,
            Material(
                preface="Read the graph.",
                sessions=("graph 0", "graph 1", "graph 2"),
            ),
            id="graph full: the note and every block",
        ),
        pytest.param(
            Condition.DIALOGUE_FULL,
            Material(
                preface="Read the history.",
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
