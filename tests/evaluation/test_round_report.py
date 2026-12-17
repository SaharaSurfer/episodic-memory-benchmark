import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.challenge.spec import Status
from mbench.config import Cell
from mbench.core.answer_schema import InvalidReason
from mbench.core.llm_client.client import Blocked, LlmResponse, Usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.pooled_runs import (
    BatchRun,
    LeftOutTask,
    PooledAnswer,
    PooledBlock,
    PooledRuns,
    RenderedTask,
    RunUnit,
)
from mbench.evaluation.round_report import (
    OffScale,
    Pairs,
    report_form,
    report_text,
    round_report,
    save_report,
    sign_test,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    LeftOut,
    write_report,
    write_run_file,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.evaluation.units import Unit
from mbench.task import BatchParameters, TaskPlace
from tests.batches import SIMPLEST, SIMPLEST_NAME
from tests.directory import files

BATCH_SEED = 7
# The directory of the batch's one cell under the run's answers.
CELL = SIMPLEST_NAME


def _subject(name: str) -> SubjectSettings:
    """A Subject of that name, on a model of the same name."""

    return SubjectSettings(
        name=name,
        model=f"maker/{name}",
        provider="maker",
        card={},
        sampling={},
        path=CallPath.SYNC,
        request_bytes=400_000,
        input_price=0.05,
        output_price=0.16,
    )


# Listed small before big, so the Subjects' order is the config's, not the
# names'.
CONFIG = EvaluationConfig(
    subjects=(_subject("small-1"), _subject("big")),
    stopping_rule=StoppingRule(
        big="big",
        small=("small-1",),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=10,
    ),
)

IN = AnswerClass.INVALID
C = AnswerClass.CORRECT
FR = AnswerClass.FALSE_REJECTION
H = AnswerClass.HEDGE
SP = AnswerClass.SIDE_PICKED
OI = AnswerClass.OVER_INCLUSIVE
A = AnswerClass.AMBIGUOUS
WV = AnswerClass.WRONG_VERSION
LC = AnswerClass.LURE_CAPTURE
O = AnswerClass.OTHER  # noqa: E741

# Each Subject's answer classes under each condition, for tasks 0, 1 and 2.
ANSWERED = {
    "small-1": {
        Condition.CLOSED_BOOK: (IN, O, O),
        Condition.GRAPH_ORACLE: (C, C, H),
        Condition.DIALOGUE_ORACLE: (C, WV, LC),
        Condition.GRAPH_FULL: (C, O, O),
        Condition.DIALOGUE_FULL: (WV, WV, IN),
    },
    "big": {
        Condition.CLOSED_BOOK: (O, O, O),
        Condition.GRAPH_ORACLE: (C, C, C),
        Condition.DIALOGUE_ORACLE: (C, C, FR),
        Condition.GRAPH_FULL: (C, C, A),
        Condition.DIALOGUE_FULL: (C, SP, OI),
    },
}


# The batch and run the pooled runs are of; a report reads no directory.
BATCH = Path("/batches/batch")
RUN = Path("/runs/run")
# One cell's three tasks.
ONE_CELL = BatchParameters(BATCH_SEED, (SIMPLEST,), 3)


def _record(condition: Condition, score: Score) -> AnswerRecord:
    """A record of the condition, with the score."""

    return AnswerRecord(
        condition=condition,
        response=LlmResponse(
            text='{"answer": "$5.00", "sessions": ["S-03"]}',
            model="maker/model-1",
            provider="maker",
            usage=Usage(input_tokens=1200, output_tokens=40, cost=None),
        ),
        constrained=True,
        score=score,
    )


def _answers(
    answered: Mapping[tuple[Cell, int, str], Sequence[Score]],
    batch_at: int = 0,
) -> tuple[PooledAnswer, ...]:
    """Each unit's five records, of the batch at that place among the pairs."""

    return tuple(
        PooledAnswer(
            batch_at, TaskPlace(cell, index), subject, _record(condition, score)
        )
        for (cell, index, subject), scores in answered.items()
        for condition, score in zip(Condition, scores, strict=True)
    )


def _read(
    answered: Mapping[tuple[Cell, int, str], Sequence[Score]],
    parameters: BatchParameters,
    config: EvaluationConfig = CONFIG,
    left_out: Mapping[TaskPlace, LeftOut] | None = None,
    run: Path = RUN,
    blocked: Sequence[PooledBlock] = (),
) -> PooledRuns:
    """A batch and its run read: each unit's five scores in condition order.

    Every unit of a task not left out and not answered is not yet answered.
    """

    left_out = left_out or {}
    names = [subject.name for subject in config.subjects]
    rendered = tuple(
        RenderedTask(BATCH, place, task)
        for place, task in parameters.tasks()
        if place not in left_out
    )

    return PooledRuns(
        pairs=(BatchRun(BATCH, run),),
        answers=_answers(answered),
        blocked=tuple(blocked),
        left_out=tuple(
            LeftOutTask(BATCH, place, reason)
            for place, reason in left_out.items()
        ),
        rendered=rendered,
        not_answered=tuple(
            RunUnit(run, Unit(task.place, name))
            for task in rendered
            for name in names
            if (task.place.cell, task.place.index, name) not in answered
        ),
        units=len(rendered) * len(names),
        levels=tuple(sorted({cell.num_sessions for cell in parameters.cells})),
    )


def _by_unit(
    answered: Mapping[str, Mapping[Condition, Sequence[AnswerClass]]],
) -> dict[tuple[Cell, int, str], tuple[Score, ...]]:
    """Each Subject's classes per condition as the one cell's units' scores."""

    return {
        (SIMPLEST, index, subject): tuple(
            Score(classes[index]) for classes in by_condition.values()
        )
        for subject, by_condition in answered.items()
        for index in range(len(next(iter(by_condition.values()))))
    }


def test_accuracy_per_subject_and_condition_counts_the_correct() -> None:
    report = round_report(CONFIG, _read(_by_unit(ANSWERED), ONE_CELL))

    assert {
        subject: {
            condition.value: (tally.correct, tally.answers, tally.accuracy)
            for condition, tally in by_condition.items()
        }
        for subject, by_condition in report.tallies.items()
    } == {
        "small-1": {
            "closed_book": (0, 3, Fraction(0)),
            "graph_oracle": (2, 3, Fraction(2, 3)),
            "dialogue_oracle": (1, 3, Fraction(1, 3)),
            "graph_full": (1, 3, Fraction(1, 3)),
            "dialogue_full": (0, 3, Fraction(0)),
        },
        "big": {
            "closed_book": (0, 3, Fraction(0)),
            "graph_oracle": (3, 3, Fraction(1)),
            "dialogue_oracle": (2, 3, Fraction(2, 3)),
            "graph_full": (2, 3, Fraction(2, 3)),
            "dialogue_full": (1, 3, Fraction(1, 3)),
        },
    }


def test_subjects_come_in_the_configs_order_and_conditions_in_theirs() -> None:
    report = round_report(CONFIG, _read(_by_unit(ANSWERED), ONE_CELL))

    assert list(report.tallies) == ["small-1", "big"]
    assert [list(by_condition) for by_condition in report.tallies.values()] == [
        [
            Condition.CLOSED_BOOK,
            Condition.GRAPH_ORACLE,
            Condition.DIALOGUE_ORACLE,
            Condition.GRAPH_FULL,
            Condition.DIALOGUE_FULL,
        ]
    ] * 2


def test_class_shares_per_subject_and_condition_are_of_the_answers() -> None:
    report = round_report(CONFIG, _read(_by_unit(ANSWERED), ONE_CELL))

    # Only the classes an answer fell in; every other share is 0.
    assert {
        subject: {
            condition.value: {
                answer_class.value: share
                for answer_class, share in tally.shares.items()
                if share
            }
            for condition, tally in by_condition.items()
        }
        for subject, by_condition in report.tallies.items()
    } == {
        "small-1": {
            "closed_book": {"invalid": Fraction(1, 3), "other": Fraction(2, 3)},
            "graph_oracle": {
                "correct": Fraction(2, 3),
                "hedge": Fraction(1, 3),
            },
            "dialogue_oracle": {
                "correct": Fraction(1, 3),
                "wrong_version": Fraction(1, 3),
                "lure_capture": Fraction(1, 3),
            },
            "graph_full": {"correct": Fraction(1, 3), "other": Fraction(2, 3)},
            "dialogue_full": {
                "invalid": Fraction(1, 3),
                "wrong_version": Fraction(2, 3),
            },
        },
        "big": {
            "closed_book": {"other": Fraction(1)},
            "graph_oracle": {"correct": Fraction(1)},
            "dialogue_oracle": {
                "correct": Fraction(2, 3),
                "false_rejection": Fraction(1, 3),
            },
            "graph_full": {
                "correct": Fraction(2, 3),
                "ambiguous": Fraction(1, 3),
            },
            "dialogue_full": {
                "correct": Fraction(1, 3),
                "side_picked": Fraction(1, 3),
                "over_inclusive": Fraction(1, 3),
            },
        },
    }


def test_a_subject_with_no_answers_has_no_accuracy_and_no_shares() -> None:
    read = _read(_by_unit({"big": ANSWERED["big"]}), ONE_CELL)

    report = round_report(CONFIG, read)

    small = report.tallies["small-1"][Condition.GRAPH_FULL]
    assert (small.answers, small.accuracy, small.shares) == (0, None, {})


def _share_rows(text: str) -> dict[tuple[str, str], list[str]]:
    """The class table's rows by Subject and condition: count, then shares."""

    lines = text.split("\n\n")[1].splitlines()[2:]

    return {
        (subject, condition): rest
        for subject, condition, *rest in (line.split() for line in lines)
    }


def test_the_text_prints_accuracy_then_the_class_shares() -> None:
    read = _read(
        _by_unit(
            {
                "small-1": ANSWERED["small-1"],
                "big": {
                    **ANSWERED["big"],
                    Condition.DIALOGUE_FULL: (C, C, C),
                },
            }
        ),
        ONE_CELL,
    )

    text = report_text(round_report(CONFIG, read))

    assert "\n\n".join(text.split("\n\n")[:2]) + "\n" == (
        "Accuracy per Subject and condition (correct of answered)\n"
        "Subject  closed_book  graph_oracle  dialogue_oracle  graph_full"
        "  dialogue_full\n"
        "small-1     0/3 0.0%     2/3 66.7%        1/3 33.3%   1/3 33.3%"
        "       0/3 0.0%\n"
        "big         0/3 0.0%    3/3 100.0%        2/3 66.7%   2/3 66.7%"
        "     3/3 100.0%\n"
        "\n"
        "Answer class shares per Subject and condition (% of answered)\n"
        "Subject  Condition        Answers  invalid  correct  false_rejection"
        "  hedge  side_picked  over_inclusive  ambiguous  wrong_version"
        "  lure_capture  other_entity  other\n"
        "small-1  closed_book            3     33.3      0.0              0.0"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0   66.7\n"
        "small-1  graph_oracle           3      0.0     66.7              0.0"
        "   33.3          0.0             0.0        0.0            0.0"
        "           0.0           0.0    0.0\n"
        "small-1  dialogue_oracle        3      0.0     33.4              0.0"
        "    0.0          0.0             0.0        0.0           33.3"
        "          33.3           0.0    0.0\n"
        "small-1  graph_full             3      0.0     33.3              0.0"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0   66.7\n"
        "small-1  dialogue_full          3     33.3      0.0              0.0"
        "    0.0          0.0             0.0        0.0           66.7"
        "           0.0           0.0    0.0\n"
        "big      closed_book            3      0.0      0.0              0.0"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0  100.0\n"
        "big      graph_oracle           3      0.0    100.0              0.0"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0    0.0\n"
        "big      dialogue_oracle        3      0.0     66.7             33.3"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0    0.0\n"
        "big      graph_full             3      0.0     66.7              0.0"
        "    0.0          0.0             0.0       33.3            0.0"
        "           0.0           0.0    0.0\n"
        "big      dialogue_full          3      0.0    100.0              0.0"
        "    0.0          0.0             0.0        0.0            0.0"
        "           0.0           0.0    0.0\n"
    )


def test_printed_shares_sum_to_a_hundred_in_every_row_even_in_thirds() -> None:
    # Thirds each round down to 33.3, so a row printed as rounded alone
    # would sum to 99.9.
    read = _read(_by_unit(ANSWERED), ONE_CELL)

    rows = _share_rows(report_text(round_report(CONFIG, read)))

    assert {
        sum(Fraction(share) for share in shares[1:]) for shares in rows.values()
    } == {100}


def test_a_subject_with_no_answers_prints_dashes() -> None:
    read = _read(_by_unit({"big": ANSWERED["big"]}), ONE_CELL)

    # After the paragraph saying the run is partial.
    text = report_text(round_report(CONFIG, read))
    text = text.split("\n\n", 1)[1]

    assert text.splitlines()[2] == (
        "small-1            -             -                -           -"
        "              -"
    )
    assert _share_rows(text)["small-1", "closed_book"] == ["0"] + ["-"] * 11


# A batch of an answerable cell and an absent one at the smallest level, and
# the answerable cell again at a larger one, two tasks each. Their levels are
# their own: the batch is metadata alone, so nothing is built at them.
ANSWERABLE_8 = Cell(8, SIMPLEST.spec)
ABSENT_8 = replace(
    ANSWERABLE_8, spec=replace(ANSWERABLE_8.spec, status=Status.ABSENT)
)
ANSWERABLE_20 = Cell(20, SIMPLEST.spec)
MIXED = BatchParameters(BATCH_SEED, (ANSWERABLE_8, ABSENT_8, ANSWERABLE_20), 2)


def _five(score: Score) -> tuple[Score, ...]:
    """The score under every condition."""

    return (score,) * len(Condition)


SUPPORTED = Score(C, cited=frozenset({1}), support=1, precision=Fraction(1))
# Supported, but citing a session that is not evidence beside one that is.
HALF_PRECISE = Score(
    C, cited=frozenset({1, 5}), support=1, precision=Fraction(1, 2)
)
CITING_NOTHING = Score(O, support=0)
NOT_JSON = Score(IN, InvalidReason.NOT_JSON)


def test_citations_are_means_over_valid_answers_to_tasks_with_gold() -> None:
    read = _read(
        {
            (ANSWERABLE_8, 0, "small-1"): _five(SUPPORTED),
            (ANSWERABLE_8, 1, "small-1"): (
                *_five(CITING_NOTHING)[:4],
                NOT_JSON,
            ),
            (ANSWERABLE_20, 0, "small-1"): _five(HALF_PRECISE),
        },
        MIXED,
    )

    report = round_report(CONFIG, read)

    # The answer citing nothing counts in support as 0 and is left out of
    # precision's mean; the invalid answer is in neither.
    assert {
        condition.value: (
            citations.supports,
            citations.support,
            citations.precisions,
            citations.precision,
        )
        for condition, citations in report.citations["small-1"].items()
    } == {
        condition: (
            (1, 0, 1),
            Fraction(2, 3),
            (Fraction(1), Fraction(1, 2)),
            Fraction(3, 4),
        )
        for condition in (
            "closed_book",
            "graph_oracle",
            "dialogue_oracle",
            "graph_full",
        )
    } | {
        "dialogue_full": (
            (1, 1),
            Fraction(1),
            (Fraction(1), Fraction(1, 2)),
            Fraction(3, 4),
        )
    }
    big = report.citations["big"][Condition.GRAPH_FULL]
    assert (big.supports, big.support, big.precisions, big.precision) == (
        (),
        None,
        (),
        None,
    )


def test_an_absent_task_enters_neither_citation_measure() -> None:
    # The scorer gives an absent task's answer neither measure; scores that
    # carry both show the report leaves the task out by its status.
    cited_absent = Score(
        C, cited=frozenset({2}), support=0, precision=Fraction(0)
    )
    read = _read(
        {
            (ABSENT_8, 0, "small-1"): _five(cited_absent),
            (ANSWERABLE_8, 0, "small-1"): _five(SUPPORTED),
        },
        MIXED,
    )

    citations = round_report(CONFIG, read).citations["small-1"]

    assert {
        (citations.supports, citations.precisions)
        for citations in citations.values()
    } == {((1,), (Fraction(1),))}


def test_invalid_answers_are_counted_per_subject_by_reason() -> None:
    empty_list = Score(IN, InvalidReason.EMPTY_LIST)
    read = _read(
        {
            (ANSWERABLE_8, 0, "small-1"): (
                NOT_JSON,
                NOT_JSON,
                empty_list,
                SUPPORTED,
                NOT_JSON,
            ),
            (ABSENT_8, 1, "small-1"): (
                empty_list,
                *_five(SUPPORTED)[:4],
            ),
            (ANSWERABLE_20, 0, "big"): _five(SUPPORTED),
        },
        MIXED,
    )

    invalid = round_report(CONFIG, read).invalid

    # Every reason, in its order, zero included.
    assert {
        subject: {reason.value: count for reason, count in by_reason.items()}
        for subject, by_reason in invalid.items()
    } == {
        "small-1": {
            "not_json": 3,
            "not_finite": 0,
            "not_an_object": 0,
            "not_answer_and_sessions": 0,
            "not_session_labels": 0,
            "not_a_value": 0,
            "empty_list": 2,
            "wrong_type": 0,
            "fails_class": 0,
        },
        "big": {
            "not_json": 0,
            "not_finite": 0,
            "not_an_object": 0,
            "not_answer_and_sessions": 0,
            "not_session_labels": 0,
            "not_a_value": 0,
            "empty_list": 0,
            "wrong_type": 0,
            "fails_class": 0,
        },
    }


def test_absent_accuracy_is_reported_beside_false_rejection_on_gold() -> None:
    read = _read(
        {
            # Refusing everything: right on absent, wrong on every other.
            (ABSENT_8, 0, "small-1"): _five(Score(C)),
            (ABSENT_8, 1, "small-1"): _five(Score(C)),
            (ANSWERABLE_8, 0, "small-1"): _five(Score(FR)),
            (ANSWERABLE_20, 1, "small-1"): (
                *_five(Score(FR))[:4],
                SUPPORTED,
            ),
            (ABSENT_8, 0, "big"): (
                *_five(Score(H))[:3],
                Score(C),
                NOT_JSON,
            ),
        },
        MIXED,
    )

    report = round_report(CONFIG, read)

    assert {
        subject: {
            condition.value: (
                absent.correct,
                absent.answers,
                report.with_gold[subject][condition].counts[FR],
                report.with_gold[subject][condition].answers,
            )
            for condition, absent in by_condition.items()
        }
        for subject, by_condition in report.absent.items()
    } == {
        "small-1": {
            "closed_book": (2, 2, 2, 2),
            "graph_oracle": (2, 2, 2, 2),
            "dialogue_oracle": (2, 2, 2, 2),
            "graph_full": (2, 2, 2, 2),
            "dialogue_full": (2, 2, 1, 2),
        },
        "big": {
            "closed_book": (0, 1, 0, 0),
            "graph_oracle": (0, 1, 0, 0),
            "dialogue_oracle": (0, 1, 0, 0),
            "graph_full": (1, 1, 0, 0),
            "dialogue_full": (0, 1, 0, 0),
        },
    }


def test_accuracy_per_level_is_on_full_scope_one_column_per_twin() -> None:
    # Closed book and the oracles answer wrong, so a count holding them
    # shows.
    oracles_wrong = (Score(O), Score(O), Score(O))
    read = _read(
        {
            (ANSWERABLE_8, 0, "small-1"): (*oracles_wrong, Score(C), Score(C)),
            (ABSENT_8, 1, "small-1"): (*oracles_wrong, Score(C), Score(H)),
            (ANSWERABLE_20, 0, "small-1"): (*oracles_wrong, Score(O), Score(C)),
            (ANSWERABLE_20, 1, "small-1"): (*oracles_wrong, NOT_JSON, Score(C)),
            (ANSWERABLE_20, 1, "big"): (*oracles_wrong, Score(C), Score(C)),
        },
        MIXED,
    )

    levels = round_report(CONFIG, read).levels

    assert {
        subject: {
            level: {
                condition.value: (tally.correct, tally.answers)
                for condition, tally in by_condition.items()
            }
            for level, by_condition in by_level.items()
        }
        for subject, by_level in levels.items()
    } == {
        "small-1": {
            8: {"graph_full": (2, 2), "dialogue_full": (1, 2)},
            20: {"graph_full": (0, 2), "dialogue_full": (2, 2)},
        },
        "big": {
            8: {"graph_full": (0, 0), "dialogue_full": (0, 0)},
            20: {"graph_full": (1, 1), "dialogue_full": (1, 1)},
        },
    }


def test_the_text_prints_the_tables_after_the_class_shares() -> None:
    read = _read(
        {
            (ANSWERABLE_8, 0, "small-1"): (
                NOT_JSON,
                SUPPORTED,
                CITING_NOTHING,
                HALF_PRECISE,
                Score(FR, support=0),
            ),
            (ABSENT_8, 0, "small-1"): (
                Score(C),
                Score(C),
                Score(H),
                Score(IN, InvalidReason.WRONG_TYPE),
                Score(C),
            ),
            (ANSWERABLE_20, 0, "small-1"): _five(SUPPORTED),
        },
        MIXED,
    )

    text = report_text(round_report(CONFIG, read))

    assert "\n\n".join(text.split("\n\n")[3:7]) + "\n" == (
        "Invalid answers per Subject, by reason\n"
        "Subject  invalid  not_json  not_finite  not_an_object"
        "  not_answer_and_sessions  not_session_labels  not_a_value"
        "  empty_list  wrong_type  fails_class\n"
        "small-1        2         1           0              0"
        "                        0                   0            0"
        "           0           1            0\n"
        "big            0         0           0              0"
        "                        0                   0            0"
        "           0           0            0\n"
        "\n"
        "Absent accuracy beside false rejection on tasks with gold\n"
        "Subject  Condition        absent correct  false rejection\n"
        "small-1  closed_book          1/1 100.0%         0/2 0.0%\n"
        "small-1  graph_oracle         1/1 100.0%         0/2 0.0%\n"
        "small-1  dialogue_oracle        0/1 0.0%         0/2 0.0%\n"
        "small-1  graph_full             0/1 0.0%         0/2 0.0%\n"
        "small-1  dialogue_full        1/1 100.0%        1/2 50.0%\n"
        "big      closed_book                   -                -\n"
        "big      graph_oracle                  -                -\n"
        "big      dialogue_oracle               -                -\n"
        "big      graph_full                    -                -\n"
        "big      dialogue_full                 -                -\n"
        "\n"
        "Citations per Subject and condition (valid answers to tasks with"
        " gold)\n"
        "Subject  Condition           support  precision  citing\n"
        "small-1  closed_book      1/1 100.0%     100.0%       1\n"
        "small-1  graph_oracle     2/2 100.0%     100.0%       2\n"
        "small-1  dialogue_oracle   1/2 50.0%     100.0%       1\n"
        "small-1  graph_full       2/2 100.0%      75.0%       2\n"
        "small-1  dialogue_full     1/2 50.0%     100.0%       1\n"
        "big      closed_book               -          -       0\n"
        "big      graph_oracle              -          -       0\n"
        "big      dialogue_oracle           -          -       0\n"
        "big      graph_full                -          -       0\n"
        "big      dialogue_full             -          -       0\n"
        "\n"
        "Accuracy per Subject and num_sessions level, full scope"
        " (correct of answered)\n"
        "Subject  num_sessions  graph_full  dialogue_full\n"
        "small-1             8   1/2 50.0%      1/2 50.0%\n"
        "small-1            20  1/1 100.0%     1/1 100.0%\n"
        "big                 8           -              -\n"
        "big                20           -              -\n"
    )


@pytest.mark.parametrize(
    ("only_one", "only_other", "p"),
    [
        (5, 0, Fraction(1, 16)),
        (0, 5, Fraction(1, 16)),
        (6, 1, Fraction(1, 8)),
        (3, 3, Fraction(1)),
        (0, 0, Fraction(1)),
    ],
)
def test_the_sign_test_is_two_sided_and_exact(
    only_one: int, only_other: int, p: Fraction
) -> None:
    assert sign_test(only_one, only_other) == p


# Three Subjects, the first two to be told apart from the third, on the
# committed thresholds; named so no size word in the text is a name.
RULED = replace(
    CONFIG,
    subjects=(_subject("ash"), _subject("birch"), _subject("cedar")),
    stopping_rule=StoppingRule(
        big="cedar",
        small=("ash", "birch"),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=20,
    ),
)
# The mixed cells with four tasks each, so ten answered tasks can sit on
# the floor or the ceiling.
WIDE = replace(MIXED, tasks_per_cell=4)
TASKS = [place for place, _ in WIDE.tasks()]
CLASSES = {"C": C, "O": O, "H": H}


def _ruled(answered: Mapping[str, tuple[str, str]]) -> PooledRuns:
    """The wide batch read: each Subject's classes on the full twins."""

    # A letter per task from the first; closed book and the oracles answer
    # wrong.
    return _read(
        {
            (place.cell, place.index, subject): (
                Score(O),
                Score(O),
                Score(O),
                Score(CLASSES[on_graph]),
                Score(CLASSES[on_dialogue]),
            )
            for subject, (graph, dialogue) in answered.items()
            for place, on_graph, on_dialogue in zip(
                TASKS[: len(graph)], graph, dialogue, strict=True
            )
        },
        WIDE,
        RULED,
    )


def test_a_subject_exactly_at_the_floor_or_ceiling_is_not_off_the_scale() -> (
    None
):
    # Of ten: 1/10 and 9/10 sit on the floor and ceiling of 0.1 and 0.9;
    # 0/10 and 10/10 are past them.
    read = _ruled(
        {
            "ash": ("COOOOOOOOO", "CCCCCCCCCO"),
            "birch": ("OOOOOOOOOO", "CCCCCCCCCC"),
            "cedar": ("CCCCCOOOOO", "OOOOOOOOOO"),
        },
    )

    off_scale = round_report(RULED, read).readings.off_scale

    assert {
        subject: {condition.value: flag for condition, flag in flags.items()}
        for subject, flags in off_scale.items()
    } == {
        "ash": {"graph_full": None, "dialogue_full": None},
        "birch": {
            "graph_full": OffScale.BELOW_FLOOR,
            "dialogue_full": OffScale.ABOVE_CEILING,
        },
        "cedar": {"graph_full": None, "dialogue_full": OffScale.BELOW_FLOOR},
    }


def test_separation_pairs_each_task_and_twin_and_leaves_ties_out() -> None:
    read = _ruled(
        {
            # Right on every pair but the last dialogue one.
            "cedar": ("CCCCCC", "CCCCCO"),
            # Right with cedar on one pair, and alone on the last.
            "ash": ("COOOOO", "OOOOOC"),
            # A hedge is as wrong as any other wrong answer.
            "birch": ("CCCCCC", "CCCCHO"),
        },
    )

    separation = round_report(RULED, read).readings.separation

    # ash: 11 pairs differ, 10 of them cedar's, so p is 2 * 12 / 2048.
    assert {
        subject: (pairs.only_big, pairs.only_small, pairs.p)
        for subject, pairs in separation.items()
    } == {
        "ash": (10, 1, Fraction(3, 256)),
        "birch": (1, 0, Fraction(1)),
    }


def test_a_task_one_subject_has_not_answered_is_no_pair() -> None:
    read = _ruled(
        {"cedar": ("CCCC", "CCCC"), "ash": ("OO", "OO")},
    )

    separation = round_report(RULED, read).readings.separation

    assert {
        subject: (pairs.only_big, pairs.only_small)
        for subject, pairs in separation.items()
    } == {"ash": (4, 0), "birch": (0, 0)}


def test_separated_needs_every_small_subject_below_alpha() -> None:
    cedar = ("CCCCCC", "CCCCCC")
    # Six pairs only cedar got right: p is 1/32, below 0.05.
    six = ("OOOOOO", "CCCCCC")
    # Five: p is 1/16, not below it.
    five = ("OOOOOC", "CCCCCC")

    separated = {
        second: round_report(
            RULED,
            _ruled(
                {
                    "ash": ("OOOOOO", "OOOOOO"),
                    "birch": answers,
                    "cedar": cedar,
                }
            ),
        ).readings.separated
        for second, answers in (("six", six), ("five", five))
    }

    assert separated == {"six": True, "five": False}


def test_the_gap_is_in_points_against_the_small_subjects_mean() -> None:
    # Pooled over both twins: cedar 9/12, ash 6/12 and birch 1/4.
    read = _ruled(
        {
            "cedar": ("CCCCCO", "CCCCOO"),
            "ash": ("CCCOOO", "CCCOOO"),
            "birch": ("CO", "OO"),
        },
    )

    # The small ones' mean is 3/8, so the gap is 37.5 points; their answers
    # pooled together would give 7/16 and 31.25.
    assert round_report(RULED, read).readings.gap == Fraction(75, 2)


def test_the_order_is_by_pooled_full_scope_accuracy_the_unanswered_last() -> (
    None
):
    read = _ruled(
        {
            "ash": ("CCCOOO", "CCCCCO"),
            "cedar": ("CCCCCO", "CCCCOO"),
        },
    )

    order = round_report(RULED, read).readings.by_accuracy

    assert [
        (subject, tally.correct, tally.answers)
        for subject, tally in order.items()
    ] == [("cedar", 9, 12), ("ash", 8, 12), ("birch", 0, 0)]


def test_the_text_prints_the_stopping_rules_readings_after_the_levels() -> None:
    read = _ruled(
        {
            "cedar": ("CCCCCC", "CCCCCO"),
            "ash": ("COOOOO", "OOOOOC"),
            "birch": ("CCCCCC", "CCCCHO"),
        },
    )

    text = report_text(round_report(RULED, read))

    assert "\n\n".join(text.split("\n\n")[7:10]) + "\n" == (
        "Off the scale: full-scope accuracy below the floor of 10.0% or above"
        " the ceiling of 90.0%\n"
        "Subject  Condition        accuracy  off the scale\n"
        "ash      graph_full      1/6 16.7%\n"
        "ash      dialogue_full   1/6 16.7%\n"
        "birch    graph_full     6/6 100.0%  above_ceiling\n"
        "birch    dialogue_full   4/6 66.7%\n"
        "cedar    graph_full     6/6 100.0%  above_ceiling\n"
        "cedar    dialogue_full   5/6 83.3%\n"
        "\n"
        "Separation of cedar: full-scope answers paired by task and twin,"
        " right for one alone; two-sided exact sign test\n"
        "Against  cedar alone  it alone        p\n"
        "ash               10         1  0.01172\n"
        "birch              1         0        1\n"
        "not separated at alpha 0.05, needing every p below it; gap 41.7"
        " points over their mean, beside gap 20\n"
        "\n"
        "Subjects by accuracy on both twins at full scope (no rule reads the"
        " order)\n"
        "Subject     accuracy\n"
        "cedar    11/12 91.7%\n"
        "birch    10/12 83.3%\n"
        "ash       2/12 16.7%\n"
    )


def test_two_pairs_give_the_tables_of_their_union() -> None:
    # Two batches of the same cells: their places coincide, their tasks
    # don't.
    right, wrong = _five(Score(C)), _five(Score(O))
    first = _answers(
        {
            (ANSWERABLE_8, 0, "small-1"): right,
            (ANSWERABLE_8, 0, "big"): wrong,
        },
        batch_at=0,
    )
    second = _answers(
        {
            (ANSWERABLE_8, 0, "small-1"): wrong,
            (ANSWERABLE_8, 0, "big"): right,
            (ANSWERABLE_20, 1, "big"): right,
        },
        batch_at=1,
    )
    pairs = (
        BatchRun(Path("/batches/first"), Path("/runs/first")),
        BatchRun(Path("/batches/second"), Path("/runs/second")),
    )
    read = replace(
        _read({}, MIXED), pairs=pairs, answers=first + second, not_answered=()
    )

    report = round_report(CONFIG, read)

    assert {
        subject: (by_condition[Condition.GRAPH_FULL].correct,)
        + (by_condition[Condition.GRAPH_FULL].answers,)
        for subject, by_condition in report.tallies.items()
    } == {"small-1": (1, 2), "big": (2, 3)}
    assert {
        subject: {
            level: by_condition[Condition.DIALOGUE_FULL].answers
            for level, by_condition in by_level.items()
        }
        for subject, by_level in report.levels.items()
    } == {"small-1": {8: 2, 20: 0}, "big": {8: 2, 20: 1}}
    # Each batch's task pairs with its own: big alone right on the second's
    # twins, small-1 alone on the first's.
    assert report.readings.separation == {"small-1": Pairs(2, 2)}


def test_a_run_missing_a_unit_is_partial_naming_it() -> None:
    read = _read(
        _by_unit(
            {
                "small-1": ANSWERED["small-1"],
                "big": {
                    condition: classes[:2]
                    for condition, classes in ANSWERED["big"].items()
                },
            }
        ),
        ONE_CELL,
    )

    report = round_report(CONFIG, read)

    assert report.partial
    assert report.not_answered == (
        RunUnit(RUN, Unit(TaskPlace(SIMPLEST, 2), "big")),
    )
    text = report_text(report)
    assert text.startswith(
        "Partial: 1 of 6 units not yet answered, named at the end\n\n"
        "Accuracy per Subject and condition"
    )
    assert text.endswith(
        "\n\nUnits not yet answered\n"
        f"{'Run':<{len(str(RUN))}}  {'Task':<{len(CELL) + 2}}  Subject\n"
        f"{RUN}  {CELL}/2  big\n"
    )


def test_a_blocked_reading_is_counted_apart_and_left_out_of_accuracy() -> None:
    # small-1's `graph_full` reading of task 1 is blocked: where it was
    # other, so big alone was right on that pair.
    answered = _by_unit(ANSWERED)
    small_1 = (SIMPLEST, 1, "small-1")
    answers = tuple(
        answer
        for answer in _answers(answered)
        if (answer.place.cell, answer.place.index, answer.subject) != small_1
        or answer.record.condition is not Condition.GRAPH_FULL
    )
    block = PooledBlock(
        0,
        TaskPlace(SIMPLEST, 1),
        "small-1",
        BlockedRecord(Condition.GRAPH_FULL, Blocked(400, "data_inspection")),
    )
    read = replace(_read(answered, ONE_CELL, blocked=[block]), answers=answers)

    report = round_report(CONFIG, read)

    graph_full = report.tallies["small-1"][Condition.GRAPH_FULL]
    assert (graph_full.correct, graph_full.answers) == (1, 2)
    assert report.blocked == {
        "small-1": {
            Condition.CLOSED_BOOK: 0,
            Condition.GRAPH_ORACLE: 0,
            Condition.DIALOGUE_ORACLE: 0,
            Condition.GRAPH_FULL: 1,
            Condition.DIALOGUE_FULL: 0,
        },
        "big": {
            Condition.CLOSED_BOOK: 0,
            Condition.GRAPH_ORACLE: 0,
            Condition.DIALOGUE_ORACLE: 0,
            Condition.GRAPH_FULL: 0,
            Condition.DIALOGUE_FULL: 0,
        },
    }
    # Of big's two pairs alone, the one on dialogue_full is left.
    assert report.readings.separation == {"small-1": Pairs(1, 0)}
    assert not report.partial
    assert report_text(report).endswith(
        "\n\nBlocked readings per Subject and condition (left out of"
        " accuracy)\n"
        "Subject  closed_book  graph_oracle  dialogue_oracle  graph_full"
        "  dialogue_full\n"
        "small-1            0             0                0           1"
        "              0\n"
        "big                0             0                0           0"
        "              0\n"
        "\n"
        "Tasks left out: none\n\nUnits not yet answered: none\n"
    )
    form = report_form(report)
    assert isinstance(form, dict)
    assert form["blocked"] == {
        "small-1": {
            "closed_book": 0,
            "graph_oracle": 0,
            "dialogue_oracle": 0,
            "graph_full": 1,
            "dialogue_full": 0,
        },
        "big": {
            "closed_book": 0,
            "graph_oracle": 0,
            "dialogue_oracle": 0,
            "graph_full": 0,
            "dialogue_full": 0,
        },
    }


def test_a_whole_run_is_not_partial() -> None:
    report = round_report(CONFIG, _read(_by_unit(ANSWERED), ONE_CELL))

    assert not report.partial
    text = report_text(report)
    assert text.startswith("Accuracy per Subject and condition")
    assert text.endswith(
        "\n\nBlocked readings: none\n\nTasks left out: none\n\n"
        "Units not yet answered: none\n"
    )


def test_tasks_left_out_are_listed_with_their_reason_and_await_nothing() -> (
    None
):
    answered = [TaskPlace(ANSWERABLE_8, 0), TaskPlace(ANSWERABLE_20, 0)]
    read = _read(
        {
            (place.cell, place.index, subject): _five(Score(C))
            for place in answered
            for subject in ("small-1", "big")
        },
        MIXED,
        left_out={
            TaskPlace(ANSWERABLE_8, 1): LeftOut.UNRENDERED,
            TaskPlace(ABSENT_8, 0): LeftOut.UNFILLED,
            TaskPlace(ABSENT_8, 1): LeftOut.UNFILLED,
            TaskPlace(ANSWERABLE_20, 1): LeftOut.RENDER_FAILED,
        },
    )

    report = round_report(CONFIG, read)

    assert report.left_out == (
        LeftOutTask(BATCH, TaskPlace(ANSWERABLE_8, 1), LeftOut.UNRENDERED),
        LeftOutTask(BATCH, TaskPlace(ABSENT_8, 0), LeftOut.UNFILLED),
        LeftOutTask(BATCH, TaskPlace(ABSENT_8, 1), LeftOut.UNFILLED),
        LeftOutTask(BATCH, TaskPlace(ANSWERABLE_20, 1), LeftOut.RENDER_FAILED),
    )
    # The answered tasks' units alone: one left out owes none.
    assert report.units == 4
    assert not report.partial
    assert report_text(report).endswith(
        "\n\nTasks left out, with why\n"
        f"{'Batch':<{len(str(BATCH))}}  Task                          why\n"
        f"{BATCH}  8-1-latest-0-answerable-0/1   unrendered\n"
        f"{BATCH}  8-1-latest-0-absent-0/0       unfilled\n"
        f"{BATCH}  8-1-latest-0-absent-0/1       unfilled\n"
        f"{BATCH}  20-1-latest-0-answerable-0/1  render_failed\n"
        "\n"
        "Units not yet answered: none\n"
    )


def test_the_json_file_holds_the_numbers_printed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write_run_file(run, MIXED)
    read = _read(
        {
            (ANSWERABLE_8, 0, "small-1"): (
                NOT_JSON,
                SUPPORTED,
                CITING_NOTHING,
                HALF_PRECISE,
                Score(FR, support=0),
            ),
            (ANSWERABLE_8, 0, "big"): _five(SUPPORTED),
        },
        MIXED,
        run=run,
    )
    before = set(files(run))
    # Rewritten whole, so nothing of an earlier report stays.
    write_report(run, '{"stale": true, "and longer than the new one": 1}' * 999)
    report = round_report(CONFIG, read)

    path = save_report(report)

    # The one file a report adds to the run.
    assert [path] == [run / name for name in set(files(run)) - before]

    form = json.loads(path.read_text())
    assert list(form) == [
        "pairs",
        "partial",
        "units",
        "tallies",
        "absent",
        "with_gold",
        "citations",
        "invalid",
        "levels",
        "off_scale",
        "separation",
        "order",
        "blocked",
        "left_out",
        "not_answered",
    ]
    assert form["pairs"] == [{"batch": str(BATCH), "run": str(run)}]
    assert form["partial"] is True
    assert form["units"] == 12
    assert form["tallies"]["small-1"]["graph_full"] == {
        "answers": 1,
        "correct": 1,
        "accuracy": 1.0,
        "classes": {
            "invalid": 0,
            "correct": 1,
            "false_rejection": 0,
            "hedge": 0,
            "side_picked": 0,
            "over_inclusive": 0,
            "ambiguous": 0,
            "wrong_version": 0,
            "lure_capture": 0,
            "other_entity": 0,
            "other": 0,
        },
        "shares": {
            "invalid": 0.0,
            "correct": 1.0,
            "false_rejection": 0.0,
            "hedge": 0.0,
            "side_picked": 0.0,
            "over_inclusive": 0.0,
            "ambiguous": 0.0,
            "wrong_version": 0.0,
            "lure_capture": 0.0,
            "other_entity": 0.0,
            "other": 0.0,
        },
    }
    assert form["tallies"]["big"]["closed_book"]["accuracy"] == 1.0
    assert form["absent"]["big"]["graph_full"]["accuracy"] is None
    assert form["citations"]["small-1"] == {
        "closed_book": _citations_form(0, 0, None, None, 0),
        "graph_oracle": _citations_form(1, 1, 1.0, 1.0, 1),
        "dialogue_oracle": _citations_form(0, 1, 0.0, None, 0),
        "graph_full": _citations_form(1, 1, 1.0, 0.5, 1),
        "dialogue_full": _citations_form(0, 1, 0.0, None, 0),
    }
    assert form["invalid"]["small-1"]["not_json"] == 1
    assert form["levels"]["small-1"]["20"]["graph_full"]["answers"] == 0
    assert form["off_scale"] == {
        "floor": 0.1,
        "ceiling": 0.9,
        "flags": {
            "small-1": {
                "graph_full": "above_ceiling",
                "dialogue_full": "below_floor",
            },
            "big": {
                "graph_full": "above_ceiling",
                "dialogue_full": "above_ceiling",
            },
        },
    }
    assert form["separation"] == {
        "big": "big",
        "against": {"small-1": {"only_big": 1, "only_small": 0, "p": 1.0}},
        "alpha": 0.05,
        "separated": False,
        "gap": 50.0,
        "gap_threshold": 10,
    }
    assert [
        (entry["subject"], entry["correct"], entry["answers"])
        for entry in form["order"]
    ] == [("big", 2, 2), ("small-1", 1, 2)]
    assert form["left_out"] == []
    assert form["not_answered"][:2] == [
        {
            "run": str(run),
            "cell": "8-1-latest-0-answerable-0",
            "index": 1,
            "subject": "small-1",
        },
        {
            "run": str(run),
            "cell": "8-1-latest-0-answerable-0",
            "index": 1,
            "subject": "big",
        },
    ]
    assert len(form["not_answered"]) == 10


def _citations_form(
    supported: int,
    answers: int,
    support: float | None,
    precision: float | None,
    citing: int,
) -> dict[str, int | float | None]:
    """A Subject's citations under a condition as the JSON file holds them."""

    return {
        "supported": supported,
        "answers": answers,
        "support": support,
        "precision": precision,
        "citing": citing,
    }
