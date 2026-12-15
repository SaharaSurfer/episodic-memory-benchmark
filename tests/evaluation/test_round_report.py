import json
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.build_pass import write_batch
from mbench.core.llm_client.client import LlmResponse, Usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.round_report import report_text, round_report
from mbench.evaluation.run import AnswerRecord, answer_file_text
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.pass_run import BatchRefusedError
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters
from mbench.written_form import written_form
from tests.batches import SIMPLEST

BATCH_SEED = 7
# The directory of the batch's one cell under the run's answers.
CELL = "8-1-latest-0-answerable-0"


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


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def batch(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A built batch of one cell's three tasks; the report reads no twin."""

    out = tmp_path_factory.mktemp("built") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 3), out)

    return out


def _record(condition: Condition, answer_class: AnswerClass) -> AnswerRecord:
    """A record of the condition, scored in the class."""

    return AnswerRecord(
        condition=condition,
        response=LlmResponse(
            text='{"answer": "$5.00", "sessions": ["S-03"]}',
            model="maker/model-1",
            provider="maker",
            usage=Usage(input_tokens=1200, output_tokens=40, cost=None),
        ),
        constrained=True,
        score=Score(answer_class),
    )


def _run(
    path: Path,
    answered: Mapping[str, Mapping[Condition, Sequence[AnswerClass]]],
    batch_seed: int = BATCH_SEED,
) -> Path:
    """A run directory of the batch holding the answers, task by task."""

    parameters = BatchParameters(batch_seed, (SIMPLEST,), 3)
    path.mkdir()
    (path / "run.json").write_text(json.dumps(written_form(parameters)))

    for subject, by_condition in answered.items():
        tasks = len(next(iter(by_condition.values())))
        for index in range(tasks):
            records = [
                _record(condition, classes[index])
                for condition, classes in by_condition.items()
            ]
            answers = path / "answers" / CELL / str(index) / f"{subject}.jsonl"
            answers.parent.mkdir(parents=True, exist_ok=True)
            answers.write_text(answer_file_text(records), encoding="utf-8")

    return path


def test_accuracy_per_subject_and_condition_counts_the_correct(
    batch: Path, tmp_path: Path
) -> None:
    report = round_report(CONFIG, batch, _run(tmp_path / "run", ANSWERED))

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


def test_subjects_come_in_the_configs_order_and_conditions_in_theirs(
    batch: Path, tmp_path: Path
) -> None:
    report = round_report(CONFIG, batch, _run(tmp_path / "run", ANSWERED))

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


def test_class_shares_per_subject_and_condition_are_of_the_answers(
    batch: Path, tmp_path: Path
) -> None:
    report = round_report(CONFIG, batch, _run(tmp_path / "run", ANSWERED))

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


def test_a_subject_with_no_answers_has_no_accuracy_and_no_shares(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "run", {"big": ANSWERED["big"]})

    report = round_report(CONFIG, batch, run)

    small = report.tallies["small-1"][Condition.GRAPH_FULL]
    assert (small.answers, small.accuracy, small.shares) == (0, None, {})


def _share_rows(text: str) -> dict[tuple[str, str], list[str]]:
    """The class table's rows by Subject and condition: count, then shares."""

    lines = text.split("\n\n")[1].splitlines()[2:]

    return {
        (subject, condition): rest
        for subject, condition, *rest in (line.split() for line in lines)
    }


def test_the_text_prints_both_tables(batch: Path, tmp_path: Path) -> None:
    run = _run(
        tmp_path / "run",
        {
            "small-1": ANSWERED["small-1"],
            "big": {
                **ANSWERED["big"],
                Condition.DIALOGUE_FULL: (C, C, C),
            },
        },
    )

    text = report_text(round_report(CONFIG, batch, run))

    assert text == (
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


def test_printed_shares_sum_to_a_hundred_in_every_row_even_in_thirds(
    batch: Path, tmp_path: Path
) -> None:
    # Thirds each round down to 33.3, so a row printed as rounded alone
    # would sum to 99.9.
    run = _run(tmp_path / "run", ANSWERED)

    rows = _share_rows(report_text(round_report(CONFIG, batch, run)))

    assert {
        sum(Fraction(share) for share in shares[1:]) for shares in rows.values()
    } == {100}


def test_a_subject_with_no_answers_prints_dashes(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "run", {"big": ANSWERED["big"]})

    text = report_text(round_report(CONFIG, batch, run))

    assert text.splitlines()[2] == (
        "small-1            -             -                -           -"
        "              -"
    )
    assert _share_rows(text)["small-1", "closed_book"] == ["0"] + ["-"] * 11


def test_a_directory_holding_no_run_is_refused_naming_it(
    batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()

    with pytest.raises(BatchRefusedError, match=f"^{run}: holds no run"):
        round_report(CONFIG, batch, run)


def test_a_run_of_another_batch_is_refused_naming_it(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "run", ANSWERED, batch_seed=8)

    with pytest.raises(
        BatchRefusedError, match=f"^{run}: answers another batch: "
    ):
        round_report(CONFIG, batch, run)
