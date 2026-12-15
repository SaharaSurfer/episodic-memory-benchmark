from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import EvaluationConfig
from mbench.evaluation.run import (
    Unit,
    answer_path,
    check_run_of,
    read_answer_file,
)
from mbench.evaluation.scoring import AnswerClass
from mbench.pass_run import complete_batch, refusing

# Printed in place of a number with no answers under it.
_NONE = "-"


@dataclass(frozen=True)
class Tally:
    """How many of a Subject's answers under a condition fell in each class."""

    # Every class, in the order they are checked, zero included.
    counts: Mapping[AnswerClass, int]

    @property
    def answers(self) -> int:
        """How many answers were counted."""

        return sum(self.counts.values())

    @property
    def correct(self) -> int:
        """How many answers were correct."""

        return self.counts[AnswerClass.CORRECT]

    @property
    def accuracy(self) -> Fraction | None:
        """The share of the answers that were correct; None for none."""

        if not self.answers:
            return None

        return Fraction(self.correct, self.answers)

    @property
    def shares(self) -> dict[AnswerClass, Fraction]:
        """Each class's share of the answers, in class order; empty for none."""

        if not self.answers:
            return {}

        # One class per answer, so the shares sum to one exactly.
        return {
            answer_class: Fraction(count, self.answers)
            for answer_class, count in self.counts.items()
        }


@dataclass(frozen=True)
class RoundReport:
    """A run's answers counted per Subject and condition."""

    # Subjects in the config's order, each with the conditions in theirs.
    tallies: Mapping[str, Mapping[Condition, Tally]]


def round_report(
    config: EvaluationConfig, batch: Path, run: Path
) -> RoundReport:
    """Count the run's answers to the batch per Subject and condition."""

    with refusing(batch):
        parameters = complete_batch(batch)
    with refusing(run):
        check_run_of(run, parameters)

    counters = {
        subject.name: {
            condition: Counter[AnswerClass]() for condition in Condition
        }
        for subject in config.subjects
    }
    for place, _ in parameters.tasks():
        for name, by_condition in counters.items():
            # A left-out task or a unit not yet answered has no file, so it
            # adds nothing to any count.
            path = answer_path(run, Unit(place, name))
            if not path.is_file():
                continue
            for record in read_answer_file(path):
                by_condition[record.condition][record.score.answer_class] += 1

    return RoundReport(
        tallies={
            name: {
                condition: Tally(
                    {
                        answer_class: counter[answer_class]
                        for answer_class in AnswerClass
                    }
                )
                for condition, counter in by_condition.items()
            }
            for name, by_condition in counters.items()
        }
    )


def report_text(report: RoundReport) -> str:
    """The report's tables as plain text, each under its title."""

    return "\n".join([_accuracy_table(report), _shares_table(report)])


def _accuracy_table(report: RoundReport) -> str:
    """Each Subject's correct answers of all under each condition."""

    header = ["Subject", *(condition.value for condition in Condition)]
    rows = [
        [name, *(_accuracy(tally) for tally in by_condition.values())]
        for name, by_condition in report.tallies.items()
    ]

    return (
        "Accuracy per Subject and condition (correct of answered)\n"
        + _table(header, rows, label_columns=1)
    )


def _accuracy(tally: Tally) -> str:
    """The tally's correct of its answers and their percentage."""

    if tally.accuracy is None:
        return _NONE

    return f"{tally.correct}/{tally.answers} {float(tally.accuracy):.1%}"


def _shares_table(report: RoundReport) -> str:
    """Each class's share of a Subject's answers under each condition."""

    header = [
        "Subject",
        "Condition",
        "Answers",
        *(answer_class.value for answer_class in AnswerClass),
    ]
    rows = [
        [name, condition.value, str(tally.answers), *_percentages(tally)]
        for name, by_condition in report.tallies.items()
        for condition, tally in by_condition.items()
    ]

    return (
        "Answer class shares per Subject and condition (% of answered)\n"
        + _table(header, rows, label_columns=2)
    )


def _percentages(tally: Tally) -> list[str]:
    """Each class's share in tenths of a percent, the row summing to 100.0."""

    if not tally.answers:
        return [_NONE] * len(AnswerClass)

    # Largest remainder: each share rounded down, and the tenths that leaves
    # given to the largest remainders, the earlier class first on a tie. A
    # row rounded share by share could print 99.9, as three thirds do.
    exact = [share * 1000 for share in tally.shares.values()]
    tenths = [int(value) for value in exact]
    left = 1000 - sum(tenths)
    by_remainder = sorted(
        range(len(exact)), key=lambda at: tenths[at] - exact[at]
    )
    for at in by_remainder[:left]:
        tenths[at] += 1

    return [f"{value // 10}.{value % 10}" for value in tenths]


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], label_columns: int
) -> str:
    """The rows under the header in columns, labels left and numbers right."""

    widths = [
        max(len(row[at]) for row in [header, *rows])
        for at in range(len(header))
    ]
    lines = [
        "  ".join(
            cell.ljust(width) if at < label_columns else cell.rjust(width)
            for at, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in [header, *rows]
    ]

    return "".join(line + "\n" for line in lines)
