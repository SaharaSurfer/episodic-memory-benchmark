from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from fractions import Fraction
from math import comb
from pathlib import Path

from mbench.challenge.spec import Status
from mbench.core.answer_schema import InvalidReason
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import EvaluationConfig, StoppingRule
from mbench.evaluation.run import (
    AnswerRecord,
    Unit,
    answer_path,
    check_run_of,
    read_answer_file,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.pass_run import complete_batch, refusing
from mbench.task import BatchParameters, TaskPlace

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
class Citations:
    """A Subject's citation scores under a condition, on tasks with gold."""

    # One per valid answer: 1 where its citations support it, else 0.
    supports: tuple[int, ...]
    # One per valid answer citing a session; an answer citing nothing has
    # no precision, and neither 0 nor 1 would be fair to the mean.
    precisions: tuple[Fraction, ...]

    @property
    def support(self) -> Fraction | None:
        """The share of the answers supported; None for none."""

        return _mean(self.supports)

    @property
    def precision(self) -> Fraction | None:
        """The mean precision of the answers citing; None for none."""

        return _mean(self.precisions)


def _mean(values: Sequence[int | Fraction]) -> Fraction | None:
    """The values' mean; None for none."""

    if not values:
        return None

    return Fraction(sum(values), len(values))


# The conditions accuracy per level and the stopping rule read: a twin
# each, every session given.
_FULL_SCOPE = (Condition.GRAPH_FULL, Condition.DIALOGUE_FULL)


class OffScale(StrEnum):
    """Which side of the stopping rule's scale an accuracy falls off."""

    BELOW_FLOOR = auto()
    ABOVE_CEILING = auto()


@dataclass(frozen=True)
class Pairs:
    """The (task, twin) pairs on which exactly one of two Subjects was right."""

    only_big: int
    only_small: int

    @property
    def p(self) -> Fraction:
        """The two-sided exact sign test's p on the pairs."""

        return sign_test(self.only_big, self.only_small)


@dataclass(frozen=True)
class Readings:
    """What the stopping rule reads off a round's full-scope answers."""

    rule: StoppingRule
    # Each Subject's flag per twin; None on the scale or with no answers.
    off_scale: Mapping[str, Mapping[Condition, OffScale | None]]
    # Against each Subject the rule calls small, in the rule's order.
    separation: Mapping[str, Pairs]
    # Accuracy points between the rule's big Subject and the mean of its
    # small ones'; None when one of them has no answers.
    gap: Fraction | None
    # Every Subject's pooled full-scope tally, the most accurate first.
    by_accuracy: Mapping[str, Tally]

    @property
    def separated(self) -> bool:
        """Whether the sign test's p is below alpha against every small one."""

        alpha = _decimal(self.rule.alpha)

        return all(pairs.p < alpha for pairs in self.separation.values())


def sign_test(only_one: int, only_other: int) -> Fraction:
    """The two-sided exact sign test's p for the pairs only each got right."""

    # Under the null each differing pair goes either way with even odds;
    # the tail as far out as the smaller count is doubled, at most to one.
    pairs = only_one + only_other
    tail = sum(comb(pairs, k) for k in range(min(only_one, only_other) + 1))

    return min(Fraction(1), Fraction(2 * tail, 2**pairs))


def _decimal(threshold: float) -> Fraction:
    """The threshold as the decimal the config writes."""

    # As a binary float 0.1 is a little above a tenth, so 1/10 compared
    # with it would fall below the floor it sits on.
    return Fraction(repr(threshold))


@dataclass(frozen=True)
class RoundReport:
    """A run's answers counted per Subject and condition."""

    # Each Subject-keyed mapping holds the Subjects in the config's order,
    # each with the conditions in theirs.
    tallies: Mapping[str, Mapping[Condition, Tally]]
    # Of the answers to absent tasks alone, and to every other task alone:
    # false rejection beside absent accuracy, since refusing everything is
    # right on every absent task.
    absent: Mapping[str, Mapping[Condition, Tally]]
    with_gold: Mapping[str, Mapping[Condition, Tally]]
    # An absent task's answer cites nothing to score, so it is left out.
    citations: Mapping[str, Mapping[Condition, Citations]]
    # Each Subject's invalid answers under any condition, by every reason
    # in its order, zero included.
    invalid: Mapping[str, Mapping[InvalidReason, int]]
    # The full-scope tallies per `num_sessions` level, smallest first.
    levels: Mapping[str, Mapping[int, Mapping[Condition, Tally]]]
    readings: Readings


@dataclass(frozen=True)
class _Answer:
    """One record of a run, with the task it answers and who answered."""

    place: TaskPlace
    subject: str
    record: AnswerRecord


def round_report(
    config: EvaluationConfig, batch: Path, run: Path
) -> RoundReport:
    """Count the run's answers to the batch per Subject and condition."""

    with refusing(batch):
        parameters = complete_batch(batch)
    with refusing(run):
        check_run_of(run, parameters)

    names = [subject.name for subject in config.subjects]
    answers = _answers(names, parameters, run)
    tallies = _per_condition(names, Condition, answers, _tally)
    # The task's cell gives its status and level, so no task file is read.
    absent = [answer for answer in answers if _is_absent(answer)]
    with_gold = [answer for answer in answers if not _is_absent(answer)]
    by_level = {
        level: _per_condition(
            names,
            _FULL_SCOPE,
            [
                answer
                for answer in answers
                if answer.place.cell.num_sessions == level
            ],
            _tally,
        )
        for level in sorted({cell.num_sessions for cell in parameters.cells})
    }

    return RoundReport(
        tallies=tallies,
        absent=_per_condition(names, Condition, absent, _tally),
        with_gold=_per_condition(names, Condition, with_gold, _tally),
        citations=_per_condition(names, Condition, with_gold, _citations),
        invalid={
            name: _invalid(
                answer.record.score
                for answer in answers
                if answer.subject == name
            )
            for name in names
        },
        levels={
            name: {level: by_name[name] for level, by_name in by_level.items()}
            for name in names
        },
        readings=_readings(config.stopping_rule, tallies, answers),
    )


def _answers(
    names: Sequence[str], parameters: BatchParameters, run: Path
) -> list[_Answer]:
    """Every record the run holds for the Subjects, in batch order."""

    answers: list[_Answer] = []
    for place, _ in parameters.tasks():
        for name in names:
            # A left-out task or a unit not yet answered has no file, so it
            # adds nothing to any count.
            path = answer_path(run, Unit(place, name))
            if not path.is_file():
                continue
            answers.extend(
                _Answer(place, name, record)
                for record in read_answer_file(path)
            )

    return answers


def _is_absent(answer: _Answer) -> bool:
    """Whether the answer is to a task whose gold is that nothing is held."""

    return answer.place.cell.spec.status is Status.ABSENT


def _per_condition[T](
    names: Sequence[str],
    conditions: Iterable[Condition],
    answers: Sequence[_Answer],
    measure: Callable[[Sequence[Score]], T],
) -> dict[str, dict[Condition, T]]:
    """The measure of each Subject's scores under each condition."""

    return {
        name: {
            condition: measure(
                [
                    answer.record.score
                    for answer in answers
                    if answer.subject == name
                    and answer.record.condition is condition
                ]
            )
            for condition in conditions
        }
        for name in names
    }


def _tally(scores: Iterable[Score]) -> Tally:
    """How many of the scores fell in each class."""

    return _tally_of(Counter(score.answer_class for score in scores))


def _tally_of(counter: Counter[AnswerClass]) -> Tally:
    """The counter's counts as a tally of every class, zero included."""

    return Tally(
        {answer_class: counter[answer_class] for answer_class in AnswerClass}
    )


def _citations(scores: Sequence[Score]) -> Citations:
    """The supports and precisions the scores hold; invalid ones hold none."""

    return Citations(
        supports=tuple(
            score.support for score in scores if score.support is not None
        ),
        precisions=tuple(
            score.precision for score in scores if score.precision is not None
        ),
    )


def _invalid(scores: Iterable[Score]) -> dict[InvalidReason, int]:
    """How many of the scores were invalid for each reason."""

    counter = Counter(score.invalid_reason for score in scores)

    return {reason: counter[reason] for reason in InvalidReason}


def _readings(
    rule: StoppingRule,
    tallies: Mapping[str, Mapping[Condition, Tally]],
    answers: Sequence[_Answer],
) -> Readings:
    """The stopping rule's readings of the tallies and the answers."""

    pooled = {
        name: _pooled(by_condition[condition] for condition in _FULL_SCOPE)
        for name, by_condition in tallies.items()
    }
    # Stable, so Subjects of one accuracy keep the config's order.
    order = sorted(pooled, key=lambda name: _descending(pooled[name].accuracy))
    right = {
        (answer.subject, answer.place, answer.record.condition): (
            answer.record.score.answer_class is AnswerClass.CORRECT
        )
        for answer in answers
        if answer.record.condition in _FULL_SCOPE
    }

    return Readings(
        rule=rule,
        off_scale={
            name: {
                condition: _off_scale(rule, by_condition[condition].accuracy)
                for condition in _FULL_SCOPE
            }
            for name, by_condition in tallies.items()
        },
        separation={
            small: _pairs(right, rule.big, small) for small in rule.small
        },
        gap=_gap(
            pooled[rule.big].accuracy,
            [pooled[small].accuracy for small in rule.small],
        ),
        by_accuracy={name: pooled[name] for name in order},
    )


def _pooled(tallies: Iterable[Tally]) -> Tally:
    """The tallies' counts added class by class."""

    counter: Counter[AnswerClass] = Counter()
    for tally in tallies:
        counter.update(tally.counts)

    return _tally_of(counter)


def _descending(accuracy: Fraction | None) -> tuple[bool, Fraction]:
    """A sort key putting the higher accuracy first and None last."""

    if accuracy is None:
        return (True, Fraction(0))

    return (False, -accuracy)


def _off_scale(
    rule: StoppingRule, accuracy: Fraction | None
) -> OffScale | None:
    """Which side of the rule's scale the accuracy falls off, if either."""

    if accuracy is None:
        return None
    if accuracy < _decimal(rule.floor):
        return OffScale.BELOW_FLOOR
    if accuracy > _decimal(rule.ceiling):
        return OffScale.ABOVE_CEILING

    return None


def _pairs(
    right: Mapping[tuple[str, TaskPlace, Condition], bool],
    big: str,
    small: str,
) -> Pairs:
    """The pairs one Subject got right and the other not, each way."""

    only_big = only_small = 0
    for (subject, place, condition), big_right in right.items():
        if subject != big:
            continue
        # A task the other has not answered makes no pair.
        small_right = right.get((small, place, condition))
        if small_right is None or small_right == big_right:
            continue
        if big_right:
            only_big += 1
        else:
            only_small += 1

    return Pairs(only_big, only_small)


def _gap(
    big: Fraction | None, small: Sequence[Fraction | None]
) -> Fraction | None:
    """Accuracy points from the small Subjects' mean up to the big one's."""

    known = [accuracy for accuracy in small if accuracy is not None]
    mean = _mean(known)
    if big is None or mean is None or len(known) < len(small):
        return None

    return 100 * (big - mean)


def report_text(report: RoundReport) -> str:
    """The report's tables as plain text, each under its title."""

    return "\n".join(
        [
            _accuracy_table(report),
            _shares_table(report),
            _invalid_table(report),
            _absent_table(report),
            _citations_table(report),
            _levels_table(report),
            _off_scale_table(report),
            _separation_table(report.readings),
            _order_table(report.readings),
        ]
    )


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

    return _count_of(tally.correct, tally.answers)


def _count_of(count: int, total: int) -> str:
    """The count of the total and its percentage; a dash for no total."""

    if not total:
        return _NONE

    return f"{count}/{total} {count / total:.1%}"


def _percentage(share: Fraction | None) -> str:
    """The share as a percentage; a dash for None."""

    if share is None:
        return _NONE

    return f"{float(share):.1%}"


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


def _invalid_table(report: RoundReport) -> str:
    """Each Subject's invalid answers under any condition, by reason."""

    header = ["Subject", "invalid", *(reason.value for reason in InvalidReason)]
    rows = [
        [name, str(sum(by_reason.values())), *map(str, by_reason.values())]
        for name, by_reason in report.invalid.items()
    ]

    return "Invalid answers per Subject, by reason\n" + _table(
        header, rows, label_columns=1
    )


def _absent_table(report: RoundReport) -> str:
    """Each Subject's absent accuracy beside its false rejection."""

    header = ["Subject", "Condition", "absent correct", "false rejection"]
    rows = []
    for name, by_condition in report.absent.items():
        for condition, absent in by_condition.items():
            with_gold = report.with_gold[name][condition]
            rejected = with_gold.counts[AnswerClass.FALSE_REJECTION]
            rows.append(
                [
                    name,
                    condition.value,
                    _accuracy(absent),
                    _count_of(rejected, with_gold.answers),
                ]
            )

    return (
        "Absent accuracy beside false rejection on tasks with gold\n"
        + _table(header, rows, label_columns=2)
    )


def _citations_table(report: RoundReport) -> str:
    """Each Subject's support and precision under each condition."""

    header = ["Subject", "Condition", "support", "precision", "citing"]
    rows = [
        [
            name,
            condition.value,
            _count_of(sum(citations.supports), len(citations.supports)),
            _percentage(citations.precision),
            str(len(citations.precisions)),
        ]
        for name, by_condition in report.citations.items()
        for condition, citations in by_condition.items()
    ]

    return (
        "Citations per Subject and condition"
        " (valid answers to tasks with gold)\n"
        + _table(header, rows, label_columns=2)
    )


def _levels_table(report: RoundReport) -> str:
    """Each Subject's full-scope accuracy per level, a column per twin."""

    header = [
        "Subject",
        "num_sessions",
        *(condition.value for condition in _FULL_SCOPE),
    ]
    rows = [
        [name, str(level), *map(_accuracy, by_condition.values())]
        for name, by_level in report.levels.items()
        for level, by_condition in by_level.items()
    ]

    return (
        "Accuracy per Subject and num_sessions level, full scope"
        " (correct of answered)\n" + _table(header, rows, label_columns=1)
    )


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


def _off_scale_table(report: RoundReport) -> str:
    """Each Subject's full-scope accuracy per twin, flagged off the scale."""

    rule = report.readings.rule
    header = ["Subject", "Condition", "accuracy", "off the scale"]
    rows = [
        [
            name,
            condition.value,
            _accuracy(report.tallies[name][condition]),
            "" if flag is None else flag.value,
        ]
        for name, flags in report.readings.off_scale.items()
        for condition, flag in flags.items()
    ]

    return (
        "Off the scale: full-scope accuracy below the floor of"
        f" {_decimal(rule.floor):.1%} or above the ceiling of"
        f" {_decimal(rule.ceiling):.1%}\n"
        + _table(header, rows, label_columns=2)
    )


def _separation_table(readings: Readings) -> str:
    """The pairs each way and the p against each Subject, then the verdict."""

    rule = readings.rule
    header = ["Against", f"{rule.big} alone", "it alone", "p"]
    rows = [
        [
            name,
            str(pairs.only_big),
            str(pairs.only_small),
            f"{float(pairs.p):.4g}",
        ]
        for name, pairs in readings.separation.items()
    ]
    verdict = "separated" if readings.separated else "not separated"
    gap = _NONE if readings.gap is None else f"{float(readings.gap):.1f}"

    return (
        f"Separation of {rule.big}: full-scope answers paired by task and"
        " twin, right for one alone; two-sided exact sign test\n"
        + _table(header, rows, label_columns=1)
        + f"{verdict} at alpha {rule.alpha:g}, needing every p below it;"
        f" gap {gap} points over their mean, beside gap {rule.gap:g}\n"
    )


def _order_table(readings: Readings) -> str:
    """The Subjects from the most accurate on pooled full-scope answers."""

    header = ["Subject", "accuracy"]
    rows = [
        [name, _accuracy(tally)] for name, tally in readings.by_accuracy.items()
    ]

    return (
        "Subjects by accuracy on both twins at full scope (no rule reads the"
        " order)\n" + _table(header, rows, label_columns=1)
    )
