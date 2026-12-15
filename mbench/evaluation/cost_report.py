from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from mbench.core.llm_client.client import Usage
from mbench.core.llm_client.recording import recorded_usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.round_report import (
    NONE,
    BatchRun,
    PooledAnswer,
    as_written,
    read_pairs,
    table_text,
    task_name,
)
from mbench.render_pass import cassette_label
from mbench.task import TaskPlace

# The config's prices are dollars per this many tokens.
_PRICED_PER = 1_000_000
# The share of the config's prices, which are sync prices, that a call on
# the batch path pays.
_BATCH_SHARE = Fraction(1, 2)

# A task as one Subject answered it: its batch among the pairs, its place
# and the Subject.
type _Task = tuple[int, TaskPlace, str]


@dataclass(frozen=True)
class LevelCost:
    """What a task cost a Subject under a condition at one level, on average."""

    # How many tasks the means are over: those whose call reported usage.
    tasks: int
    # Each a mean per task; None with no tasks.
    input_tokens: Fraction | None
    output_tokens: Fraction | None
    # Over the tasks whose call reports them alone, as an unknown count is
    # no zero; None where none does.
    reasoning_tokens: Fraction | None
    reasoning_reported: int
    # The input beyond closed book's on the same task: what the history
    # added to the prompt. Over the tasks whose closed book reported usage.
    context_tokens: Fraction | None
    dollars: Fraction | None


@dataclass(frozen=True)
class Calls:
    """How a Subject's calls were costed."""

    calls: int
    # Reported no cost, so priced from the config.
    priced: int
    # Reported no usage at all, so left out of every mean.
    no_usage: int


@dataclass(frozen=True)
class RenderCost:
    """What rendering some tasks cost, summed over their render cassettes."""

    tasks: int
    sessions: int
    calls: int
    # Reported no cost, so in no dollars: no config prices the renderer.
    no_cost: int
    dollars: Fraction

    @property
    def per_session(self) -> Fraction | None:
        """The dollars per session rendered; None with no sessions."""

        return None if not self.sessions else self.dollars / self.sessions

    @property
    def per_task(self) -> Fraction | None:
        """The dollars per task rendered; None with no tasks."""

        return None if not self.tasks else self.dollars / self.tasks

    @property
    def sessions_per_task(self) -> Fraction | None:
        """The sessions a task rendered has, on average; None with no tasks."""

        return None if not self.tasks else Fraction(self.sessions, self.tasks)


@dataclass(frozen=True)
class NoCassette:
    """A rendered task the recording store holds no render cassette of."""

    batch: Path
    place: TaskPlace


@dataclass(frozen=True)
class CostReport:
    """What the pairs' runs' answers cost, and rendering their tasks did."""

    # The Subjects in the config's order, each with the conditions in theirs
    # and those with the batches' levels, smallest first.
    costs: Mapping[str, Mapping[Condition, Mapping[int, LevelCost]]]
    # In the config's order.
    calls: Mapping[str, Calls]
    # The batches' levels, smallest first, over the rendered tasks with a
    # cassette; the total over every level.
    render: Mapping[int, RenderCost]
    render_total: RenderCost
    # In the pairs' order, then batch order.
    no_cassette: tuple[NoCassette, ...]


def cost_report(
    config: EvaluationConfig, pairs: Sequence[BatchRun], recordings: Path
) -> CostReport:
    """The tokens and dollars of the pairs' runs' answers and renders."""

    names = [subject.name for subject in config.subjects]
    read = read_pairs(config, pairs)

    by_subject = {subject.name: subject for subject in config.subjects}
    closed_book = {
        _task_of(answer): answer.record.response.usage.input_tokens
        for answer in read.answers
        if answer.record.condition is Condition.CLOSED_BOOK
        and _reports_usage(answer.record.response.usage)
    }
    groups: defaultdict[tuple[str, Condition, int], list[_Costed]] = (
        defaultdict(list)
    )
    calls: Counter[str] = Counter()
    priced: Counter[str] = Counter()
    no_usage: Counter[str] = Counter()
    for answer in read.answers:
        calls[answer.subject] += 1
        if not _reports_usage(answer.record.response.usage):
            no_usage[answer.subject] += 1
            continue
        costed = _costed(by_subject[answer.subject], answer, closed_book)
        level = answer.place.cell.num_sessions
        groups[answer.subject, answer.record.condition, level].append(costed)
        priced[answer.subject] += costed.from_prices

    usages_by_level: defaultdict[int, list[tuple[Usage, ...]]] = defaultdict(
        list
    )
    no_cassette = []
    # A batch given twice, with two runs, was still rendered once.
    for task in dict.fromkeys(read.rendered):
        usages = recorded_usage(recordings, cassette_label(task.parameters))
        if usages is None:
            no_cassette.append(NoCassette(task.batch, task.place))
            continue
        usages_by_level[task.place.cell.num_sessions].append(usages)
    render = {
        level: _render_cost(level, usages_by_level[level])
        for level in read.levels
    }

    return CostReport(
        costs={
            name: {
                condition: {
                    level: _level_cost(groups[name, condition, level])
                    for level in read.levels
                }
                for condition in Condition
            }
            for name in names
        },
        calls={
            name: Calls(calls[name], priced[name], no_usage[name])
            for name in names
        },
        render=render,
        render_total=_summed(list(render.values())),
        no_cassette=tuple(no_cassette),
    )


def _render_cost(level: int, tasks: Sequence[Sequence[Usage]]) -> RenderCost:
    """What rendering the tasks of that level cost, by their cassettes."""

    calls = [usage for task in tasks for usage in task]

    return RenderCost(
        tasks=len(tasks),
        sessions=level * len(tasks),
        calls=len(calls),
        no_cost=sum(usage.cost is None for usage in calls),
        dollars=sum(
            (
                as_written(usage.cost)
                for usage in calls
                if usage.cost is not None
            ),
            Fraction(0),
        ),
    )


def _summed(costs: Sequence[RenderCost]) -> RenderCost:
    """The render costs added together."""

    return RenderCost(
        tasks=sum(cost.tasks for cost in costs),
        sessions=sum(cost.sessions for cost in costs),
        calls=sum(cost.calls for cost in costs),
        no_cost=sum(cost.no_cost for cost in costs),
        dollars=sum((cost.dollars for cost in costs), Fraction(0)),
    )


def _reports_usage(usage: Usage) -> bool:
    """Whether the call reported its usage, rather than nothing at all."""

    # A response without usage is read as nothing used, yet every request
    # sends a prompt, so no reported call has no input tokens.
    return usage.input_tokens > 0 or usage.cost is not None


@dataclass(frozen=True)
class _Costed:
    """One answer's call: its usage, the context it read, and its dollars."""

    usage: Usage
    # None where the task's closed book reported no usage.
    context_tokens: int | None
    dollars: Fraction
    # Whether the dollars come from the config's prices.
    from_prices: bool


def _task_of(answer: PooledAnswer) -> _Task:
    """The task and Subject the answer is one of five for."""

    return (answer.batch_at, answer.place, answer.subject)


def _costed(
    subject: SubjectSettings,
    answer: PooledAnswer,
    closed_book: Mapping[_Task, int],
) -> _Costed:
    """The answer's call with what it cost and the context it read."""

    usage = answer.record.response.usage
    closed = closed_book.get(_task_of(answer))
    context = None if closed is None else usage.input_tokens - closed

    if usage.cost is not None:
        return _Costed(
            usage, context, as_written(usage.cost), from_prices=False
        )

    # A batch answer reports no cost, yet it is not free: its tokens are
    # priced as the config states. The reasoning tokens are among those out,
    # and the cached input ones among those in, as the config has no price
    # for them.
    dollars = (
        usage.input_tokens * as_written(subject.input_price)
        + usage.output_tokens * as_written(subject.output_price)
    ) / _PRICED_PER
    if subject.path is CallPath.BATCH:
        dollars *= _BATCH_SHARE

    return _Costed(usage, context, dollars, from_prices=True)


def _level_cost(group: Sequence[_Costed]) -> LevelCost:
    """The means per task over one Subject's calls at a condition and level."""

    reasoning = [
        costed.usage.reasoning_tokens
        for costed in group
        if costed.usage.reasoning_tokens is not None
    ]

    contexts = [
        costed.context_tokens
        for costed in group
        if costed.context_tokens is not None
    ]

    return LevelCost(
        tasks=len(group),
        input_tokens=_mean([costed.usage.input_tokens for costed in group]),
        output_tokens=_mean([costed.usage.output_tokens for costed in group]),
        reasoning_tokens=_mean(reasoning),
        reasoning_reported=len(reasoning),
        context_tokens=_mean(contexts),
        dollars=_mean([costed.dollars for costed in group]),
    )


def _mean(values: Sequence[int | Fraction]) -> Fraction | None:
    """The values' mean; None for none."""

    if not values:
        return None

    return Fraction(sum(values), len(values))


def cost_text(report: CostReport) -> str:
    """The report's tables as plain text, each under its title."""

    return "\n".join(
        [
            _costs_table(report),
            _calls_table(report),
            _render_table(report),
            _no_cassette_table(report.no_cassette),
        ]
    )


def _costs_table(report: CostReport) -> str:
    """Each Subject's means per task under each condition at each level."""

    header = [
        "Subject",
        "Condition",
        "num_sessions",
        "tasks",
        "input",
        "output",
        "reasoning",
        "context",
        "dollars",
    ]
    rows = [
        [
            name,
            condition.value,
            str(level),
            str(cost.tasks),
            _tenths(cost.input_tokens),
            _tenths(cost.output_tokens),
            _reasoning(cost),
            _tenths(cost.context_tokens),
            _dollars(cost.dollars),
        ]
        for name, by_condition in report.costs.items()
        for condition, by_level in by_condition.items()
        for level, cost in by_level.items()
    ]

    return (
        "Cost per task per Subject, condition and num_sessions level"
        " (means over the tasks answered with usage; tokens and dollars;"
        " reasoning over the tasks reporting it, of all, where some don't)\n"
        + table_text(header, rows, label_columns=2)
    )


def _tenths(mean: Fraction | None) -> str:
    """The mean to a tenth; a dash for None."""

    if mean is None:
        return NONE

    return f"{float(mean):,.1f}"


def _reasoning(cost: LevelCost) -> str:
    """The mean reasoning tokens, and how many tasks report them if not all."""

    mean = _tenths(cost.reasoning_tokens)
    if 0 < cost.reasoning_reported < cost.tasks:
        return f"{mean} ({cost.reasoning_reported}/{cost.tasks})"

    return mean


def _dollars(mean: Fraction | None) -> str:
    """The mean in dollars to a millionth; a dash for None."""

    if mean is None:
        return NONE

    return f"{float(mean):.6f}"


def _calls_table(report: CostReport) -> str:
    """Each Subject's calls priced from the config or with no usage, of all."""

    header = ["Subject", "calls", "priced", "no usage"]
    rows = [
        [name, str(calls.calls), str(calls.priced), str(calls.no_usage)]
        for name, calls in report.calls.items()
    ]

    return (
        "Calls per Subject: priced from the evaluation config for reporting"
        " no cost (batch-path Subjects at half), and left out of the means"
        " for reporting no usage\n" + table_text(header, rows, label_columns=1)
    )


def _render_table(report: CostReport) -> str:
    """The render cost per session at each level and over all of them."""

    header = [
        "num_sessions",
        "tasks",
        "sessions per task",
        "calls",
        "no cost",
        "dollars per task",
        "dollars per session",
    ]
    rows = [
        _render_row(str(level), cost) for level, cost in report.render.items()
    ]
    rows.append(_render_row("all", report.render_total))

    total = report.render_total.tasks
    rendered = total + len(report.no_cassette)

    return (
        "Render cost per num_sessions level, from the render cassettes of the"
        f" batches' rendered tasks ({total} of {rendered}; those with none"
        " named below; a call reporting no cost adds no dollars)\n"
        + table_text(header, rows, label_columns=1)
    )


def _render_row(level: str, cost: RenderCost) -> list[str]:
    """The render cost's row: the level, the counts, and the means."""

    return [
        level,
        str(cost.tasks),
        _tenths(cost.sessions_per_task),
        str(cost.calls),
        str(cost.no_cost),
        _dollars(cost.per_task),
        _dollars(cost.per_session),
    ]


def _no_cassette_table(tasks: Sequence[NoCassette]) -> str:
    """The rendered tasks the store holds no render cassette of."""

    if not tasks:
        return "Rendered tasks with no render cassette: none\n"

    header = ["Batch", "Task"]
    rows = [[str(task.batch), task_name(task.place)] for task in tasks]

    return (
        "Rendered tasks with no render cassette, left out of the render cost\n"
        + table_text(header, rows, label_columns=len(header))
    )
