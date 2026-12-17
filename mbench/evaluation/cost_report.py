from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from mbench.batch_directory import task_name
from mbench.core.llm_client.batch_transport import BatchStatus
from mbench.core.llm_client.client import Usage
from mbench.core.llm_client.recording import recorded_usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.exact_numbers import as_written, mean
from mbench.evaluation.pooled_runs import (
    BatchRun,
    PooledAnswer,
    PooledBatch,
    PooledRuns,
    RenderedTask,
)
from mbench.evaluation.text_tables import NONE, table_text
from mbench.evaluation.units import Unit, custom_id
from mbench.render_pass import cassette_label
from mbench.task import TaskPlace

# The config's prices are dollars per this many tokens.
_PRICED_PER = 1_000_000
# The share of the config's prices, which are sync prices, that a call on
# the batch path pays.
_BATCH_SHARE = Fraction(1, 2)
# The tasks a projection prices at each level: one task in each of the
# grid's 108 cells at a num_sessions level (3 versions, 2 modes, 3 lure
# counts, 3 statuses, 2 hop counts).
TASKS_PER_LEVEL = 108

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
class Basis:
    """What a Subject's cost under a condition is projected from."""

    # The tasks answered with usage, at every level measured.
    tasks: int
    # The mean input of the Subject's closed book calls: a prompt with no
    # history, which a projection's input starts from at every level.
    closed_book_input: Fraction | None
    # The context tokens summed over the tasks whose closed book reported
    # usage, divided by those tasks' sessions; zero for closed book.
    context_per_session: Fraction | None
    # Means per task, held at every level; the reasoning tokens are among
    # those out, and over the tasks that report them.
    output_tokens: Fraction | None
    reasoning_tokens: Fraction | None
    # The calls' dollars over what the config's prices make of their tokens,
    # so a projection priced from the config pays what the calls did: 1 where
    # every call was priced from the config.
    price_ratio: Fraction | None


@dataclass(frozen=True)
class BilledBatches:
    """A batch-path Subject's ended batches: what they were billed."""

    batches: int
    # The finished batches that reported a billed cost: how many, their
    # billed cost, and the cost of their calls' answers priced from the
    # config, which a batch's rows alone are.
    billed_batches: int
    billed: Fraction
    priced: Fraction
    # Of every batch, finished or not.
    not_billed: int
    # Those that ended unfinished, and their billed cost: spend with no
    # answers.
    unfinished: int
    unfinished_billed: Fraction

    @property
    def ratio(self) -> Fraction | None:
        """Billed over priced; None with no finished batch billed."""

        if not self.billed_batches:
            return None
        # Calls the config prices at nothing scale nothing; free stays so.
        if not self.priced:
            return Fraction(1) if not self.billed else None

        return self.billed / self.priced

    @property
    def scale(self) -> Fraction | None:
        """What the Subject's projection is scaled by: 1 with nothing billed."""

        return Fraction(1) if not self.billed_batches else self.ratio


@dataclass(frozen=True)
class CostReport:
    """What the pairs' runs' answers cost, and rendering their tasks did."""

    # The pairs the report reads, in the order given.
    pairs: tuple[BatchRun, ...]
    # The batches' levels, smallest first.
    levels: tuple[int, ...]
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
    # Over every level, in the order of `costs`.
    basis: Mapping[str, Mapping[Condition, Basis]]
    # The batch-path Subjects alone, in the config's order, pooled over the
    # pairs.
    billed: Mapping[str, BilledBatches]


def render_usages(
    recordings: Path, rendered: Iterable[RenderedTask]
) -> dict[RenderedTask, tuple[Usage, ...] | None]:
    """Each rendered task's render cassette's usages; None for no cassette."""

    # A batch given twice, with two runs, was still rendered once.
    return {
        task: recorded_usage(recordings, cassette_label(task.parameters))
        for task in dict.fromkeys(rendered)
    }


def cost_report(
    config: EvaluationConfig,
    read: PooledRuns,
    usages: Mapping[RenderedTask, Sequence[Usage] | None],
    ended: Sequence[PooledBatch],
) -> CostReport:
    """The tokens and dollars of the runs' answers, renders and batches."""

    names = [subject.name for subject in config.subjects]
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

    usages_by_level: defaultdict[int, list[Sequence[Usage]]] = defaultdict(list)
    no_cassette = []
    for task, task_usages in usages.items():
        if task_usages is None:
            no_cassette.append(NoCassette(task.batch, task.place))
            continue
        usages_by_level[task.place.cell.num_sessions].append(task_usages)
    render = {
        level: _render_cost(level, usages_by_level[level])
        for level in read.levels
    }

    return CostReport(
        pairs=read.pairs,
        levels=read.levels,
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
        basis={
            name: _bases(
                by_subject[name],
                {
                    (condition, level): groups[name, condition, level]
                    for condition in Condition
                    for level in read.levels
                },
            )
            for name in names
        },
        billed={
            subject.name: _billed_batches(subject, read.answers, ended)
            for subject in config.subjects
            if subject.path is CallPath.BATCH
        },
    )


def _billed_batches(
    subject: SubjectSettings,
    answers: Sequence[PooledAnswer],
    ended: Sequence[PooledBatch],
) -> BilledBatches:
    """The Subject's ended batches' billed cost, and their calls' priced."""

    own = [pooled for pooled in ended if pooled.batch.subject == subject.name]
    finished = [
        pooled for pooled in own if pooled.batch.ended is BatchStatus.FINISHED
    ]
    unfinished = [pooled for pooled in own if pooled not in finished]
    billed = [pooled for pooled in finished if pooled.batch.billed is not None]
    # Only the finished batches billed are priced, so the ratio sets like
    # against like. A custom id is matched within its pair; one held by two
    # billed batches, as a failed row submitted again is, is priced once.
    held = {
        (pooled.batch_at, custom)
        for pooled in billed
        for custom in pooled.batch.custom_ids
    }
    priced = sum(
        (
            _priced(
                subject,
                answer.record.response.usage.input_tokens,
                answer.record.response.usage.output_tokens,
            )
            for answer in answers
            if answer.subject == subject.name
            and (answer.batch_at, _custom_id_of(answer)) in held
        ),
        Fraction(0),
    )

    return BilledBatches(
        batches=len(own),
        billed_batches=len(billed),
        billed=_billed_sum(billed),
        priced=priced,
        not_billed=sum(pooled.batch.billed is None for pooled in own),
        unfinished=len(unfinished),
        unfinished_billed=_billed_sum(unfinished),
    )


def _custom_id_of(answer: PooledAnswer) -> str:
    """The id the answer's request went into a batch under."""

    return custom_id(
        Unit(answer.place, answer.subject), answer.record.condition
    )


def _billed_sum(batches: Sequence[PooledBatch]) -> Fraction:
    """The billed cost of the batches that reported one, summed."""

    return sum(
        (
            as_written(pooled.batch.billed.cost)
            for pooled in batches
            if pooled.batch.billed is not None
        ),
        Fraction(0),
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
    dollars = _priced(subject, usage.input_tokens, usage.output_tokens)

    return _Costed(usage, context, dollars, from_prices=True)


def _priced(
    subject: SubjectSettings,
    input_tokens: int | Fraction,
    output_tokens: int | Fraction,
) -> Fraction:
    """The tokens' dollars at the config's prices, halved on the batch path."""

    dollars = (
        input_tokens * as_written(subject.input_price)
        + output_tokens * as_written(subject.output_price)
    ) / _PRICED_PER
    if subject.path is CallPath.BATCH:
        dollars *= _BATCH_SHARE

    return dollars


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
        input_tokens=mean([costed.usage.input_tokens for costed in group]),
        output_tokens=mean([costed.usage.output_tokens for costed in group]),
        reasoning_tokens=mean(reasoning),
        reasoning_reported=len(reasoning),
        context_tokens=mean(contexts),
        dollars=mean([costed.dollars for costed in group]),
    )


def _bases(
    subject: SubjectSettings,
    groups: Mapping[tuple[Condition, int], Sequence[_Costed]],
) -> dict[Condition, Basis]:
    """A Subject's projection basis under each condition, from its calls."""

    closed_book_input = mean(
        [
            costed.usage.input_tokens
            for (condition, _), group in groups.items()
            if condition is Condition.CLOSED_BOOK
            for costed in group
        ]
    )

    return {
        condition: _basis(
            subject,
            closed_book_input,
            {
                level: group
                for (grouped, level), group in groups.items()
                if grouped is condition
            },
        )
        for condition in Condition
    }


def _basis(
    subject: SubjectSettings,
    closed_book_input: Fraction | None,
    by_level: Mapping[int, Sequence[_Costed]],
) -> Basis:
    """The projection basis of one condition's calls at each level."""

    calls = [costed for group in by_level.values() for costed in group]
    reasoning = [
        costed.usage.reasoning_tokens
        for costed in calls
        if costed.usage.reasoning_tokens is not None
    ]

    # Each task weighs by its sessions: the context is a total over the
    # sessions read, so its rate is too.
    contexts = [
        (level, costed.context_tokens)
        for level, group in by_level.items()
        for costed in group
        if costed.context_tokens is not None
    ]
    sessions = sum(level for level, _ in contexts)
    context_per_session = (
        Fraction(sum(context for _, context in contexts), sessions)
        if sessions
        else None
    )

    return Basis(
        tasks=len(calls),
        closed_book_input=closed_book_input,
        context_per_session=context_per_session,
        output_tokens=mean([costed.usage.output_tokens for costed in calls]),
        reasoning_tokens=mean(reasoning),
        price_ratio=_price_ratio(subject, calls),
    )


def _price_ratio(
    subject: SubjectSettings, calls: Sequence[_Costed]
) -> Fraction | None:
    """The calls' dollars over their tokens' at the config's prices."""

    if not calls:
        return None

    dollars = sum((costed.dollars for costed in calls), Fraction(0))
    priced = sum(
        (
            _priced(
                subject, costed.usage.input_tokens, costed.usage.output_tokens
            )
            for costed in calls
        ),
        Fraction(0),
    )
    # Tokens the config prices at nothing scale nothing; free calls stay so.
    if not priced:
        return Fraction(1) if not dollars else None

    return dollars / priced


def cost_text(report: CostReport) -> str:
    """The report's tables as plain text, each under its title."""

    return "\n".join(
        [
            _costs_table(report),
            _calls_table(report),
            _billed_table(report.billed),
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


def _billed_table(billed: Mapping[str, BilledBatches]) -> str:
    """Each batch-path Subject's billed cost against its calls' priced."""

    if not billed:
        return "Billed cost per batch-path Subject: none is on the batch path\n"

    header = [
        "Subject",
        "batches",
        "billed",
        "priced",
        "billed/priced",
        "not billed",
        "unfinished",
        "billed, no answers",
    ]
    rows = [
        [
            name,
            str(batches.batches),
            _dollars(batches.billed),
            _dollars(batches.priced),
            _ratio(batches.ratio),
            str(batches.not_billed),
            str(batches.unfinished),
            _dollars(batches.unfinished_billed),
        ]
        for name, batches in billed.items()
    ]

    return (
        "Billed cost per batch-path Subject, over the batches that ended in"
        " the runs: what the finished batches reporting a cost were billed,"
        " against their calls priced from the evaluation config (at half);"
        " the batches reporting no cost; and those that ended unfinished,"
        " with what they were billed for no answers. The projection scales"
        " the Subject by billed over priced\n"
        + table_text(header, rows, label_columns=1)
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


@dataclass(frozen=True)
class ProjectedCost:
    """What a task is projected to cost a Subject under a condition."""

    # Each None where its basis lacks a figure.
    input_tokens: Fraction | None
    dollars: Fraction | None


@dataclass(frozen=True)
class Projection:
    """The report's costs projected to levels, at TASKS_PER_LEVEL tasks each."""

    # Smallest first.
    levels: tuple[int, ...]
    # What it rests on: the report's pairs, their levels and its bases.
    pairs: tuple[BatchRun, ...]
    measured: tuple[int, ...]
    basis: Mapping[str, Mapping[Condition, Basis]]
    render_basis: RenderCost
    # In the basis's order, each with the levels.
    per_task: Mapping[str, Mapping[Condition, Mapping[int, ProjectedCost]]]
    # The dollars of each level's tasks, all five conditions; None where a
    # figure is missing.
    evaluation: Mapping[str, Mapping[int, Fraction | None]]
    render: Mapping[int, Fraction | None]

    def subject_total(self, name: str) -> Fraction | None:
        """The Subject's evaluation dollars over every level."""

        return _total(self.evaluation[name].values())

    def level_total(self, level: int) -> Fraction | None:
        """Every Subject's evaluation dollars at the level."""

        return _total(by_level[level] for by_level in self.evaluation.values())

    @property
    def total(self) -> Fraction | None:
        """The evaluation and the render dollars over every level."""

        return _total(
            [
                *(self.subject_total(name) for name in self.evaluation),
                *self.render.values(),
            ]
        )


def projection(
    config: EvaluationConfig, report: CostReport, levels: Iterable[int]
) -> Projection:
    """The report's costs projected to the levels, linear in the sessions."""

    chosen = tuple(sorted(set(levels)))
    by_subject = {subject.name: subject for subject in config.subjects}

    per_task = {
        name: {
            condition: {
                level: _projected(
                    by_subject[name], basis, level, _scale(report, name)
                )
                for level in chosen
            }
            for condition, basis in by_condition.items()
        }
        for name, by_condition in report.basis.items()
    }

    evaluation = {
        name: {
            level: _times(
                TASKS_PER_LEVEL,
                _total(cost[level].dollars for cost in by_condition.values()),
            )
            for level in chosen
        }
        for name, by_condition in per_task.items()
    }

    # Every session is rendered alike, so the render cost is a rate too.
    per_session = report.render_total.per_session
    render = {
        level: _times(level * TASKS_PER_LEVEL, per_session) for level in chosen
    }

    return Projection(
        levels=chosen,
        pairs=report.pairs,
        measured=report.levels,
        basis=report.basis,
        render_basis=report.render_total,
        per_task=per_task,
        evaluation=evaluation,
        render=render,
    )


def _scale(report: CostReport, name: str) -> Fraction | None:
    """What the Subject's projection is scaled by, beyond its price ratio."""

    # A sync Subject's calls report what they cost, so its ratio says it.
    billed = report.billed.get(name)

    return Fraction(1) if billed is None else billed.scale


def _projected(
    subject: SubjectSettings,
    basis: Basis,
    level: int,
    scale: Fraction | None,
) -> ProjectedCost:
    """A task's cost at the level: closed book's input plus the context's."""

    if basis.closed_book_input is None or basis.context_per_session is None:
        return ProjectedCost(None, None)

    input_tokens = basis.closed_book_input + basis.context_per_session * level
    if (
        basis.output_tokens is None
        or basis.price_ratio is None
        or scale is None
    ):
        return ProjectedCost(input_tokens, None)

    priced = _priced(subject, input_tokens, basis.output_tokens)

    return ProjectedCost(input_tokens, scale * basis.price_ratio * priced)


def _total(values: Iterable[Fraction | None]) -> Fraction | None:
    """The values' sum; None if any is."""

    total = Fraction(0)
    for value in values:
        if value is None:
            return None
        total += value

    return total


def _times(count: int, value: Fraction | None) -> Fraction | None:
    """The value count times over; None for None."""

    return None if value is None else count * value


def projection_text(
    projection: Projection, budget_left: Fraction | None
) -> str:
    """The projection's tables as plain text, and its total against a budget."""

    tables = [
        _basis_table(projection),
        _evaluation_table(projection),
        _levels_table(projection),
        _pairs_table(projection.pairs),
    ]
    if budget_left is not None:
        tables.append(_budget_text(projection, budget_left))

    return "\n".join(tables)


def _basis_table(projection: Projection) -> str:
    """Each Subject's projection basis under each condition."""

    header = [
        "Subject",
        "Condition",
        "tasks",
        "closed book input",
        "context per session",
        "output",
        "reasoning",
        "price ratio",
    ]
    rows = [
        [
            name,
            condition.value,
            str(basis.tasks),
            _tenths(basis.closed_book_input),
            _tenths(basis.context_per_session),
            _tenths(basis.output_tokens),
            _tenths(basis.reasoning_tokens),
            _ratio(basis.price_ratio),
        ]
        for name, by_condition in projection.basis.items()
        for condition, basis in by_condition.items()
    ]
    measured = ", ".join(str(level) for level in projection.measured)

    return (
        "Projection basis per Subject and condition, over the num_sessions"
        f" levels measured ({measured}) in the runs named below: input"
        " tokens taken as linear in num_sessions, closed book's input plus"
        " the context tokens per session; output and reasoning held at"
        " their means; the price ratio is the calls' dollars over their"
        " tokens' at the evaluation config's prices\n"
        + table_text(header, rows, label_columns=2)
    )


def _ratio(ratio: Fraction | None) -> str:
    """The ratio to a thousandth; a dash for None."""

    if ratio is None:
        return NONE

    return f"{float(ratio):.3f}"


def _evaluation_table(projection: Projection) -> str:
    """Each Subject's projected cost per task and per level, and in all."""

    header = [
        "Subject",
        "num_sessions",
        "input per task",
        "dollars per task",
        "dollars",
    ]
    rows = []
    for name, by_condition in projection.per_task.items():
        for level in projection.levels:
            costs = [by_level[level] for by_level in by_condition.values()]
            rows.append(
                [
                    name,
                    str(level),
                    _tenths(_total(cost.input_tokens for cost in costs)),
                    _dollars(_total(cost.dollars for cost in costs)),
                    _cents(projection.evaluation[name][level]),
                ]
            )
        rows.append(
            [name, "all", "", "", _cents(projection.subject_total(name))]
        )

    return (
        "Projected evaluation cost per Subject and num_sessions level, at"
        f" {TASKS_PER_LEVEL} tasks per level (a task is its five conditions'"
        " calls), priced at the evaluation config's prices (batch-path"
        " Subjects at half) times the price ratio, and a batch-path"
        " Subject's times its billed over priced\n"
        + table_text(header, rows, label_columns=1)
    )


def _levels_table(projection: Projection) -> str:
    """The projected evaluation and render cost per level, and their sum."""

    header = ["num_sessions", "tasks", "evaluation", "render", "total"]
    rows = [
        [
            str(level),
            str(TASKS_PER_LEVEL),
            _cents(projection.level_total(level)),
            _cents(projection.render[level]),
            _cents(
                _total(
                    [projection.level_total(level), projection.render[level]]
                )
            ),
        ]
        for level in projection.levels
    ]
    rows.append(
        [
            "all",
            str(TASKS_PER_LEVEL * len(projection.levels)),
            _cents(_total(map(projection.level_total, projection.levels))),
            _cents(_total(projection.render.values())),
            _cents(projection.total),
        ]
    )
    render = projection.render_basis

    return (
        "Projected cost per num_sessions level in dollars: the evaluation by"
        " every Subject, and the render at"
        f" {_dollars(render.per_session)} per session, measured over"
        f" {render.tasks} rendered tasks ({render.no_cost} of"
        f" {render.calls} calls reporting no cost, so adding no dollars)\n"
        + table_text(header, rows, label_columns=1)
    )


def _pairs_table(pairs: Sequence[BatchRun]) -> str:
    """The batches and runs the projection rests on."""

    header = ["Batch", "Run"]
    rows = [[str(pair.batch), str(pair.run)] for pair in pairs]

    return "The projection rests on these runs\n" + table_text(
        header, rows, label_columns=len(header)
    )


def _budget_text(projection: Projection, budget_left: Fraction) -> str:
    """The projected total against the budget left, and if over, by whom."""

    total = projection.total
    start = f"Budget left: {_cents(budget_left)} dollars."
    if total is None:
        return (
            f"{start} The projected total is unknown, as a figure above is"
            " missing, so it can't be compared with it.\n"
        )

    if total <= budget_left:
        return (
            f"{start} The projected total, {_cents(total)}, is within it"
            f" and leaves {_cents(budget_left - total)}.\n"
        )

    # A known total has every Subject's known; ties keep the config's order.
    shares = sorted(
        (
            (name, projection.subject_total(name) or Fraction(0))
            for name in projection.evaluation
        ),
        key=lambda share: share[1],
        reverse=True,
    )
    rows = [
        [name, _cents(dollars), _percent(dollars, total)]
        for name, dollars in shares
    ]
    render = _total(projection.render.values()) or Fraction(0)
    rows.append(["(render)", _cents(render), _percent(render, total)])

    return (
        f"{start} The projected total, {_cents(total)}, is over it by"
        f" {_cents(total - budget_left)}. The Subjects' shares of the total,"
        " largest first, and the render's:\n"
        + table_text(["Subject", "dollars", "share"], rows, label_columns=1)
    )


def _cents(dollars: Fraction | None) -> str:
    """The dollars to a cent; a dash for None."""

    if dollars is None:
        return NONE

    return f"{float(dollars):,.2f}"


def _percent(part: Fraction, whole: Fraction) -> str:
    """The part as a percentage of the whole, to a tenth."""

    return f"{float(part / whole):.1%}"
