from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

from mbench.core.records.log import AcceptedCommand, Log
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class StepGroup:
    """One step group's run in a log, or a command no intent produced."""

    session: int
    # The sequence number in the session of the group's last record.
    last: int
    # The intent and the number of the group's first step, the step a group
    # is known by; None for a command no intent produced.
    known_by: tuple[str, int] | None


@dataclass(frozen=True)
class RecordSeqs:
    """Where a command's records sit: their session, first and last seq."""

    session: int
    # Sequence numbers count a session's records from 0, in log order.
    first: int
    last: int


class _GroupKey(NamedTuple):
    """Which run of which step group an intent's command is part of."""

    session: int
    instance: int
    # The intent and the number of the group's first step.
    known_by: tuple[str, int]


def record_seqs(log: Log) -> tuple[RecordSeqs | None, ...]:
    """Per accepted command, in order, where its records sit; None if none."""

    seqs: list[RecordSeqs | None] = []
    # Per session, the records counted so far.
    counted: Counter[int] = Counter()

    for accepted in log.accepted:
        if not accepted.records:
            seqs.append(None)
            continue

        session = accepted.records[0].session
        first = counted[session]
        counted[session] += len(accepted.records)
        seqs.append(RecordSeqs(session, first, counted[session] - 1))

    return tuple(seqs)


def step_groups(log: Log, pack: LoadedPack) -> tuple[StepGroup, ...]:
    """The log's step groups in order, each one run of its commands."""

    groups: list[StepGroup] = []
    previous: _GroupKey | None = None

    for accepted, seqs in zip(log.accepted, record_seqs(log), strict=True):
        # A command with no record leaves no place to insert around, but
        # still ends the group before it.
        if seqs is None:
            previous = None
            continue

        key = _group_key(accepted, seqs.session, pack)

        # Consecutive commands of one intent instance in one step group
        # merge, whatever their step numbers; a command with no intent step
        # never merges.
        if key is not None and key == previous:
            groups[-1] = StepGroup(seqs.session, seqs.last, key.known_by)
        else:
            known_by = None if key is None else key.known_by
            groups.append(StepGroup(seqs.session, seqs.last, known_by))
        previous = key

    return tuple(groups)


def boundaries(log: Log, pack: LoadedPack) -> Mapping[int, tuple[int, ...]]:
    """Per session, the sequence numbers a new record may follow; -1 first."""

    # The start of every session is one, a session with no record included.
    after: dict[int, list[int]] = {session: [-1] for session in log.sessions}

    for group in step_groups(log, pack):
        after.setdefault(group.session, [-1]).append(group.last)

    return {session: tuple(after[session]) for session in sorted(after)}


def _group_key(
    accepted: AcceptedCommand, session: int, pack: LoadedPack
) -> _GroupKey | None:
    """The step group run the command is part of; None if it is one alone."""

    intent_step = accepted.intent_step
    if intent_step is None:
        return None

    intent = pack.intents[intent_step.intent]
    first = intent.first_step(intent.group_of(intent_step.step))

    return _GroupKey(session, intent_step.instance, (intent.name, first))
