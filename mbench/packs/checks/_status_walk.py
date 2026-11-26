from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass

from mbench.core.records.frozen import freeze_fields
from mbench.core.values.protocol import ValueClass
from mbench.packs.checks._intents import role_types
from mbench.packs.checks._steps import step_choices
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import (
    DisclosureStep,
    Each,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    OneOf,
    Step,
    Where,
)
from mbench.packs.resolved import ResolvedPack
from mbench.packs.spec import (
    Gate,
    InitAction,
    MutateAction,
)

# Per type a role's entity may be of, the statuses it may hold; None for a
# type with no status.
type _HeldStatuses = Mapping[str, frozenset[ValueClass] | None]


# A status move the walk makes on a type: (type, from, to).
type _StatusEdge = tuple[str, ValueClass, ValueClass]


@dataclass(frozen=True)
class _Walked:
    """How far the status walk of an intent got, and what it saw on the way."""

    # Per role bound so far, the statuses its entity may hold; a role not
    # yet created is absent, and steps over it are skipped.
    held: Mapping[str, _HeldStatuses]
    edges: frozenset[_StatusEdge] = frozenset()
    # Each (type, entry status) an INIT step the walk got through starts at.
    entries: frozenset[tuple[str, ValueClass]] = frozenset()

    def __post_init__(self) -> None:
        """Hold the statuses read-only."""

        freeze_fields(self)

    def __or__(self, other: "_Walked") -> "_Walked":
        """Where either walk may have left each role: their statuses joined."""

        # A role one alternative creates and another doesn't is taken as
        # created, so a later step over it is judged as after the one that
        # made it; after the other, the step is skipped.
        held = dict(self.held)
        for role, statuses in other.held.items():
            mine = held.get(role, {})
            held[role] = {
                entity_type: _joined(mine.get(entity_type, frozenset()), theirs)
                for entity_type, theirs in statuses.items()
            } | {
                entity_type: ours
                for entity_type, ours in mine.items()
                if entity_type not in statuses
            }

        return _Walked(
            held,
            self.edges | other.edges,
            self.entries | other.entries,
        )


def _joined(
    one: frozenset[ValueClass] | None, other: frozenset[ValueClass] | None
) -> frozenset[ValueClass] | None:
    """Either set of statuses, None if either type holds none."""

    return None if one is None or other is None else one | other


@dataclass(frozen=True)
class _StatusWalk:
    """The status walk of one intent: where it ended, and its dead step."""

    walked: _Walked
    # Where the first `one_of` no alternative gets through sits, if any.
    dead: tuple[str, ...] | None


def _status_walks(resolved: ResolvedPack) -> Iterator[_StatusWalk]:
    """The status walk of each intent, in order."""

    for intent in resolved.pack.intents:
        yield _status_walk(intent, resolved)


def _status_walk(intent: Intent, resolved: ResolvedPack) -> _StatusWalk:
    """Walk the intent's steps in order, until one no choice gets through."""

    walked = _Walked(_bound_statuses(intent, resolved))

    for number, step in enumerate(intent.steps):
        choices = step_choices(step)
        # A `one_of` with no alternative is the `one_of` check's to report.
        if not choices:
            continue

        through = [
            after
            for steps in choices
            if (after := _walk_steps(steps, walked, resolved)) is not None
        ]
        if not through:
            # A dead step alone is no `one_of` to report; the catalogue
            # report shows the intent never legal.
            dead = (intent.name, f"step {number}")
            return _StatusWalk(
                walked, dead if isinstance(step, OneOf) else None
            )

        walked = through[0]
        for after in through[1:]:
            walked |= after

    return _StatusWalk(walked, None)


def _bound_statuses(
    intent: Intent, resolved: ResolvedPack
) -> dict[str, _HeldStatuses]:
    """Per role bound at the start, the statuses its filter lets it hold."""

    resolved_intent = resolved.intents[intent.name]
    held: dict[str, _HeldStatuses] = {}

    for name, types in role_types(resolved_intent, resolved.blocks).items():
        role = intent.roles.get(name)
        if not isinstance(role, Existing | Each):
            continue

        held[name] = {
            entity_type: _filtered_statuses(role.where, entity_type, resolved)
            for entity_type in types
        }

    return held


def _filtered_statuses(
    where: Where | None, entity_type: str, resolved: ResolvedPack
) -> frozenset[ValueClass] | None:
    """The statuses of the type the filter passes, None if it has none."""

    status = resolved.blocks[entity_type].status
    if status is None:
        return None

    statuses = resolved.statuses[entity_type]
    if where is None:
        return statuses

    allowed = where.values.get(status, statuses)
    if where.live:
        allowed -= resolved.terminal[entity_type]

    return allowed


def _walk_steps(
    steps: Iterable[Step], walked: _Walked, resolved: ResolvedPack
) -> _Walked | None:
    """Where walking the steps in order leaves each role, None if stuck."""

    for step in steps:
        after = _walk_step(step, walked, resolved)
        if after is None:
            return None
        walked = after

    return walked


def _walk_step(
    step: Step, walked: _Walked, resolved: ResolvedPack
) -> _Walked | None:
    """Where the step leaves each role, None if a status gate can't pass."""

    # A READ moves no status and has no gate.
    if isinstance(step, DisclosureStep):
        return walked

    held = dict(walked.held)
    edges, entries = set(walked.edges), set(walked.entries)

    # A step of the wrong kind is the step fit check's to report, and one
    # over a role not yet created is skipped.
    match step, resolved.action_types[step.action_type]:
        case MutateStep(), MutateAction() as action if step.referent in held:
            # The entity the step acts on is of the ActionType's type, so
            # only its statuses are gated; a role of no other type fits.
            entity_type = action.referent_type
            of_type = {
                held_type: statuses
                for held_type, statuses in held[step.referent].items()
                if held_type == entity_type
            }
            narrowed = _gated(of_type, action.gate, resolved)
            if narrowed is None:
                return None

            status = resolved.blocks[entity_type].status
            if action.fixes is None or action.relation != status:
                held[step.referent] = narrowed
            else:
                held[step.referent] = {entity_type: frozenset({action.fixes})}
                edges |= {
                    (entity_type, before, action.fixes)
                    for before in narrowed.get(entity_type) or ()
                }

        case InitStep(), InitAction() as action:
            for link, role in step.linked_roles.items():
                if role not in held or link not in action.links:
                    continue
                narrowed = _gated(held[role], action.links[link], resolved)
                if narrowed is None:
                    return None
                held[role] = narrowed

            entity_type = action.referent_type
            status = resolved.blocks[entity_type].status
            entry = None if status is None else action.fixes.get(status)
            held[step.creates] = {
                entity_type: None if entry is None else frozenset({entry})
            }
            if entry is not None:
                entries.add((entity_type, entry))

    return _Walked(held, frozenset(edges), frozenset(entries))


def _gated(
    held: _HeldStatuses, gate: Gate, resolved: ResolvedPack
) -> _HeldStatuses | None:
    """The statuses left once the gate's status condition passes, if it can."""

    narrowed = {
        entity_type: _admitted(
            statuses, gate, resolved.blocks[entity_type].status
        )
        for entity_type, statuses in held.items()
    }

    if held and not any(
        statuses is None or statuses for statuses in narrowed.values()
    ):
        return None

    return narrowed


def _admitted(
    statuses: frozenset[ValueClass] | None, gate: Gate, status: str | None
) -> frozenset[ValueClass] | None:
    """The statuses the gate admits, all of them if it names no status."""

    # Gates on values other than the status are taken to pass.
    if statuses is None or status is None or status not in gate:
        return statuses

    return statuses & gate[status]


def dead_one_of_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each `one_of` no alternative of which the status walk gets through."""

    for walk in _status_walks(resolved):
        if walk.dead is not None:
            yield Failure(Check.ONE_OF_HAS_A_WALKABLE_ALTERNATIVE, walk.dead)


def stuck_status_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each status the walk reaches from an entry with no way to a terminal."""

    walks = [walk.walked for walk in _status_walks(resolved)]
    edges = {edge for walked in walks for edge in walked.edges}
    entries = {entry for walked in walks for entry in walked.entries}

    for block in resolved.pack.types:
        moves = {
            (before, after)
            for entity_type, before, after in edges
            if entity_type == block.name
        }
        starts = {
            status
            for entity_type, status in entries
            if entity_type == block.name
        }
        terminal = resolved.terminal[block.name]

        reached = _reachable(starts, moves)
        stuck = {
            status
            for status in reached
            if not _reachable({status}, moves) & terminal
        }
        for status in sorted(stuck, key=str):
            yield Failure(
                Check.STATUS_REACHES_TERMINAL, (block.name, str(status))
            )


def _reachable(
    starts: Set[ValueClass], moves: Set[tuple[ValueClass, ValueClass]]
) -> frozenset[ValueClass]:
    """The statuses the moves lead to from the starts, the starts included."""

    reached = set(starts)
    frontier = list(starts)

    while frontier:
        status = frontier.pop()
        for before, after in moves:
            if before == status and after not in reached:
                reached.add(after)
                frontier.append(after)

    return frozenset(reached)
