from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

from mbench.challenge.construction import (
    Absence,
    Anchor,
    Challenge,
    FilterReason,
    Hop,
    PlacementRefusal,
    Selector,
    Slot,
)
from mbench.challenge.cue import EVENT_FORMS, CueForm, DatedCue
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.core.folds.graph import Pair
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Link
from mbench.core.regeneration_log import RegenerationLog
from mbench.core.values.rendering import say
from mbench.packs.spec import Direction, LoadedPack
from mbench.saved_task import Comparands
from mbench.startup import Benchmark
from mbench.task import TaskParameters
from mbench.task_builder import UnfilledTask, build_task, generate_backbone
from tools.graph_viewer.export import (
    AbsenceRow,
    CellRow,
    ChallengeRow,
    Export,
    Origin,
    Role,
    ScenarioFacts,
    viewer_export,
)
from tools.graph_viewer.timing import Step, Stopwatch

# A role's place in a node's list, so a node's roles keep one order.
ROLE_ORDER = tuple(Role)


@dataclass(frozen=True)
class TaskExport:
    """A built task's viewer export, and what a saved task is compared on."""

    export: Export
    comparands: Comparands


def task_export(
    benchmark: Benchmark,
    parameters: TaskParameters,
    stopwatch: Stopwatch,
    draws: int,
) -> TaskExport | UnfilledTask:
    """The task's export after up to that many draws, or the task unfilled."""

    # The viewer reaches challenge construction only through the task
    # builder, so its time is the build's less the backbones' within it.
    with stopwatch.step(Step.CHALLENGE, excluding=Step.BACKBONE):
        task = build_task(
            benchmark,
            parameters,
            # Nothing here reads the redraws, so their log is dropped.
            RegenerationLog(),
            stopwatch.timed(Step.BACKBONE, generate_backbone),
            draws=draws,
        )

    if isinstance(task, UnfilledTask):
        return task

    config = benchmark.config
    facts = ScenarioFacts(
        pack=config.pack,
        # The backbone the challenge is built on: a redraw's, after one.
        seed=task.draws[-1].generation.key.seed,
        num_sessions=parameters.key.num_sessions,
        levels=config.grid.num_sessions,
    )

    built = task.challenge

    return TaskExport(
        challenge_export(built, parameters.spec, benchmark.pack, facts),
        Comparands.of(task),
    )


def unfilled_text(task: UnfilledTask) -> str:
    """Why no backbone took the task: its refusals by reason, every draw's."""

    candidates = 0
    refusals: Counter[FilterReason] = Counter()
    placement: Counter[PlacementRefusal] = Counter()
    for draw in task.draws:
        candidates += draw.construction.candidates
        refusals.update(draw.construction.refusals)
        placement.update(draw.construction.placement_refusals)

    drawn = len(task.draws)

    return (
        f"unfilled after {drawn} backbone draw{'' if drawn == 1 else 's'}:"
        f" {candidates} candidates;"
        f" refused: {_counts(refusals, list(FilterReason))};"
        f" placement refused: {_counts(placement, list(PlacementRefusal))}"
    )


def _counts[R: Enum](counts: Counter[R], reasons: Iterable[R]) -> str:
    """Each reason counted, in its enumeration's order; (none) for none."""

    return (
        ", ".join(
            f"{reason} {counts[reason]}" for reason in reasons if counts[reason]
        )
        or "(none)"
    )


def challenge_export(
    challenge: Challenge,
    cell: ChallengeSpec,
    pack: LoadedPack,
    facts: ScenarioFacts,
) -> Export:
    """The viewer export of the challenge built for the cell, with its roles."""

    export = viewer_export(challenge.merged_log, pack, facts)
    made_by = _made_by(challenge)
    # Under absent no entity is named, so none holds the pair asked.
    named = challenge.evaluation_key.named
    holder = (
        None
        if named is None
        else _path_end(
            challenge.g_noisy.links(),
            named,
            challenge.target_spec.selector.path,
        )
    )
    roles = _roles(challenge, holder, made_by)

    nodes = [
        *(entity["id"] for entity in export["entities"]),
        *(value["id"] for value in export["values"]),
    ]
    export["roles"] = {
        node: {
            "roles": sorted(roles[NodeId(node)], key=ROLE_ORDER.index),
            "origin": (
                Origin.BASE if made_by[NodeId(node)] is None else Origin.DELTA
            ),
        }
        for node in nodes
    }
    export["challenge"] = _challenge_row(challenge, cell, holder)

    return export


def _roles(
    challenge: Challenge,
    holder: NodeId | None,
    made_by: Mapping[NodeId, Slot | None],
) -> defaultdict[NodeId, set[Role]]:
    """Each node's roles, from the evaluation key and the decoys."""

    key = challenge.evaluation_key
    links = challenge.g_noisy.links()
    path = challenge.target_spec.selector.path
    roles: defaultdict[NodeId, set[Role]] = defaultdict(set)

    if key.named is not None and holder is not None:
        roles[key.named].add(Role.NAMED)
        roles[holder].add(Role.HOLDER)

    # Under absent no entity is named: the one that was is scored as a lure,
    # and the entity it reaches is a lure's holder.
    if key.absence is not None:
        source = key.absence.source_lure
        roles[source].add(Role.LURE)
        end = _path_end(links, source, path)
        if end != source:
            roles[end].add(Role.PATH)

    for lookalike in key.lookalikes:
        roles[lookalike.entity].add(
            Role.LURE if lookalike.lure else Role.LOOKALIKE
        )
        # At hops 0 a lookalike's path ends on the lookalike itself.
        if lookalike.end is not None and lookalike.end != lookalike.entity:
            roles[lookalike.end].add(Role.PATH)

    decoy_slots = {
        injection.slot
        for injection in challenge.injection_log
        if injection.decoy is not None
    }
    for node, slot in made_by.items():
        if slot in decoy_slots:
            roles[node].add(Role.DECOY)

    return roles


def _made_by(challenge: Challenge) -> dict[NodeId, Slot | None]:
    """Per node, the slot of the record that made it; None for the base's."""

    # A node is made by the first record naming it, in merged-log order.
    # Every record of one command shares its origin, so an INIT's event and
    # its disclosures agree on which made the entity.
    made: dict[NodeId, Slot | None] = {}
    records = challenge.merged_log.records
    for record, origin in zip(records, challenge.origins, strict=True):
        named: tuple[NodeId, ...] = ()
        if isinstance(record, InitEvent):
            named = (record.new_id,)
        elif isinstance(record, Disclosure):
            # A link's disclosure makes an edge, not a value node.
            named = (
                (record.entity,)
                if isinstance(record.value, Link)
                else (record.entity, record.node_id)
            )

        for node in named:
            made.setdefault(node, origin.slot)

    return made


def _path_end(
    links: Mapping[Pair, NodeId], start: NodeId, path: tuple[Hop, ...]
) -> NodeId:
    """The one entity the path reaches from the start, in G_noisy."""

    # Every hop of a challenge's path is single-valued in G_noisy.
    entity = start
    for hop in path:
        if hop.direction is Direction.FORWARD:
            entity = links[(entity, hop.link)]
        else:
            (entity,) = (
                source
                for (source, link), target in links.items()
                if link == hop.link and target == entity
            )

    return entity


def _challenge_row(
    challenge: Challenge, cell: ChallengeSpec, holder: NodeId | None
) -> ChallengeRow:
    """What the challenge asks, as plain text, its answer and its sessions."""

    target = challenge.target_spec
    key = challenge.evaluation_key
    levels: CellRow = {
        "versions": cell.versions,
        "mode": cell.mode,
        "lures": cell.lures,
        "status": cell.status,
        "hops": cell.hops,
    }

    return {
        "cell": levels,
        "selector": selector_text(target.selector),
        "cue": None if target.cue is None else cue_text(target.cue),
        "oracle_sessions": list(key.oracle_sessions),
        "named": key.named,
        "holder": holder,
        "gold": (
            []
            if holder is None
            else _gold_nodes(challenge, (holder, target.selector.relation))
        ),
        "absence": (
            None
            if key.absence is None
            else _absence_row(key.absence, target.selector.anchor)
        ),
    }


def _gold_nodes(challenge: Challenge, pair: Pair) -> list[str]:
    """The gold value nodes on H's pair, in the order the fold made them."""

    key = challenge.evaluation_key
    chain = challenge.g_noisy.update_chain(pair)

    # A conflict's two end the chain, so the latest are both of them.
    if key.status is Status.CONFLICTING:
        latest = challenge.g_noisy.latest(pair)
        return [node.id for node in chain if node in latest]

    return [chain[key.version_asked - 1].id]


def _absence_row(absence: Absence, anchor: Anchor) -> AbsenceRow:
    """The source lure, and the false anchor the selector names in its place."""

    return {
        "source_lure": absence.source_lure,
        "false_anchor": anchor_text(anchor),
        "edited_part": absence.edit.part,
    }


def selector_text(selector: Selector) -> str:
    """The anchor named, each hop, then the relation asked."""

    hops = "".join(
        f" {'→' if hop.direction is Direction.FORWARD else '←'} {hop.link}"
        for hop in selector.path
    )

    return f"{entity_text(selector.anchor)}{hops} · {selector.relation}"


def entity_text(anchor: Anchor) -> str:
    """The entity an anchor names: its type, then each part and value."""

    return f"{anchor.type} ({anchor_text(anchor)})"


def anchor_text(anchor: Anchor) -> str:
    """Each part of the anchor and its value, as the dialogue says it."""

    # No anchor part is a day offset, which `say` refuses.
    return " · ".join(
        f"{part} {say(value)}" for part, value in anchor.values.items()
    )


def cue_text(cue: DatedCue) -> str:
    """The cue's form and what it says: the date given, or the event."""

    if cue.form in EVENT_FORMS:
        assert cue.event is not None, cue
        event = cue.event
        # An own event's entity is the one the selector names: "it".
        entity = "it" if event.entity is None else entity_text(event.entity)
        if event.relation is None:
            said = "created"
        elif event.value is None:
            said = f"{event.relation} changed"
        else:
            said = f"{event.relation} set to {say(event.value)}"
        return f"{cue.form}: {entity} {said}"

    if cue.form is CueForm.COARSE:
        return f"{cue.form}: {cue.date:%B %Y}"

    return f"{cue.form}: {cue.date.isoformat()}"
