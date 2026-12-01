from collections import defaultdict
from collections.abc import Mapping

from mbench.challenge.construction import Challenge, Hop, Selector, Slot
from mbench.challenge.cue import EVENT_FORMS, CueForm, DatedCue
from mbench.core.folds.graph import Pair
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Link
from mbench.packs.spec import Direction, LoadedPack
from tools.graph_viewer.export import (
    ChallengeRow,
    Export,
    Origin,
    Role,
    ScenarioFacts,
    say_as_of,
    viewer_export,
)

# A role's place in a node's list, so a node's roles keep one order.
ROLE_ORDER = tuple(Role)


def challenge_export(
    challenge: Challenge, pack: LoadedPack, facts: ScenarioFacts
) -> Export:
    """The viewer export of the challenge's history, with its roles."""

    export = viewer_export(challenge.merged_log, pack, facts)
    made_by = _made_by(challenge)
    roles = _roles(challenge, made_by)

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
    export["challenge"] = _challenge_row(challenge)

    return export


def _roles(
    challenge: Challenge, made_by: Mapping[NodeId, Slot | None]
) -> defaultdict[NodeId, set[Role]]:
    """Each node's roles, from the evaluation key and the decoys."""

    key = challenge.evaluation_key
    links = challenge.g_noisy.links()
    path = challenge.target_spec.selector.path
    roles: defaultdict[NodeId, set[Role]] = defaultdict(set)

    if key.named is not None:
        roles[key.named].add(Role.NAMED)
        roles[_path_end(links, key.named, path)].add(Role.HOLDER)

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


def _challenge_row(challenge: Challenge) -> ChallengeRow:
    """What the challenge asks, as plain text, and its oracle sessions."""

    spec = challenge.target_spec

    return {
        "selector": selector_text(spec.selector),
        "cue": None if spec.cue is None else cue_text(spec.cue),
        "oracle_sessions": list(challenge.evaluation_key.oracle_sessions),
    }


def selector_text(selector: Selector) -> str:
    """The anchor named, each hop, then the relation asked."""

    # An anchor part is never a date counted from its session, but a
    # DayOffset one would still be said, as days.
    anchor = " · ".join(
        f"{part} {say_as_of(value, None)}"
        for part, value in selector.anchor.values.items()
    )
    hops = "".join(
        f" {'→' if hop.direction is Direction.FORWARD else '←'} {hop.link}"
        for hop in selector.path
    )

    return f"{selector.anchor.type} ({anchor}){hops} · {selector.relation}"


def cue_text(cue: DatedCue) -> str:
    """The cue's form and what it says: the date given, or the event."""

    if cue.form in EVENT_FORMS:
        assert cue.event is not None, cue
        event = cue.event
        # An own event's entity is the one the selector names: "it".
        entity = "it" if event.entity is None else event.entity
        if event.relation is None:
            said = "created"
        elif event.value is None:
            said = f"{event.relation} changed"
        else:
            said = f"{event.relation} set to {say_as_of(event.value, None)}"
        return f"{cue.form}: {entity} {said}"

    if cue.form is CueForm.COARSE:
        return f"{cue.form}: {cue.date:%B %Y}"

    return f"{cue.form}: {cue.date.isoformat()}"
