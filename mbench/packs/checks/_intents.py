from collections import Counter
from collections.abc import Iterator, Mapping, Set
from itertools import product

from mbench.core.dates import eta_can_be_met
from mbench.core.values.day_offset import DayOffset
from mbench.packs.checks._names import (
    blocks_by_role,
    read_relation,
    value_failures,
)
from mbench.packs.checks._steps import (
    alternative_steps,
    placed_steps,
    step_choices,
)
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import (
    ANY,
    Each,
    Existing,
    InitStep,
    MutateStep,
    OneOf,
    Step,
    TypeBlock,
)
from mbench.packs.resolved import (
    ResolvedIntent,
    ResolvedPack,
    declares_window,
)
from mbench.packs.spec import (
    ActionType,
    InitAction,
    MutateAction,
    SourceKind,
    owners_speakers,
)


def window_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each step whose window is malformed, or sits inside an alternative."""

    for resolved_intent in resolved.intents.values():
        intent = resolved_intent.intent
        for number, step in enumerate(intent.steps):
            where = (intent.name, f"step {number}")
            if number in resolved_intent.malformed:
                yield Failure(Check.WINDOW_WELL_FORMED, where)

            for place, inner in alternative_steps(step):
                if declares_window(inner):
                    yield Failure(Check.WINDOW_WELL_FORMED, (*where, *place))


def one_of_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each `one_of` with no alternative, and each empty or unweighted one."""

    for intent in resolved.pack.intents:
        for number, step in enumerate(intent.steps):
            if not isinstance(step, OneOf):
                continue

            where = (intent.name, f"step {number}")
            if not step.alternatives:
                yield Failure(Check.ONE_OF_WELL_FORMED, where)

            for index, alternative in enumerate(step.alternatives):
                if not alternative.steps or alternative.weight < 1:
                    yield Failure(
                        Check.ONE_OF_WELL_FORMED,
                        (*where, f"alternative {index}"),
                    )


def created_before_use_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each use of a created role that no earlier step may have created."""

    for intent in resolved.pack.intents:
        created = set(intent.created())
        # The created roles that may hold an entity by the current step.
        made: set[str] = set()

        for number, step in enumerate(intent.steps):
            where = (intent.name, f"step {number}")
            if not isinstance(step, OneOf):
                yield from _unmade_uses(where, step, created, made)
                continue

            # Only one alternative runs, so each starts from what came
            # before, and a later step may use what any of them made.
            made_by_any: set[str] = set()
            for index, alternative in enumerate(step.alternatives):
                inside = set(made)
                for inner_number, inner in enumerate(alternative.steps):
                    place = (
                        *where,
                        f"alternative {index}",
                        f"step {inner_number}",
                    )
                    yield from _unmade_uses(place, inner, created, inside)
                made_by_any |= inside
            made |= made_by_any


def _unmade_uses(
    where: tuple[str, ...], step: Step, created: Set[str], made: set[str]
) -> Iterator[Failure]:
    """Each created role the step uses before it is made; adds what it makes."""

    for role in dict.fromkeys(step.uses):
        if role in created and role not in made:
            yield Failure(Check.CREATED_BEFORE_USE, (*where, role))

    if isinstance(step, InitStep):
        made.add(step.creates)


def eta_read_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each ETA reading a relation not a `DayOffset`, or of no role."""

    for resolved_intent in resolved.intents.values():
        intent = resolved_intent.intent
        role_blocks = blocks_by_role(
            resolved_intent.role_types, resolved.blocks
        )
        for number, step in enumerate(intent.steps):
            relation = read_relation(step)
            if relation is None:
                continue

            # A `one_of`'s alternatives may act on different roles.
            acted_on = None if isinstance(step, OneOf) else step.acts_on
            if acted_on is None:
                yield Failure(
                    Check.ETA_READS_A_DAY_OFFSET,
                    (intent.name, f"step {number}", relation),
                )
                continue

            # A role of any type reads the relation wherever a type has it.
            # A created role whose step is no INIT has no type here, which
            # the step fit check reports.
            classes = (
                block.relations[relation].cls
                for block in role_blocks.get(acted_on, ())
                if relation in block.relations
            )
            if not all(issubclass(cls, DayOffset) for cls in classes):
                yield Failure(
                    Check.ETA_READS_A_DAY_OFFSET,
                    (intent.name, f"step {number}", relation),
                )


def date_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each windowed step whose ETA its own window can't meet."""

    for resolved_intent in resolved.intents.values():
        windows, etas = resolved_intent.windows, resolved_intent.etas
        # A malformed window has none, so its step is skipped; the window
        # check reports it.
        for number, (window, eta) in enumerate(zip(windows, etas, strict=True)):
            if window is None or eta is None:
                continue

            # An ETA ties a step only to the step before it, and the
            # sessions between two steps only to each other, so an intent's
            # dates can be met iff each step's can, judged alone from the
            # session before it, where generation may have to place it.
            if not eta_can_be_met(eta, previous=1, session=window.placed(1)):
                yield Failure(
                    Check.DATES_CAN_BE_MET,
                    (resolved_intent.intent.name, f"step {number}"),
                )


def each_type_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each `Each` role left open to any type."""

    for intent in resolved.pack.intents:
        for name, role in intent.roles.items():
            if isinstance(role, Each) and role.entity_type is ANY:
                yield Failure(Check.EACH_ROLE_HAS_A_TYPE, (intent.name, name))


def endpoint_filter_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each checked link of an INIT step whose role's filter can't be named."""

    for intent in resolved.pack.intents:
        for where, step in placed_steps(intent):
            if (
                not isinstance(step, InitStep)
                or step.action_type not in resolved.inits
            ):
                continue

            for link, role_name in step.checked_links.items():
                role = intent.roles.get(role_name)
                if role is None:
                    continue
                # One command per entity names no binding to judge `of` by.
                if isinstance(role, Each) or (
                    role.where is not None and role.where.of is not None
                ):
                    yield Failure(
                        Check.ENDPOINT_FILTER_NAMEABLE, (*where, link)
                    )


def step_fit_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each event step whose kind, referent or links don't fit its type."""

    for resolved_intent in resolved.intents.values():
        types = role_types(resolved_intent, resolved.blocks)
        for where, step in placed_steps(resolved_intent.intent):
            if isinstance(step, InitStep | MutateStep):
                action = resolved.action_types[step.action_type]
                yield from _unfit(where, step, action, types, resolved)


def _unfit(
    where: tuple[str, ...],
    step: InitStep | MutateStep,
    action: ActionType,
    role_types: Mapping[str, frozenset[str]],
    resolved: ResolvedPack,
) -> Iterator[Failure]:
    """The ways the step doesn't fit its ActionType, one failure each."""

    # The kind alone, as a step of the wrong kind has no referent or new
    # entity of the ActionType's to judge.
    match step, action:
        case MutateStep(), MutateAction():
            # A role of unknown type, created by a step of the wrong kind,
            # is reported at that step.
            if role_types.get(
                step.referent, frozenset({action.referent_type})
            ) != {action.referent_type}:
                yield Failure(
                    Check.STEP_FITS_ACTION_TYPE, (*where, step.referent)
                )

        case InitStep(), InitAction():
            links = resolved.blocks[action.referent_type].links
            for link, role in step.linked_roles.items():
                # A role of unknown type is reported where it is created.
                types = role_types.get(role, frozenset())
                if link not in links or not types <= links[link]:
                    yield Failure(Check.STEP_FITS_ACTION_TYPE, (*where, link))

        case _:
            yield Failure(
                Check.STEP_FITS_ACTION_TYPE, (*where, step.action_type)
            )


def role_types(
    resolved_intent: ResolvedIntent, blocks: Mapping[str, TypeBlock]
) -> dict[str, frozenset[str]]:
    """Per role of a known type, the types its entity may be of."""

    intent = resolved_intent.intent
    found: dict[str, frozenset[str]] = {}

    candidates_by_role = blocks_by_role(resolved_intent.role_types, blocks)
    for name, candidates in candidates_by_role.items():
        role = intent.roles.get(name)
        # An `Each` role left open is the `Each` type check's to report.
        if isinstance(role, Each) and role.entity_type is ANY:
            continue
        # An `Existing` one is of every type its filter's values let it be.
        if isinstance(role, Existing) and role.entity_type is ANY:
            values = {} if role.where is None else role.where.values
            candidates = tuple(
                block
                for block in candidates
                if not any(value_failures(values, (block,)))
            )
        found[name] = frozenset(block.name for block in candidates)

    return found


def double_write_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each (role, relation) pair a step group writes twice, once each."""

    # A step declaring any part of a window was meant for a later session,
    # so it starts a group even if the window is malformed: a malformed
    # window is the window check's alone to report.
    for resolved_intent in resolved.intents.values():
        intent = resolved_intent.intent
        for number, group in enumerate(resolved_intent.step_groups):
            doubled = set[tuple[str, str]]()
            # Only one alternative of each `one_of` runs, so the steps of
            # every choice are counted apart.
            choices = (step_choices(intent.steps[step]) for step in group)
            for steps in product(*choices):
                writes = Counter(
                    pair
                    for chosen in steps
                    for step in chosen
                    for pair in _writes(step, resolved)
                )
                doubled |= {pair for pair, count in writes.items() if count > 1}

            for role, relation in sorted(doubled):
                yield Failure(
                    Check.NO_PAIR_WRITTEN_TWICE,
                    (intent.name, f"step group {number}", role, relation),
                )


def _writes(step: Step, resolved: ResolvedPack) -> Iterator[tuple[str, str]]:
    """The (role, relation) pairs the step writes, none for a READ."""

    if not isinstance(step, InitStep | MutateStep):
        return

    # A step of the wrong kind is the step fit check's to report.
    match step, resolved.action_types[step.action_type]:
        case InitStep(), InitAction(referent_type=entity_type):
            for relation in resolved.blocks[entity_type].relations:
                yield step.creates, relation
        case MutateStep(), MutateAction(relation=relation):
            yield step.referent, relation


def live_cap_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each type whose live-cap range is empty or allows no entity."""

    for entity_type, bounds in resolved.pack.live_caps.items():
        if bounds is None:
            continue

        lo, hi = bounds
        if not 1 <= lo <= hi:
            yield Failure(Check.LIVE_CAP_RANGE_WELL_FORMED, (entity_type,))


def idle_range_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """The idle range, if it is empty or holds no gap of a day or more."""

    bounds = resolved.pack.idle_range
    if bounds is None:
        return

    lo, hi = bounds
    if not 1 <= lo <= hi:
        yield Failure(Check.IDLE_RANGE_WELL_FORMED, ("idle_range",))


def unused_action_type_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each ActionType no intent's event step names, in a behaviour pack."""

    # A pack with no behaviour block, such as a test fixture, has no errands
    # to use its ActionTypes in.
    if resolved.pack.behaviour is None:
        return

    used = {
        step.action_type
        for intent in resolved.pack.intents
        for step in intent.every_step()
        if isinstance(step, InitStep | MutateStep)
    }

    for typed in resolved.actions.values():
        for action in typed:
            if action.name not in used:
                yield Failure(Check.EVERY_ACTION_TYPE_USED, (action.name,))


def grid_cell_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each way a behaviour pack can build no conflict, so no grid cell."""

    pack = resolved.pack
    # A pack with no behaviour block has no intents, so no framings.
    if pack.behaviour is None:
        return

    sources = pack.dialogue.sources
    authorities = [source.authority for source in sources]
    has_document = any(source.kind is SourceKind.DOCUMENT for source in sources)
    # One document twice is two messages, so it pairs with itself.
    if not has_document and len(set(authorities)) == len(authorities):
        yield Failure(
            Check.EVERY_GRID_CELL_BUILDABLE,
            ("no pair of sources has equal authority",),
        )

    owners = owners_speakers(resolved.speakers, pack.dialogue.owner)
    # A conflict is drawn between two writers of one value relation, and
    # every MUTATE writes one, a status move included.
    contestable = any(
        framing.source not in owners
        for action in resolved.action_types.values()
        if isinstance(action, MutateAction)
        for framing in resolved.framings[action.name]
    )
    if not contestable:
        yield Failure(
            Check.EVERY_GRID_CELL_BUILDABLE,
            ("no value relation is stated by another source",),
        )
