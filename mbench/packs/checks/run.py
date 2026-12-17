import warnings
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import chain

from mbench.packs.checks._classes import exact_class_failures
from mbench.packs.checks._dialogue import occasion_failures
from mbench.packs.checks._intents import (
    created_before_use_failures,
    date_failures,
    double_write_failures,
    each_type_failures,
    endpoint_filter_failures,
    eta_read_failures,
    grid_cell_failures,
    idle_range_failures,
    live_cap_failures,
    one_of_failures,
    step_fit_failures,
    unused_action_type_failures,
    window_failures,
)
from mbench.packs.checks._names import (
    intent_name_failures,
    role_declaration_failures,
    speaker_personas,
    step_action_type_failures,
    type_name_failures,
    undeclared_names,
)
from mbench.packs.checks._recipes import (
    action_name_failures,
    anchor_writer_failures,
    class_tag_failures,
    day_offset_writer_failures,
    derived_writer_failures,
    own_date_failures,
    recipe_failures,
)
from mbench.packs.checks._samplers import (
    branch_failures,
    first_value_failures,
    pool_failures,
    sampler_read_failures,
    step_only_failures,
)
from mbench.packs.checks._shapes import (
    conflict_weight_failures,
    decoy_weight_failures,
    missing_shape_failures,
    unweighted_multi_step_failures,
)
from mbench.packs.checks._status_walk import (
    dead_one_of_failures,
    stuck_status_failures,
)
from mbench.packs.checks._wording import (
    anchorless_failures,
    persona_name_failures,
    wording_failures,
)
from mbench.packs.checks.rules import (
    Check,
    Failure,
    PackLoadError,
    PackLoadWarning,
)
from mbench.packs.declared import Pack
from mbench.packs.decoys import mix
from mbench.packs.resolved import ResolvedPack
from mbench.packs.shapes import disabled_mutates, enabled
from mbench.packs.spec import LoadedPack, PersonasBySpeaker


def resolve_names(pack: Pack) -> PersonasBySpeaker:
    """Refuse a pack naming anything it lacks or twice; return its personas."""

    # A dangling name, a type name given twice, or a persona file the pack
    # lacks stops the load first: the derivations and the checks read
    # resolved names.
    personas, persona_failures = speaker_personas(pack)
    _refuse(
        chain(
            type_name_failures(pack),
            intent_name_failures(pack),
            role_declaration_failures(pack),
            step_action_type_failures(pack),
            undeclared_names(pack),
            persona_failures,
        )
    )

    return personas


def check(resolved: ResolvedPack, personas: PersonasBySpeaker) -> None:
    """Refuse a resolved pack breaking a rule, and warn of the rest."""

    _run_checks(resolved, personas)
    _run_warnings(resolved)


def judge_shapes(
    loaded: LoadedPack,
    decoy_weights: Mapping[str, float] | None,
    conflict_weight: float | None,
) -> LoadedPack:
    """The pack with the recipes its intents shape and its decoy mix."""

    # Warns of each recipe disabled, and refuses weights the mix can't take.

    judged = replace(
        loaded,
        enabled_recipes=enabled(loaded),
        disabled_mutates=disabled_mutates(loaded),
    )

    for failure in missing_shape_failures(judged):
        # Past this function and the loader, so the warning points at the
        # line loading the pack.
        warnings.warn(PackLoadWarning(failure), stacklevel=3)

    # The mix's entries follow from the recipes enabled, so the weights are
    # judged only now.
    if decoy_weights is None:
        return judged
    _refuse(
        chain(
            decoy_weight_failures(judged, decoy_weights),
            unweighted_multi_step_failures(judged, decoy_weights),
            conflict_weight_failures(conflict_weight),
        )
    )

    return replace(
        judged, decoy_mix=mix(judged, decoy_weights, conflict_weight or 0)
    )


def _run_checks(resolved: ResolvedPack, personas: PersonasBySpeaker) -> None:
    """Refuse a pack, its names resolved, that breaks a structural rule."""

    _refuse(
        chain(
            recipe_failures(resolved),
            anchor_writer_failures(resolved),
            derived_writer_failures(resolved),
            day_offset_writer_failures(resolved),
            own_date_failures(resolved),
            action_name_failures(resolved),
            class_tag_failures(resolved),
            exact_class_failures(resolved),
            sampler_read_failures(resolved),
            pool_failures(resolved),
            branch_failures(resolved),
            step_only_failures(resolved),
            first_value_failures(resolved),
            occasion_failures(resolved),
            persona_name_failures(resolved, personas),
            wording_failures(resolved),
            anchorless_failures(resolved),
            window_failures(resolved),
            one_of_failures(resolved),
            created_before_use_failures(resolved),
            eta_read_failures(resolved),
            date_failures(resolved),
            each_type_failures(resolved),
            endpoint_filter_failures(resolved),
            step_fit_failures(resolved),
            double_write_failures(resolved),
            live_cap_failures(resolved),
            idle_range_failures(resolved),
            unused_action_type_failures(resolved),
            grid_cell_failures(resolved),
            dead_one_of_failures(resolved),
        )
    )


def _run_warnings(resolved: ResolvedPack) -> None:
    """Warn of each way a pack that passed its checks differs from the usual."""

    found = chain(
        (
            Failure(Check.INIT_ON_EVERY_TYPE, (block.name,))
            for block in resolved.pack.types
            if not block.inits
        ),
        stuck_status_failures(resolved),
    )

    for failure in found:
        # Past this function, `check` and the loader, so the warning points
        # at the line loading the pack.
        warnings.warn(PackLoadWarning(failure), stacklevel=4)


def _refuse(failures: Iterable[Failure]) -> None:
    """Raise every failure found at once, if there is any."""

    found = list(failures)
    if found:
        raise PackLoadError(found)
