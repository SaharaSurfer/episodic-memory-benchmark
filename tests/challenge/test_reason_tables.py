from enum import StrEnum

from mbench.challenge.construction import (
    FilterReason,
    PlacementRefusal,
    TargetFailure,
)


def _values(reasons: type[StrEnum]) -> tuple[str, ...]:
    """The enum's values, in its order."""

    return tuple(reason.value for reason in reasons)


# Each enum is pinned to a table of challenges.md (in ../learning, outside
# this repo), in the table's row order: a reason added or moved in one must
# be in the other.


def test_the_filter_reasons_are_the_filters_rows_in_order() -> None:
    # §8.2, "The feasibility filter".
    assert _values(FilterReason) == (
        "not_askable",
        "not_nameable",
        "too_many_versions",
        "no_room_for_versions",
        "too_many_lures",
        "no_lure_recipe",
        "gate_fixed",
        "no_room_for_conflict",
        "no_legal_near_edit",
        "gold_repeats_version",
        "path_forks",
    )


def test_the_placement_refusals_are_one_per_check_in_order() -> None:
    # §8.3, "Refusals".
    assert _values(PlacementRefusal) == (
        "no_legal_session",
        "read_window",
        "predicate",
        "anchor_too_close",
        "anchor_same_zone",
        "identifier_taken",
        "exclusion_list_empty",
        "downstream_replay",
        "date_infeasible",
    )


def test_the_target_failures_are_the_target_level_reasons() -> None:
    # §8.3, the sentence "Target-level reasons".
    assert _values(TargetFailure) == (
        "placement_failed",
        "no_restart_left",
        "no_legal_perturbation",
        "no_cue_form",
    )
