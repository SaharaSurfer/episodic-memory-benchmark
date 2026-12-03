from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto

from mbench.challenge._merge import Injection, Merged, SlotKind
from mbench.core.dates import DateConstraint
from mbench.packs.spec import DecoyEntry


class ConflictStep(StrEnum):
    """The step of its fallbacks a decoy conflict was placed at."""

    # A far entity of the asked type, on the asked relation.
    ASKED_RELATION = auto()
    # Any far pair that isn't a once relation.
    ANY_FAR_PAIR = auto()
    # No conflict: an agreeing double disclosure in its slot.
    AGREEING = auto()


@dataclass(frozen=True)
class Decoy:
    """A decoy drawn for a slot the cell left: its entry, and its fate."""

    entry: DecoyEntry
    kind: SlotKind
    # False if no far binding took it, which left its slot empty.
    placed: bool
    # For a conflict's decoy form, the fallback step it was placed at; None
    # for any other entry, or one left empty.
    step: ConflictStep | None = None


@dataclass(frozen=True)
class Placed:
    """The injections a target took, and the merged log they make."""

    injections: tuple[Injection, ...]
    merged: Merged
    # Per kind, the slots left empty: decoys no far binding took, and
    # slots no entry of the decoy mix fit.
    empty: Mapping[SlotKind, int] = field(default_factory=dict)
    # Every decoy drawn, in the order drawn.
    decoys: tuple[Decoy, ...] = ()
    # The sides drawn to keep each lure's day off the held pair's, which
    # the dating meets.
    apart: tuple[DateConstraint, ...] = ()
