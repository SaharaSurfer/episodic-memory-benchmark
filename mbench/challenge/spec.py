from dataclasses import dataclass
from enum import StrEnum, auto


class Mode(StrEnum):
    """How the question is asked."""

    # With no time: the latest value on the pair.
    LATEST = auto()
    # With a cue naming the session of one version.
    DATED = auto()


class Status(StrEnum):
    """What kind of answer the question has."""

    # One value.
    ANSWERABLE = auto()
    # A set of two values, disclosed by two sources of equal authority.
    CONFLICTING = auto()
    # None: the entity asked about doesn't exist.
    ABSENT = auto()


# The only counts of versions whose dated position is defined: first at 1,
# first or last at 2, first, middle or last at 4.
KNOWN_VERSIONS = frozenset({1, 2, 4})
# A second structural link would need every lure to create two more
# entities of its own.
KNOWN_HOPS = frozenset({0, 1})


@dataclass(frozen=True)
class ChallengeSpec:
    """What challenge construction must build on a backbone: a cell's axes."""

    # Value nodes on the held pair before the question.
    versions: int
    mode: Mode
    # Lookalikes of the named entity whose path ends on another value.
    lures: int
    status: Status
    # Structural links from the named entity to the one holding the value.
    hops: int


def slots_needed(spec: ChallengeSpec) -> dict[str, int]:
    """The most slots of each kind the cell may use, by the count's field."""

    # The backbone gives the pair one version at least, and each lure may
    # take an update on its end pair; a lure is an INIT, and so is the
    # holder at the end of each hop of its path. A conflict is one double
    # disclosure. Forced tails are left out: they hang on the binding drawn.
    return {
        "challenge.update_slots": spec.versions - 1 + spec.lures,
        "challenge.init_slots": spec.lures * (1 + spec.hops),
        "challenge.double_disclosure_slots": int(
            spec.status is Status.CONFLICTING
        ),
    }
