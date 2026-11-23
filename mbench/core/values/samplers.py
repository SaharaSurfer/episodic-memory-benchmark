import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import chain
from typing import Protocol, cast

from mbench.core.values.protocol import DecimalValueClass, ValueClass


class MissingRead(LookupError):
    """A sampler reads a relation that holds no plain value."""


class PoolMembers(Protocol):
    """A pool as a draw reads it: only its members."""

    @property
    def members(self) -> Sequence[ValueClass]:
        """The values of the pool, in declared order."""
        ...


@dataclass(frozen=True)
class DrawContext:
    """What a draw may read, and the values it must not return."""

    pools: Mapping[str, PoolMembers] = field(default_factory=dict)
    values: Mapping[str, ValueClass] = field(default_factory=dict)
    current: ValueClass | None = None
    exclude: frozenset[ValueClass] = frozenset()


@dataclass(frozen=True)
class Read:
    """A relation a sampler reads, and the values it has a branch for."""

    relation: str
    branches: frozenset[ValueClass]


class Sampler[V: ValueClass](Protocol):
    """A block that draws one value from a seeded stream."""

    def draw(self, stream: random.Random, context: DrawContext) -> V | None:
        """A value not excluded, or None when nothing is left to draw."""
        ...

    def reads(self) -> tuple[Read, ...]:
        """Each `ByValue` read in the tree, in its order, repeats kept."""
        ...

    def pools(self) -> frozenset[str]:
        """The pools named, through every branch."""
        ...

    def inline_options(self) -> frozenset[ValueClass]:
        """The values of every inline list, through every branch."""
        ...

    def producible(
        self, pools: Mapping[str, PoolMembers]
    ) -> frozenset[V] | None:
        """What can be drawn from these pools; None if it is open-ended."""
        ...

    def needs_current(self) -> bool:
        """Whether some draw moves from the current value."""
        ...

    def draws_from_a_range(self) -> bool:
        """Whether some draw picks freely from a range, not by a step."""
        ...


def draw[V: ValueClass](
    sampler: Sampler[V],
    stream: random.Random,
    *,
    pools: Mapping[str, PoolMembers] | None = None,
    values: Mapping[str, ValueClass] | None = None,
    exclude: Collection[ValueClass] = (),
) -> V | None:
    """Draw a first value, or None when every candidate is excluded."""

    context = DrawContext(
        pools=pools or {}, values=values or {}, exclude=frozenset(exclude)
    )
    return sampler.draw(stream, context)


def draw_step[V: ValueClass](
    sampler: Sampler[V],
    current: V,
    stream: random.Random,
    *,
    pools: Mapping[str, PoolMembers] | None = None,
    values: Mapping[str, ValueClass] | None = None,
    exclude: Collection[ValueClass] = (),
) -> V | None:
    """Draw the next value from the current one, never the current one."""

    # Every MUTATE changes the value it writes, so the current value is
    # always excluded, whatever the block.
    context = DrawContext(
        pools=pools or {},
        values=values or {},
        current=current,
        exclude=frozenset(exclude) | {current},
    )
    return sampler.draw(stream, context)


@dataclass(frozen=True)
class Choice[V: ValueClass]:
    """One of an inline list of values, or of a pool's members by its name."""

    options: Sequence[V] | str
    weights: Sequence[float] | None = None

    def draw(self, stream: random.Random, context: DrawContext) -> V | None:
        """A weighted pick among the options not excluded."""

        options = self._options(context.pools)
        if options is None:
            raise LookupError(f"no pool named {self.options!r}")

        weights = self.weights or [1.0] * len(options)
        if len(weights) != len(options):
            raise ValueError(
                f"{len(weights)} weights for {len(options)} options"
            )

        free: list[V] = []
        free_weights: list[float] = []
        for option, weight in zip(options, weights, strict=True):
            # A zero weight is never drawn, so it counts as nothing left.
            if weight > 0 and option not in context.exclude:
                free.append(option)
                free_weights.append(weight)

        if not free:
            return None

        return stream.choices(free, weights=free_weights)[0]

    def reads(self) -> tuple[Read, ...]:
        """Nothing: a choice reads no relation."""

        return ()

    def pools(self) -> frozenset[str]:
        """The pool the options name, if they name one."""

        name, _ = self._split()
        return frozenset() if name is None else frozenset({name})

    def inline_options(self) -> frozenset[ValueClass]:
        """The inline options, if the options are a list."""

        _, inline = self._split()
        return frozenset(inline)

    def producible(self, pools: Mapping[str, PoolMembers]) -> frozenset[V]:
        """Every option, a pool not given among them adding none."""

        options = self._options(pools)
        return frozenset() if options is None else frozenset(options)

    def needs_current(self) -> bool:
        """False: a choice picks among its options, wherever it stands."""

        return False

    def draws_from_a_range(self) -> bool:
        """False: a choice picks among its options, not from a range."""

        return False

    def _options(self, pools: Mapping[str, PoolMembers]) -> Sequence[V] | None:
        """The inline options or the named pool's members; None if no pool."""

        name, inline = self._split()
        if name is None:
            return inline

        pool = pools.get(name)
        if pool is None:
            return None

        # The pack's load checks hold a pool to its samplers' class.
        return cast(Sequence[V], pool.members)

    def _split(self) -> tuple[str | None, Sequence[V]]:
        """The pool's name and no inline list, or no name and the list."""

        # A pool's name is a sequence too, of letters, not values.
        if isinstance(self.options, str):
            return self.options, ()

        return None, self.options


@dataclass(frozen=True)
class Range[D: DecimalValueClass]:
    """A value from low to high inclusive, on a grid of the given step."""

    cls: type[D]
    low: Decimal
    high: Decimal
    step: Decimal

    def __post_init__(self) -> None:
        """Refuse a range with no grid points."""

        if self.low > self.high:
            raise ValueError(f"low {self.low} is above high {self.high}")

    def draw(self, stream: random.Random, context: DrawContext) -> D | None:
        """A uniform pick among the grid points not excluded."""

        excluded = sorted(
            {i for i in map(self.index_of, context.exclude) if i is not None}
        )
        free = self.size() - len(excluded)
        if free <= 0:
            return None

        # The k-th free point, found by skipping the excluded ones below it.
        index = stream.randrange(free)
        for taken in excluded:
            if taken > index:
                break
            index += 1

        return self.at(index)

    def reads(self) -> tuple[Read, ...]:
        """Nothing: a range reads no relation."""

        return ()

    def pools(self) -> frozenset[str]:
        """Nothing: a range names no pool."""

        return frozenset()

    def inline_options(self) -> frozenset[ValueClass]:
        """Nothing: a range lists no values."""

        return frozenset()

    def producible(self, pools: Mapping[str, PoolMembers]) -> None:
        """None, as a range\'s values are open-ended."""

        return None

    def needs_current(self) -> bool:
        """False: a range picks any grid point, wherever it stands."""

        return False

    def draws_from_a_range(self) -> bool:
        """True: a range picks freely among its grid points."""

        return True

    def size(self) -> int:
        """How many grid points the range holds."""

        return int((self.high - self.low) // self.step) + 1

    def at(self, index: int) -> D:
        """The value at a grid point."""

        return self.cls(self.low + index * self.step)

    def index_of(self, value: ValueClass) -> int | None:
        """The grid point equal to the value, or None if none is."""

        payload = _decimal_payload(value)
        if payload is None:
            return None

        index, rest = divmod(payload - self.low, self.step)
        if rest != 0 or not 0 <= index < self.size():
            return None

        # Equality, not the payload alone, keeps out other classes.
        return int(index) if self.at(int(index)) == value else None


@dataclass(frozen=True)
class Step[D: DecimalValueClass]:
    """A move from the current value by a size from smallest to largest.

    Sizes are multiples of the range's step, and the move stays in the
    range, so a value at an end of it can only move inwards.
    """

    within: Range[D]
    smallest: Decimal
    largest: Decimal

    def draw(self, stream: random.Random, context: DrawContext) -> D | None:
        """A uniform pick among the reachable values not excluded."""

        current = (
            None
            if context.current is None
            else _decimal_payload(context.current)
        )
        if current is None:
            raise ValueError("a step needs the current value, a decimal")

        candidates = [
            value
            for value in self._reachable(current)
            if value not in context.exclude
        ]
        if not candidates:
            return None

        return stream.choice(candidates)

    def reads(self) -> tuple[Read, ...]:
        """Nothing: a step reads no relation."""

        return ()

    def pools(self) -> frozenset[str]:
        """Nothing: a step names no pool."""

        return frozenset()

    def inline_options(self) -> frozenset[ValueClass]:
        """Nothing: a step lists no values."""

        return frozenset()

    def producible(self, pools: Mapping[str, PoolMembers]) -> None:
        """None, as a step\'s values are open-ended."""

        return None

    def needs_current(self) -> bool:
        """True: a step moves from the current value."""

        return True

    def draws_from_a_range(self) -> bool:
        """False: its range is the grid it moves on, not a draw."""

        return False

    def _reachable(self, current: Decimal) -> list[D]:
        """Every value one move away and in the range, in a fixed order."""

        reachable: list[D] = []
        size = self.smallest
        while size <= self.largest:
            for payload in (current - size, current + size):
                if self.within.low <= payload <= self.within.high:
                    reachable.append(self.within.cls(payload))
            size += self.within.step

        # A size of zero lands on the current value from both sides.
        return list(dict.fromkeys(reachable))


@dataclass(frozen=True)
class ByValue[V: ValueClass]:
    """A sampler chosen by the value an earlier relation holds."""

    relation: str
    branches: Mapping[ValueClass, Sampler[V]]

    def draw(self, stream: random.Random, context: DrawContext) -> V | None:
        """Draw with the branch for the value read."""

        read = context.values.get(self.relation)
        if read is None:
            raise MissingRead(f"reads {self.relation!r}, which has no value")

        branch = self.branches.get(read)
        if branch is None:
            raise LookupError(
                f"reads {self.relation!r} and has no branch for {read}"
            )

        return branch.draw(stream, context)

    def reads(self) -> tuple[Read, ...]:
        """Its own read, then each branch's, in branch order."""

        own = Read(self.relation, frozenset(self.branches))
        nested = (branch.reads() for branch in self.branches.values())
        return (own, *chain.from_iterable(nested))

    def pools(self) -> frozenset[str]:
        """The pools every branch names."""

        return frozenset().union(
            *(branch.pools() for branch in self.branches.values())
        )

    def inline_options(self) -> frozenset[ValueClass]:
        """The inline values of every branch."""

        return frozenset().union(
            *(branch.inline_options() for branch in self.branches.values())
        )

    def producible(
        self, pools: Mapping[str, PoolMembers]
    ) -> frozenset[V] | None:
        """What any branch can draw; None if some branch is open-ended."""

        produced = [
            branch.producible(pools) for branch in self.branches.values()
        ]
        if any(values is None for values in produced):
            return None

        return frozenset().union(
            *(values for values in produced if values is not None)
        )

    def needs_current(self) -> bool:
        """Whether any branch moves from the current value."""

        return any(branch.needs_current() for branch in self.branches.values())

    def draws_from_a_range(self) -> bool:
        """Whether any branch picks freely from a range."""

        return any(
            branch.draws_from_a_range() for branch in self.branches.values()
        )


def _decimal_payload(value: ValueClass) -> Decimal | None:
    """The value's finite decimal payload, or None if it has none."""

    if not isinstance(value, DecimalValueClass):
        return None

    payload = value.payload
    if not isinstance(payload, Decimal) or not payload.is_finite():
        return None

    return payload
