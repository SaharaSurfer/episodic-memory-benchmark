import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cached_property
from typing import Any, Protocol, cast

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


class Sampler[V: ValueClass](Protocol):
    """A block that draws one value from a seeded stream."""

    def draw(self, stream: random.Random, context: DrawContext) -> V | None:
        """A value not excluded, or None when nothing is left to draw."""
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

        options = self.options_in(context.pools)
        if options is None:
            raise LookupError(f"no pool named {self.options!r}")

        if not self.weights:
            return self._draw_even(options, stream, context.exclude)

        if len(self.weights) != len(options):
            raise ValueError(
                f"{len(self.weights)} weights for {len(options)} options"
            )

        free: list[V] = []
        free_weights: list[float] = []
        for option, weight in zip(options, self.weights, strict=True):
            # A zero weight is never drawn, so it counts as nothing left.
            if weight > 0 and option not in context.exclude:
                free.append(option)
                free_weights.append(weight)

        if not free:
            return None

        return stream.choices(free, weights=free_weights)[0]

    def _draw_even(
        self,
        options: Sequence[V],
        stream: random.Random,
        exclude: frozenset[ValueClass],
    ) -> V | None:
        """An even pick among the options not excluded."""

        # The work grows with the exclusions, not the options, so a list of
        # every identifier costs no more to draw from than a short one.
        # With nothing excluded, no option's place is needed.
        places = self._places(options) if exclude else {}
        taken = sorted(
            place for value in exclude for place in places.get(value, ())
        )
        free = len(options) - len(taken)
        if free <= 0:
            return None

        # The k-th free option, found by skipping the excluded ones below
        # it. The index is the one `choices` picks under even weights, so
        # weights of one each draw the same values as no weights.
        index = int(stream.random() * free)
        for place in taken:
            if place > index:
                break
            index += 1

        return options[index]

    def _places(
        self, options: Sequence[V]
    ) -> Mapping[ValueClass, tuple[int, ...]]:
        """Every index each option sits at, as an option may be listed twice."""

        return (
            self._inline_places if options is self.options else _places(options)
        )

    @cached_property
    def _inline_places(self) -> Mapping[ValueClass, tuple[int, ...]]:
        """Where each inline option sits, found once: the list never changes."""

        _, inline = self.pool_or_inline()
        return _places(inline)

    def options_in(
        self, pools: Mapping[str, PoolMembers]
    ) -> Sequence[V] | None:
        """The inline options or the named pool's members; None if no pool."""

        name, inline = self.pool_or_inline()
        if name is None:
            return inline

        pool = pools.get(name)
        if pool is None:
            return None

        # The pack's load checks hold a pool to its samplers' class.
        return cast(Sequence[V], pool.members)

    def pool_or_inline(self) -> tuple[str | None, Sequence[V]]:
        """The pool's name and no inline list, or no name and the list."""

        # A pool's name is a sequence too, of letters, not values.
        if isinstance(self.options, str):
            return self.options, ()

        return None, self.options


@dataclass(frozen=True)
class Range[D: DecimalValueClass]:
    """A value from low to high inclusive: low, low + step, and so on."""

    cls: type[D]
    low: Decimal
    high: Decimal
    step: Decimal

    def __post_init__(self) -> None:
        """Refuse a range with no points."""

        if self.low > self.high:
            raise ValueError(f"low {self.low} is above high {self.high}")

    def draw(self, stream: random.Random, context: DrawContext) -> D | None:
        """A uniform pick among the points of the range not excluded."""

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

    def size(self) -> int:
        """How many points the range holds."""

        return int((self.high - self.low) // self.step) + 1

    def at(self, index: int) -> D:
        """The value at a point of the range, by its index."""

        return self.cls(self.low + index * self.step)

    def index_of(self, value: ValueClass) -> int | None:
        """The index of the point equal to the value, or None if none is."""

        payload = _decimal_payload(value)
        if payload is None:
            return None

        index, rest = divmod(payload - self.low, self.step)
        if rest != 0 or not 0 <= index < self.size():
            return None

        # Equality, not the payload alone, keeps out other classes.
        return int(index) if self.at(int(index)) == value else None

    def holds_every_point_of(self, first: "Range[Any]") -> bool:
        """Whether every point of another range is a point of this one."""

        # `index_of` finds no point for a value of another class.
        return (
            self.index_of(first.at(0)) is not None
            and first.high <= self.high
            and first.step % self.step == 0
        )


@dataclass(frozen=True)
class Step[D: DecimalValueClass]:
    """A move from the current value by a size from smallest to largest.

    Sizes are multiples of the range's step and the current value is a
    point of the range, so every move lands on a point of it; the move
    stays in the range, so a value at an end of it can only move inwards.
    """

    within: Range[D]
    smallest: Decimal
    largest: Decimal

    def __post_init__(self) -> None:
        """Refuse sizes below zero, out of order, or off the range's step."""

        if self.smallest < 0:
            raise ValueError(f"smallest size {self.smallest} is below zero")
        if self.smallest > self.largest:
            raise ValueError(
                f"smallest size {self.smallest} is above largest {self.largest}"
            )
        for size in (self.smallest, self.largest):
            if size % self.within.step != 0:
                raise ValueError(
                    f"size {size} is not a multiple of the range's step"
                    f" {self.within.step}"
                )

    def draw(self, stream: random.Random, context: DrawContext) -> D | None:
        """A uniform pick among the reachable values not excluded."""

        if context.current is None:
            raise ValueError("a step needs the current value, a decimal")

        # The load checks start every stepped relation on a point, and a
        # step from a point lands on one, so this is the pack's bug.
        index = self.within.index_of(context.current)
        if index is None:
            raise ValueError(
                f"current value {context.current} is not a point of"
                f" {self.within}"
            )

        # By index, so only the value drawn is built.
        excluded = {self.within.index_of(value) for value in context.exclude}
        candidates = [
            reached
            for reached in self._reachable(index)
            if reached not in excluded
        ]
        if not candidates:
            return None

        return self.within.at(stream.choice(candidates))

    def _reachable(self, index: int) -> list[int]:
        """The index of every point one move from a point, in a fixed order."""

        step = self.within.step
        smallest = int(self.smallest // step)
        largest = int(self.largest // step)
        size = self.within.size()

        reachable: list[int] = []
        for move in range(smallest, largest + 1):
            for reached in (index - move, index + move):
                if 0 <= reached < size:
                    reachable.append(reached)

        # A size of zero lands on the current value from both sides.
        return list(dict.fromkeys(reachable))


# Every block a sampler is built from. `Range` and `Step` take any decimal
# class, as their parameter is bound to decimals and `V` is not.
type Block[V: ValueClass] = Choice[V] | ByValue[V] | Range[Any] | Step[Any]


@dataclass(frozen=True)
class ByValue[V: ValueClass]:
    """A sampler chosen by the value an earlier relation holds."""

    relation: str
    branches: Mapping[ValueClass, Block[V]]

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


def _places(
    options: Sequence[ValueClass],
) -> Mapping[ValueClass, tuple[int, ...]]:
    """Every index each option sits at, as an option may be listed twice."""

    places: dict[ValueClass, tuple[int, ...]] = {}
    for index, option in enumerate(options):
        places[option] = (*places.get(option, ()), index)

    return places


def _decimal_payload(value: ValueClass) -> Decimal | None:
    """The value's finite decimal payload, or None if it has none."""

    if not isinstance(value, DecimalValueClass):
        return None

    payload = value.payload
    if not isinstance(payload, Decimal) or not payload.is_finite():
        return None

    return payload
