from collections.abc import Iterator

from mbench.packs.declared import (
    Intent,
    IntentStep,
    OneOf,
    Step,
)


def alternative_steps(
    step: IntentStep,
) -> Iterator[tuple[tuple[str, str], Step]]:
    """Each step inside the `one_of`'s alternatives, after where it sits."""

    if not isinstance(step, OneOf):
        return

    for index, alternative in enumerate(step.alternatives):
        for number, inner in enumerate(alternative.steps):
            yield (f"alternative {index}", f"step {number}"), inner


def step_choices(step: IntentStep) -> tuple[tuple[Step, ...], ...]:
    """The steps that may run for this one: one alternative's, or itself."""

    # A `one_of` with no alternative is the `one_of` check's to report.
    if isinstance(step, OneOf):
        return tuple(alternative.steps for alternative in step.alternatives)

    return ((step,),)


def placed_steps(
    intent: Intent,
) -> Iterator[tuple[tuple[str, ...], Step]]:
    """Each step of the intent, inside alternatives too, after where it sits."""

    for number, step in enumerate(intent.steps):
        where = (intent.name, f"step {number}")
        if isinstance(step, OneOf):
            for place, inner in alternative_steps(step):
                yield (*where, *place), inner
        else:
            yield where, step
