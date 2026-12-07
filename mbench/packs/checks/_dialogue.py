from collections.abc import Iterator

from mbench.packs.checks.rules import Check, Failure
from mbench.packs.resolved import ResolvedPack


def occasion_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """A `started_by` naming no declared speaker, and an unstated occasion."""

    dialogue = resolved.pack.dialogue

    if dialogue.started_by not in {speaker.id for speaker in dialogue.speakers}:
        yield Failure(
            Check.OCCASION_STATED, ("started_by", dialogue.started_by)
        )

    if not dialogue.occasion.strip():
        yield Failure(Check.OCCASION_STATED, ("occasion",))
