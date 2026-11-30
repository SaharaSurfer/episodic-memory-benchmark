from collections.abc import Sequence
from enum import Enum

from mbench.challenge._merge import Slot
from mbench.challenge._recorder import Recorder
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.values.factory import Factory
from mbench.packs.spec import LoadedPack


class Streams:
    """The seeded streams one slot draws from, each of its own."""

    def __init__(
        self, task_seed: int, slot: Slot, pack: LoadedPack, build: int = 0
    ) -> None:
        """Fork the slot's streams from the task seed, per build of it."""

        # A first build draws as one that is never rebuilt; each rebuild
        # draws anew, or it would make what failed again.
        rebuilt = () if build == 0 else ("rebuild", build)
        labels = (slot.kind.value, slot.index, *rebuilt)
        self.sampler = fork_stream(task_seed, "sampler", *labels)
        self.mirror = fork_stream(task_seed, "mirror", *labels)
        self.sources = fork_stream(task_seed, "sources", *labels)
        self.near = fork_stream(task_seed, "near", *labels)
        # The far holders a lure tries, and the near edits it tries on them.
        self.holders = fork_stream(task_seed, "holders", *labels)
        self.far_edits = fork_stream(task_seed, "far_edits", *labels)
        self.tail = fork_stream(task_seed, "tail", *labels)
        self.factory = Factory(fork_seed(task_seed, "factory", *labels), pack)


def retried(
    recorder: Recorder, level: Level, refused: Sequence[Enum], placed: bool
) -> None:
    """Each refused try as a retry at the level, the last settled by placed."""

    for index, reason in enumerate(refused):
        # A retry succeeds if the try after it is kept: only the last can.
        succeeded = placed and index == len(refused) - 1
        recorder.retried(
            level,
            reason,
            Outcome.SUCCEEDED if succeeded else Outcome.FAILED,
            # Another point or binding moves or changes the injection, which
            # the challenge holds.
            changes_content=True,
        )
