from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import read_regeneration_log
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.regeneration_log import RegenerationRecord
from mbench.render_pass import render_batch
from mbench.startup import Benchmark
from mbench.task import TaskPlace
from tests.batches import SIMPLEST, SIMPLEST_NAME, write_mixed_batch
from tests.core.llm_client.fake_client import FakeClient, echo
from tests.directory import files
from tests.renderers import RetryingStubRenderer

# The task of the mixed batch whose build is done again, by place and by
# directory: its first filled one.
REDONE = TaskPlace(SIMPLEST, 0)
REDONE_TASK = f"tasks/{SIMPLEST_NAME}/0"
# Rebuilt by every pass, so compared apart from the batch's other files.
REGENERATION_LOG = "reports/regeneration_log.jsonl"


@dataclass(frozen=True)
class Redone:
    """A rendered batch whose first filled task's build was done again."""

    batch: Path
    store: Path
    # Every file of the rendered batch, and its log's records, before.
    rendered: dict[str, bytes]
    rendered_log: tuple[RegenerationRecord[TaskPlace], ...]


def redo_build(
    benchmark: Benchmark, batch: Path, batch_seed: int, store: Path
) -> Redone:
    """Render the built mixed batch with retries, then redo its first build."""

    render_batch(
        benchmark,
        batch,
        None,
        RetryingStubRenderer(benchmark.config.broker),
        RecordingClient(FakeClient(echo), store),
    )
    rendered = files(batch)
    rendered_log = read_regeneration_log(batch).records
    (batch / REDONE_TASK / ".build.done").unlink()

    write_mixed_batch(benchmark, batch, batch_seed, resume=True)

    return Redone(batch, store, rendered, rendered_log)


def render_files(task: str) -> set[str]:
    """Every file a render writes for the task, under the batch."""

    _, cell, index = task.split("/")

    return {
        f"reports/{cell}/{index}.render.json",
        f"{task}/dialogue.jsonl",
        f"{task}/.render.done",
    }
