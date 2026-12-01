from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.scenario.key import ScenarioKey
from mbench.task import TaskParameters

# The worked example's cell: a dated version of a four-version chain,
# reached through one link, with two lookalikes of the named entity
# competing.
WORKED_EXAMPLE = ChallengeSpec(
    versions=4, mode=Mode.DATED, lures=2, status=Status.ANSWERABLE, hops=1
)
# Twelve sessions, as the worked example runs; the seeds are fixed and
# everything else is drawn from them.
WORKED_EXAMPLE_TASK = TaskParameters(
    ScenarioKey(1, num_sessions=12), WORKED_EXAMPLE, task_seed=5
)

# The command's seed: `mbench challenge --seed 0` builds the same tasks.
BATCH_SEED = 0
