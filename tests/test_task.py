from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.scenario.key import ScenarioKey
from mbench.task import TaskParameters


def _spec() -> ChallengeSpec:
    return ChallengeSpec(
        versions=4,
        mode=Mode.DATED,
        lures=2,
        status=Status.ANSWERABLE,
        hops=1,
    )


def _parameters() -> TaskParameters:
    return TaskParameters(
        key=ScenarioKey(seed=3, num_sessions=8),
        spec=_spec(),
        task_seed=11,
    )


# One value in a set: equal, and hashed alike.
def test_challenge_specs_with_equal_fields_are_one_value() -> None:
    assert len({_spec(), _spec()}) == 1


def test_task_parameters_with_equal_fields_are_one_value() -> None:
    assert len({_parameters(), _parameters()}) == 1
