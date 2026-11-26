import pytest

from mbench.packs.declared import (
    DisclosureStep,
    InitStep,
    MutateStep,
    Step,
    unchecked,
)
from mbench.packs.spec import (
    LoadedDisclosureStep,
    LoadedInitStep,
    LoadedMutateStep,
    LoadedStep,
)
from tests.packs.base.behaviour import CAMERA_ROLE, LOGBOOK, SCOPE
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    RETURN_TELESCOPE,
)

# A second link and its role, made up: a step checks neither on its own, and
# two links show `uses` keeps them in order.
FINDER = "finder"
SPOTTED_BY = "spotted_by"


@pytest.mark.parametrize(
    ("step", "acts_on", "uses"),
    [
        pytest.param(
            InitStep(
                ATTACH_CAMERA,
                initiator=ASTRONOMER.name,
                creates=CAMERA_ROLE,
                links={MOUNTED_ON: SCOPE, SPOTTED_BY: unchecked(FINDER)},
            ),
            None,
            (SCOPE, FINDER),
            id="declared-init",
        ),
        pytest.param(
            InitStep(
                INSTALL_TELESCOPE, initiator=ASTRONOMER.name, creates=SCOPE
            ),
            None,
            (),
            id="declared-init-with-no-links",
        ),
        pytest.param(
            MutateStep(
                RETURN_TELESCOPE, initiator=OBSERVATORY.name, referent=SCOPE
            ),
            SCOPE,
            (SCOPE,),
            id="declared-mutate",
        ),
        pytest.param(
            DisclosureStep(SCOPE, initiator=ASTRONOMER.name, source=LOGBOOK),
            SCOPE,
            (SCOPE,),
            id="declared-read",
        ),
        pytest.param(
            LoadedInitStep(
                ATTACH_CAMERA,
                ASTRONOMER.name,
                CAMERA_ROLE,
                links={MOUNTED_ON: SCOPE, SPOTTED_BY: FINDER},
            ),
            None,
            (SCOPE, FINDER),
            id="loaded-init",
        ),
        pytest.param(
            LoadedInitStep(INSTALL_TELESCOPE, ASTRONOMER.name, SCOPE),
            None,
            (),
            id="loaded-init-with-no-links",
        ),
        pytest.param(
            LoadedMutateStep(RETURN_TELESCOPE, OBSERVATORY.name, SCOPE),
            SCOPE,
            (SCOPE,),
            id="loaded-mutate",
        ),
        pytest.param(
            LoadedDisclosureStep(SCOPE, ASTRONOMER.name, LOGBOOK),
            SCOPE,
            (SCOPE,),
            id="loaded-read",
        ),
    ],
)
def test_a_step_says_the_role_it_acts_on_and_the_roles_it_uses(
    step: Step | LoadedStep, acts_on: str | None, uses: tuple[str, ...]
) -> None:
    # An INIT acts on no existing role, and the role it creates is not used.
    assert step.acts_on == acts_on
    assert step.uses == uses
