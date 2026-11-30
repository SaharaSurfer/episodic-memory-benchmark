import warnings
from dataclasses import replace

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.packs.checks.rules import Check, Failure, PackLoadWarning
from mbench.packs.declared import (
    FORCE,
    Alt,
    Created,
    Each,
    EventStep,
    Existing,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
    Pack,
    Where,
    live,
    one_of,
    value,
)
from mbench.packs.loader import load
from tests.packs.base.behaviour import (
    ATTACH,
    BEHAVIOUR,
    CAMERA_ROLE,
    DECISION_STEP,
    INSTALL,
    INSTALL_AND_REFOCUS,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETURN_AND_ATTACH,
    SCOPE,
    SEND_FOR_REPAIR,
    SYNTHETIC_PACK,
    unweighted,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CONDITION,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import OBSERVING, REPAIRING, STORED

WALKED = "walked"
SPARE = "spare"


def _step(action_type: str, role: str = SCOPE) -> MutateStep:
    """A MUTATE step of the ActionType on the role, the telescope by default."""

    return MutateStep(action_type, referent=role, initiator=ASTRONOMER.name)


ATTACH_STEP = InitStep(
    ATTACH_CAMERA,
    creates=CAMERA_ROLE,
    links={MOUNTED_ON: SCOPE},
    initiator=ASTRONOMER.name,
)


def _install(role: str = SCOPE) -> InitStep:
    """An INIT step making a telescope the role names."""

    return InitStep(INSTALL_TELESCOPE, creates=role, initiator=ASTRONOMER.name)


def _decision(*steps: EventStep, windowed: bool = False) -> IntentStep:
    """A `one_of` with one alternative per step, windowed if asked."""

    alternatives = [Alt((step,)) for step in steps]
    if windowed:
        return one_of(alternatives, after=(1, 3), then=FORCE)

    return one_of(alternatives)


def _in_status(*statuses: ValueClass) -> Where:
    """A filter passing a telescope in one of the statuses."""

    return value(CONDITION, *statuses)


def _on_a_telescope(
    where: Where | None,
    *steps: IntentStep,
    role: type[Existing | Each] = Existing,
) -> Intent:
    """An intent of these steps on a telescope, or each, the filter passes."""

    return Intent(WALKED, roles={SCOPE: role(TELESCOPE, where)}, steps=steps)


def _installing(*steps: IntentStep, role: Created | None = None) -> Intent:
    """An intent installing a telescope, then these steps."""

    roles = {} if role is None else {SCOPE: role}

    return Intent(WALKED, roles=roles, steps=(_install(), *steps))


def _with_only(*intents: Intent) -> Pack:
    """The synthetic pack with these intents and no other."""

    # A pack loads only if some move is stated by a source other than the
    # astronomer's speaker, so the intents must hold one; `_never_walked`
    # gives each test here its own.
    return unweighted(
        replace(SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, intents=intents))
    )


@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(
            _on_a_telescope(
                _in_status(OBSERVING), _decision(_step(RETURN_TELESCOPE))
            ),
            (WALKED, "step 0"),
            id="an-existing-roles-status-filter",
        ),
        pytest.param(
            _on_a_telescope(
                _in_status(OBSERVING),
                _decision(_step(RETURN_TELESCOPE)),
                role=Each,
            ),
            (WALKED, "step 0"),
            id="an-each-roles-status-filter",
        ),
        pytest.param(
            _installing(_decision(_step(RETURN_TELESCOPE), windowed=True)),
            (WALKED, "step 1"),
            id="a-created-roles-entry-status",
        ),
        pytest.param(
            _on_a_telescope(
                None,
                _step(REPAIR_TELESCOPE),
                _decision(_step(REPAIR_TELESCOPE), windowed=True),
            ),
            (WALKED, "step 1"),
            id="an-earlier-move-sets-the-status",
        ),
        pytest.param(
            # A camera goes only on a telescope in use.
            _on_a_telescope(_in_status(REPAIRING), _decision(ATTACH_STEP)),
            (WALKED, "step 0"),
            id="a-status-gate-on-an-init-link",
        ),
        pytest.param(
            # The camera went on a telescope in use, so it can't be brought
            # back from a repair later.
            _on_a_telescope(
                live,
                ATTACH_STEP,
                _decision(_step(RETURN_TELESCOPE), windowed=True),
            ),
            (WALKED, "step 1"),
            id="a-passing-status-gate-narrows-the-statuses",
        ),
        pytest.param(
            # The spare exists only after the second alternative, which is
            # enough for the walk to judge the step over it.
            _on_a_telescope(
                None,
                one_of(
                    (
                        Alt((_step(REFOCUS_TELESCOPE),)),
                        Alt((_install(SPARE),)),
                    )
                ),
                _decision(_step(RETURN_TELESCOPE, SPARE), windowed=True),
            ),
            (WALKED, "step 1"),
            id="a-role-only-one-alternative-creates",
        ),
        pytest.param(
            # The second `one_of` is dead too, so a walk going on past the
            # first would report it.
            _on_a_telescope(
                _in_status(OBSERVING),
                _decision(_step(RETURN_TELESCOPE)),
                _decision(_step(RETURN_TELESCOPE), windowed=True),
            ),
            (WALKED, "step 0"),
            id="a-dead-one-of-ends-the-walk",
        ),
    ],
)
def test_a_one_of_the_walk_cant_get_through_fails_only_its_check(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_OF_HAS_A_WALKABLE_ALTERNATIVE}
    assert failure.names == names


@pytest.mark.parametrize(
    "intent",
    [
        pytest.param(
            _on_a_telescope(
                _in_status(OBSERVING),
                _decision(_step(RETURN_TELESCOPE), _step(RETIRE_TELESCOPE)),
            ),
            id="one-walkable-alternative-of-two",
        ),
        pytest.param(
            # The repair's gate on the finder lens is taken to pass.
            _on_a_telescope(
                _in_status(OBSERVING), _decision(_step(REPAIR_TELESCOPE))
            ),
            id="a-gate-on-another-relation-is-taken-to-pass",
        ),
        pytest.param(
            # The fixture moves no telescope out of a terminal status, so
            # only the non-terminal half of `live` can be shown.
            _on_a_telescope(live, _decision(_step(RETURN_TELESCOPE))),
            id="live-holds-every-non-terminal-status",
        ),
        pytest.param(
            _installing(_decision(_step(REPAIR_TELESCOPE), windowed=True)),
            id="a-created-roles-entry-status",
        ),
        pytest.param(
            # A created role's own filter is for later INIT steps to name;
            # the walk starts it at its entry status.
            _installing(
                _decision(_step(REPAIR_TELESCOPE), windowed=True),
                role=Created(where=_in_status(REPAIRING)),
            ),
            id="a-created-role-starts-at-its-entry-status-not-its-filter",
        ),
        pytest.param(
            _on_a_telescope(
                None,
                _step(REPAIR_TELESCOPE),
                _decision(_step(RETURN_TELESCOPE), windowed=True),
            ),
            id="an-earlier-move-sets-the-status",
        ),
        # Either alternative may have run, so the next step may meet the
        # status either one left, whichever comes first.
        pytest.param(
            _on_a_telescope(
                _in_status(OBSERVING, REPAIRING),
                _decision(_step(REPAIR_TELESCOPE), _step(RETURN_TELESCOPE)),
                _decision(_step(RETURN_TELESCOPE), windowed=True),
            ),
            id="after-a-one-of-the-status-its-first-alternative-left",
        ),
        pytest.param(
            _on_a_telescope(
                _in_status(OBSERVING, REPAIRING),
                _decision(_step(RETURN_TELESCOPE), _step(REPAIR_TELESCOPE)),
                _decision(_step(RETURN_TELESCOPE), windowed=True),
            ),
            id="after-a-one-of-the-status-its-second-alternative-left",
        ),
    ],
)
def test_a_one_of_the_walk_gets_through_loads(intent: Intent) -> None:
    load(with_intents(intent))


def _stuck(pack: Pack) -> list[Failure]:
    """The status reachability warnings loading the pack gives, in order."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load(pack)

    return [
        warning.message.failure
        for warning in caught
        if isinstance(warning.message, PackLoadWarning)
        and warning.message.failure.check is Check.STATUS_REACHES_TERMINAL
    ]


def _warning(status: ValueClass) -> Failure:
    """The reachability warning for a telescope status."""

    return Failure(Check.STATUS_REACHES_TERMINAL, (TELESCOPE, str(status)))


def _never_walked(action_type: str) -> Intent:
    """An intent using the move only on a stored telescope, which it can't."""

    # The observatory's move, so its logbook states it, as `_with_only` needs.
    step = replace(_step(action_type), initiator=OBSERVATORY.name)

    return Intent(
        f"{action_type.lower()}_stored",
        roles={SCOPE: Existing(TELESCOPE, _in_status(STORED))},
        steps=(step,),
    )


RETIRE_IN_USE = Intent(
    "retire_in_use",
    roles={SCOPE: Existing(TELESCOPE, _in_status(OBSERVING))},
    steps=(_step(RETIRE_TELESCOPE),),
)


def test_two_statuses_moved_between_with_no_way_out_warn_once_each() -> None:
    # The decision can only bring the telescope back, and no retire is ever
    # walked.
    repair_and_return = replace(
        REPAIR_OR_RETIRE,
        steps=(
            REPAIR_STEP,
            replace(DECISION_STEP, alternatives=(RETURN_AND_ATTACH,)),
        ),
    )
    pack = with_intents(repair_and_return, _never_walked(RETIRE_TELESCOPE))

    assert _stuck(pack) == [_warning(OBSERVING), _warning(REPAIRING)]


def test_a_status_reached_and_never_left_warns_if_not_terminal() -> None:
    pack = _with_only(
        INSTALL,
        INSTALL_AND_REFOCUS,
        ATTACH,
        SEND_FOR_REPAIR,
        RETIRE_IN_USE,
        _never_walked(RETURN_TELESCOPE),
    )

    assert _stuck(pack) == [_warning(REPAIRING)]


def test_a_status_no_intent_reaches_gives_no_warning() -> None:
    # Repairing has no way out, but the walk never sends a telescope there.
    pack = _with_only(
        INSTALL,
        INSTALL_AND_REFOCUS,
        ATTACH,
        RETIRE_IN_USE,
        _never_walked(REPAIR_TELESCOPE),
        _never_walked(RETURN_TELESCOPE),
    )

    assert _stuck(pack) == []


def test_the_synthetic_pack_gives_no_warning() -> None:
    # Every status it reaches can be retired from, or brought back to one
    # that can.
    assert _stuck(SYNTHETIC_PACK) == []


def test_an_entry_status_counts_only_for_an_init_some_intent_uses() -> None:
    # No intent installs a telescope, so its entry status reaches nothing.
    assert BASE_PACK.behaviour is None
    assert _stuck(BASE_PACK) == []
