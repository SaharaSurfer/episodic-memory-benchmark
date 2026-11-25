from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import patch

from mbench.core.values.protocol import ValueClass
from mbench.packs import checks
from mbench.packs.checks import Check, PackLoadError
from mbench.packs.declared import Behaviour, Intent, Pack
from mbench.packs.finance import PACK
from mbench.packs.finance.behaviour import (
    ACCOUNT,
    CARD_ACCOUNT_INTENTS,
    CARD_INTENTS,
    DEPOSIT_ACCOUNT_INTENTS,
    TRANSACTION_INTENTS,
)
from mbench.packs.finance.world import HAS_STATUS
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack, LoadedRole, RoleFilter
from tests.packs.base.errors import load_error

# The checks a pack with only some of its intents may fail: the ActionTypes
# and the framings the intents not yet written would add.
LATER_INTENT_CHECKS = frozenset(
    {Check.EVERY_ACTION_TYPE_USED, Check.EVERY_GRID_CELL_BUILDABLE}
)

# The finance intents written so far; each ticket adding some appends them.
INTENTS_SO_FAR = (
    DEPOSIT_ACCOUNT_INTENTS
    + CARD_ACCOUNT_INTENTS
    + CARD_INTENTS
    + TRANSACTION_INTENTS
)

# Spelled out, not imported, so a renamed actor or source fails here.
CLIENT = "CLIENT"
BANK = "BANK"
LETTER = "letter"
OPERATOR = "operator"


def filter_name(intent: str, role: str) -> str:
    """The name the loader gives the role's filter."""

    return f"{intent}.{role}"


def account_role(intent: str, account_type: str) -> LoadedRole:
    """The intent's account role, filtered under its own name."""

    return LoadedRole(account_type, filter=filter_name(intent, ACCOUNT))


def account_filter(
    intent: str,
    account_type: str,
    *,
    live: bool = False,
    statuses: frozenset[ValueClass] = frozenset(),
) -> RoleFilter:
    """The filter on the intent's account role: live, or in these statuses."""

    return RoleFilter(
        filter_name(intent, ACCOUNT),
        account_type,
        values={HAS_STATUS: statuses} if statuses else {},
        live=live,
    )


def _attached(*intents: Intent) -> Pack:
    """The finance pack with these intents as its whole behaviour."""

    return replace(PACK, behaviour=Behaviour(intents))


def partial_load_error(*intents: Intent) -> PackLoadError:
    """The error loading the pack with these intents raises."""

    return load_error(_attached(*intents))


def load_partial(*intents: Intent) -> LoadedPack:
    """The pack with these intents, loaded past the checks later ones meet."""

    # Every other check still runs on the intents, so a mistake in them
    # stops this load as it would stop the full one.
    with (
        patch.object(checks, "_unused_action_type_failures", _no_failures),
        patch.object(checks, "_grid_cell_failures", _no_failures),
    ):
        return load(_attached(*intents))


def _no_failures(_: object) -> Iterator[checks.Failure]:
    """No failure, in place of a check the partial pack can't meet yet."""

    yield from ()
