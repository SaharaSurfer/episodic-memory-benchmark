from dataclasses import replace

from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Behaviour, Intent, Pack
from mbench.packs.finance import PACK
from mbench.packs.finance.behaviour import (
    ACCOUNT,
    ASK_ABOUT,
    CARD_ACCOUNT_INTENTS,
    CARD_INTENTS,
    CASE_INTENTS,
    DEPOSIT_ACCOUNT_INTENTS,
    TRANSACTION_INTENTS,
)
from mbench.packs.finance.world import HAS_STATUS
from mbench.packs.spec import LoadedRole, RoleFilter

# Every finance intent, attached here until the pack's `PACK` carries them.
FINANCE_INTENTS = (
    DEPOSIT_ACCOUNT_INTENTS
    + CARD_ACCOUNT_INTENTS
    + CARD_INTENTS
    + TRANSACTION_INTENTS
    + CASE_INTENTS
    + (ASK_ABOUT,)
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


def attached(*intents: Intent) -> Pack:
    """The finance pack with these intents as its whole behaviour."""

    return replace(PACK, behaviour=Behaviour(intents))
