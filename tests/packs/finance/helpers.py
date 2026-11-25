from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.behaviour import ACCOUNT
from mbench.packs.finance.world import HAS_STATUS
from mbench.packs.spec import LoadedRole, RoleFilter
from tests.core.world import World, created_id

SEEDS = range(20)

# Spelled out, not imported, so a renamed actor or source fails here.
CLIENT = "CLIENT"
BANK = "BANK"
LETTER = "letter"
OPERATOR = "operator"
# The client's speaker, the source of a client step that names none.
CUSTOMER = "customer"


def created_by(world: World, factory: Factory, command: InitCommand) -> NodeId:
    """The id of the entity the command creates, its values drawn."""

    filled = factory.fill(command, world.registry)
    assert isinstance(filled, InitCommand)

    return created_id(world.accept(filled))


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
