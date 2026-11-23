from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.values.factory import Factory
from tests.core.world import World, created_id

SEEDS = range(20)


def created_by(world: World, factory: Factory, command: InitCommand) -> NodeId:
    """The id of the entity the command creates, its values drawn."""

    filled = factory.fill(command, world.registry)
    assert isinstance(filled, InitCommand)

    return created_id(world.accept(filled))
