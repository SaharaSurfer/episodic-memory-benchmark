from pathlib import Path

from mbench.packs.declared import Pack, Values
from mbench.packs.finance.behaviour import BEHAVIOUR
from mbench.packs.finance.dialogue import DIALOGUE
from mbench.packs.finance.pools import POOLS
from mbench.packs.finance.samplers import INIT_SAMPLERS, STEP_SAMPLERS
from mbench.packs.finance.wording import WORDING
from mbench.packs.finance.world import TYPES

# The pack as a run finds it by name.
PACK = Pack(
    types=TYPES,
    values=Values(
        init_samplers=INIT_SAMPLERS,
        step_samplers=STEP_SAMPLERS,
        pools=POOLS,
    ),
    dialogue=DIALOGUE,
    wording=WORDING,
    folder=Path(__file__).parent,
    behaviour=BEHAVIOUR,
)
