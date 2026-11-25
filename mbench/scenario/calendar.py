from mbench.config import Tiers
from mbench.core.records.seeds import fork_stream
from mbench.scenario.key import ScenarioKey


def plan_calendar(key: ScenarioKey, tiers: Tiers) -> tuple[int, ...]:
    """The tier of each session, from session 1 up."""

    # The key need not be one of the config's levels, so it is checked here.
    if not tiers.splits(key.num_sessions):
        raise ValueError(
            f"num_sessions {key.num_sessions} is not a positive multiple of "
            f"the tier mix's sum, {sum(tiers.mix)}"
        )

    # The exact multiset the mix gives, so every scenario has the same mix;
    # only the order is drawn.
    sessions_per_share = key.num_sessions // sum(tiers.mix)
    order = [
        tier
        for tier, share in enumerate(tiers.mix)
        for _ in range(share * sessions_per_share)
    ]
    fork_stream(key.seed, "calendar").shuffle(order)

    return tuple(order)
