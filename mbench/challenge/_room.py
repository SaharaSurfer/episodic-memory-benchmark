from dataclasses import dataclass

from mbench.challenge._merge import SlotPoint


@dataclass(frozen=True)
class Room:
    """Where the backbone leaves a pair room for injected writes."""

    # The feasibility filter and placement both ask `sessions`, so a pair
    # the filter keeps has room at placement: the filter asks it of the
    # backbone, before any draw, and placement of the partial merged log.

    # The slot point just after the base command last writing the pair.
    last_write: SlotPoint
    # The slot point just after the base's last touch a conflict must
    # follow: the pair's, a write or a READ, or, where legality reads the
    # relation, the whole entity's, which a conflict seals.
    last_touch: SlotPoint
    # The base's sessions after the last write's that the entity starts
    # live, in order.
    live_sessions: tuple[int, ...]

    def sessions(
        self, after: SlotPoint, *, later: int, conflict: bool
    ) -> tuple[int, ...]:
        """The sessions open to a write on the pair after the point."""

        # `later` counts the writes still to follow this one, and `conflict`
        # whether the last of them all, this one if none follows, is a
        # conflict. A pair takes one write a session, and only a live entity
        # is written, so each write keeps a later live session back for each
        # write after it: where the first of n writes has a session, so has
        # each after it. The reserve counts live sessions only: a window or
        # a READ that rules out a reserved one still refuses the later write
        # at placement.
        live = tuple(s for s in self.live_sessions if s > after.session)
        if conflict:
            # A later statement would resolve the conflict, so it follows
            # the last touch too, in the latest live session at the latest.
            untouched = tuple(s for s in live if s > self.last_touch.session)
            if not untouched:
                return ()
            if later == 0:
                return untouched

        return live[: max(len(live) - later, 0)]
