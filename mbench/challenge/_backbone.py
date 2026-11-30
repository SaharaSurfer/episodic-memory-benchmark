from dataclasses import dataclass, field

from mbench.challenge._targets import Candidate, candidates
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class Backbone:
    """The base log, folded once, and its candidates, each hops listed once."""

    log: Log
    pack: LoadedPack
    # Every listing reads it, and folding the base is the costly part.
    graph: Graph
    # Per hops, the candidates listed, by whoever asked first.
    _listed: dict[int, tuple[Candidate, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def of(cls, log: Log, pack: LoadedPack) -> "Backbone":
        """The base log's backbone, folded under the pack."""

        return cls(log, pack, fold_trace(log.records, pack))

    def listed(self, hops: int) -> tuple[Candidate, ...]:
        """Every candidate at the hops, listed the first time it is asked."""

        # A listing draws nothing, so reusing one changes no draw.
        if hops not in self._listed:
            self._listed[hops] = candidates(
                self.log, self.graph, self.pack, hops
            )

        return self._listed[hops]
