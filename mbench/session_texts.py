from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from mbench.core.records.frozen import freeze


@dataclass(frozen=True)
class SessionTexts:
    """Each session's text by its index, in index order."""

    _texts: Mapping[int, str]

    def __post_init__(self) -> None:
        """Hold a read-only copy, in index order whatever order it came in."""

        object.__setattr__(
            self, "_texts", freeze(dict(sorted(self._texts.items())))
        )

    @property
    def texts(self) -> tuple[str, ...]:
        """Every session's text, in index order."""

        return tuple(self._texts.values())

    def texts_for(self, sessions: Iterable[int]) -> tuple[str, ...]:
        """The chosen sessions' texts, in index order, exactly as held."""

        chosen = set(sessions)
        absent = chosen - self._texts.keys()
        if absent:
            raise ValueError(f"sessions {sorted(absent)} are not held")

        # Picked from the held texts, never written again, so an oracle text
        # is byte for byte the full text's lines for its sessions.
        return tuple(
            text for index, text in self._texts.items() if index in chosen
        )
