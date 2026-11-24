import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Persona:
    """One line of a persona file: a speaker's name and its description."""

    name: str
    text: str


class MalformedPersonaFile(ValueError):
    """A persona file has lines that are not personas; carries every one."""

    def __init__(self, lines: tuple[int, ...]) -> None:
        """Hold the 1-based numbers of the malformed lines, and state them."""

        self.lines = lines

        super().__init__(f"malformed persona lines: {list(lines)}")


def read_personas(path: Path) -> tuple[Persona, ...]:
    """The personas of a UTF-8 file of one JSON object per line."""

    text = path.read_text(encoding="utf-8")

    personas: list[Persona] = []
    malformed: list[int] = []

    for number, line in enumerate(text.splitlines(), start=1):
        persona = _parse(line)
        if persona is None:
            malformed.append(number)
        else:
            personas.append(persona)

    if malformed:
        raise MalformedPersonaFile(tuple(malformed))

    return tuple(personas)


def _parse(line: str) -> Persona | None:
    """The line's persona, if it is a JSON object of string name and text."""

    try:
        fields = json.loads(line)
    except json.JSONDecodeError:
        return None

    if not (
        isinstance(fields, dict)
        and fields.keys() == {"name", "text"}
        and all(isinstance(field, str) for field in fields.values())
    ):
        return None

    return Persona(name=fields["name"], text=fields["text"])
