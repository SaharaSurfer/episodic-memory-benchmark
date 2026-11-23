import json
from dataclasses import replace
from pathlib import Path

from mbench.packs.declared import Pack
from tests.packs.base.pack import BASE_PACK, STARGAZER


def with_persona_lines(
    folder: Path, *lines: str, pack: Pack = BASE_PACK
) -> Pack:
    """The pack, base by default, read from here with these persona lines."""

    path = folder / STARGAZER.personas
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return replace(pack, folder=folder)


def persona_line(name: str) -> str:
    """A well-formed persona line with this name."""

    return json.dumps({"name": name, "text": "Keeps a notebook."})
