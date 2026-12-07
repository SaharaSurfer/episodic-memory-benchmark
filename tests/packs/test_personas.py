from pathlib import Path

from mbench.packs.personas import read_personas
from mbench.packs.spec import Persona


def test_a_persona_file_reads_as_its_personas_in_line_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "personas.jsonl"
    path.write_text(
        '{"name": "Vela Quist", "text": "Keeps a notebook."}\n'
        '{"name": "Oren Dask", "text": "Hums while reading."}\n',
        encoding="utf-8",
    )

    assert read_personas(path) == (
        Persona(name="Vela Quist", text="Keeps a notebook."),
        Persona(name="Oren Dask", text="Hums while reading."),
    )


def test_an_empty_persona_file_reads_as_no_personas(tmp_path: Path) -> None:
    path = tmp_path / "personas.jsonl"
    path.write_text("", encoding="utf-8")

    assert read_personas(path) == ()
