from dataclasses import replace
from pathlib import Path

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.packs.finance import PACK as FINANCE_PACK
from mbench.packs.spec import (
    Actor,
    EntityType,
    InitAction,
    LoadedIntent,
    LoadedPack,
    RoleFilter,
    Source,
    SourceKind,
)
from tests.dependency_rule import (
    VIEWER,
    ForbiddenImport,
    Parameter,
    WrittenName,
    concrete_pack_imports,
    declared_names,
    declared_only_names,
    imports_of,
    pack_names_written,
    parameters_of_type,
    subpackage_imports,
)
from tests.packs.base.pack import BASE_PACK, MIRROR_SIZES
from tests.packs.base.samplers import INSTALL_DAYS, drawing_the_install_day
from tests.packs.base.values import (
    CameraModel,
    Condition,
    LensKind,
    Magnification,
    MirrorSize,
    MountCode,
)
from tests.packs.finance.shapes import load_finance
from tests.testpack.pack import LOADED_PACK as FINANCE_SUBSET
from tests.valuegate.pack import LOADED_PACK as VALUE_GATE_FIXTURE
from tests.valuegate.pack import WickLength

# A speaker to rename, so the pack below declares the guide alone.
SPEAKER = FINANCE_SUBSET.speakers["customer"]

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "mbench"


def _write(root: Path, relative: str, source: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def _package(tmp_path: Path, core_source: str) -> Path:
    root = tmp_path / "mbench"
    _write(root, "__init__.py")
    _write(root, "core/__init__.py")
    _write(root, "core/legality.py", core_source)
    _write(root, "packs/__init__.py")
    _write(root, "packs/spec.py")
    _write(root, "packs/finance/__init__.py")
    return root


def test_no_module_outside_a_concrete_pack_imports_one() -> None:
    assert concrete_pack_imports(PACKAGE_ROOT) == []


@pytest.mark.parametrize(
    ("path", "source", "importer", "imported"),
    [
        (
            "core/legality.py",
            "import mbench.packs.finance\n",
            "mbench.core.legality",
            "mbench.packs.finance",
        ),
        (
            "core/legality.py",
            "from mbench.packs import finance\n",
            "mbench.core.legality",
            "mbench.packs.finance",
        ),
        (
            "core/legality.py",
            "from ..packs.finance import types\n",
            "mbench.core.legality",
            "mbench.packs.finance.types",
        ),
        (
            "core/legality.py",
            "from ..packs import finance\n",
            "mbench.core.legality",
            "mbench.packs.finance",
        ),
        (
            "core/__init__.py",
            "from ..packs.finance import types\n",
            "mbench.core",
            "mbench.packs.finance.types",
        ),
        (
            "core/legality.py",
            "def f() -> None:\n    import mbench.packs.finance\n",
            "mbench.core.legality",
            "mbench.packs.finance",
        ),
        (
            "config.py",
            "from .packs import finance\n",
            "mbench.config",
            "mbench.packs.finance",
        ),
    ],
    ids=[
        "absolute",
        "from_packs",
        "relative_submodule",
        "relative_from_packs",
        "relative_in_package_init",
        "nested_in_function",
        "top_level_module",
    ],
)
def test_an_import_of_a_concrete_pack_is_reported_however_written(
    tmp_path: Path, path: str, source: str, importer: str, imported: str
) -> None:
    root = _package(tmp_path, "")
    _write(root, path, source)

    assert concrete_pack_imports(root) == [ForbiddenImport(importer, imported)]


def test_importing_the_pack_machinery_is_allowed(tmp_path: Path) -> None:
    root = _package(
        tmp_path,
        "import mbench.packs\n"
        "from mbench.packs.spec import LoadedPack\n"
        "from ..packs import spec\n"
        "from mbench.packs import loader, checks\n"
        "from mbench.packs.loader import load\n"
        "import mbench.packs.checks\n"
        "from mbench.packs.checks.run import check\n",
    )
    _write(root, "packs/loader.py")
    _write(root, "packs/checks/__init__.py")
    _write(root, "packs/checks/run.py")

    assert concrete_pack_imports(root) == []


@pytest.mark.parametrize(
    ("layout", "reported"),
    [
        ("packs/lamps/__init__.py", True),
        ("packs/lamps.py", False),
        ("packs/lamps/notes.txt", False),
    ],
    ids=["subpackage", "module", "directory_without_init"],
)
def test_only_a_subpackage_of_packs_is_a_concrete_pack(
    tmp_path: Path, layout: str, reported: bool
) -> None:
    root = _package(tmp_path, "import mbench.packs.lamps\n")
    _write(root, layout)

    expected = [ForbiddenImport("mbench.core.legality", "mbench.packs.lamps")]
    assert concrete_pack_imports(root) == (expected if reported else [])


def test_a_concrete_pack_may_import_itself(tmp_path: Path) -> None:
    root = _package(tmp_path, "")
    _write(root, "packs/finance/pack.py", "from mbench.packs import finance\n")

    assert concrete_pack_imports(root) == []


def test_the_pack_machinery_importing_a_concrete_pack_is_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "")
    _write(root, "packs/loader.py", "from .finance import pack\n")

    assert concrete_pack_imports(root) == [
        ForbiddenImport("mbench.packs.loader", "mbench.packs.finance.pack")
    ]


def test_a_concrete_pack_importing_another_is_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "")
    _write(root, "packs/lamps/__init__.py")
    _write(root, "packs/finance/pack.py", "from ..lamps import types\n")

    assert concrete_pack_imports(root) == [
        ForbiddenImport("mbench.packs.finance.pack", "mbench.packs.lamps.types")
    ]


def test_nothing_in_mbench_imports_the_viewer() -> None:
    assert imports_of(PACKAGE_ROOT, VIEWER) == []


@pytest.mark.parametrize(
    ("source", "imported"),
    [
        ("import tools.graph_viewer.export\n", "tools.graph_viewer.export"),
        ("from tools import graph_viewer\n", "tools.graph_viewer"),
    ],
    ids=["a_module_of_the_viewer", "the_viewer_from_tools"],
)
def test_an_import_of_the_viewer_from_mbench_is_reported(
    tmp_path: Path, source: str, imported: str
) -> None:
    root = _package(tmp_path, source)

    assert imports_of(root, VIEWER) == [
        ForbiddenImport("mbench.core.legality", imported)
    ]


def test_a_module_merely_named_like_the_viewer_is_not_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "import tools.graph_viewers\n")

    assert imports_of(root, VIEWER) == []


# The SDK's types stay in the real client and the real batch transport, so
# the rest of the package is written against the seams' own and never changes
# with the SDK.
def test_only_the_real_seams_import_the_openrouter_sdk() -> None:
    importers = {
        found.importer for found in imports_of(PACKAGE_ROOT, "openrouter")
    }

    assert importers == {
        "mbench.core.llm_client.real_client",
        "mbench.core.llm_client.real_batch_transport",
    }


# The saved task is a document: where a batch keeps it on disk is the batch
# directory's alone.
@pytest.mark.parametrize("module", ["pathlib", "os"])
def test_the_saved_task_imports_nothing_of_paths(module: str) -> None:
    importers = {found.importer for found in imports_of(PACKAGE_ROOT, module)}

    assert "mbench.saved_task" not in importers
    # Imported elsewhere, so the check finds an import of it.
    assert importers


# A pass knows its own files: what comes after it is cleared by the run, and
# what comes before it is asked of through `Pass.before`.
@pytest.mark.parametrize(
    ("module", "named"),
    [
        # Any case, so a render file, writer or removal is found.
        ("build_pass.py", ("render", "dialogue", "remove_later")),
        ("render_pass.py", ("pass.build", ".build.done", "unbuilt")),
    ],
    ids=["the_build_names_no_render", "the_render_names_no_build"],
)
def test_a_pass_names_no_other_passs_files_or_marker(
    module: str, named: tuple[str, ...]
) -> None:
    text = (PACKAGE_ROOT / module).read_text().lower()

    assert [name for name in named if name in text] == []


def test_no_function_of_challenge_construction_takes_a_scenario_key() -> None:
    assert parameters_of_type(PACKAGE_ROOT, "challenge", "ScenarioKey") == []


# A cell carries its ChallengeSpec, so either type would hand scenario
# generation the question.
@pytest.mark.parametrize("type_name", ["ChallengeSpec", "Cell"])
def test_no_function_of_scenario_generation_takes_the_question(
    type_name: str,
) -> None:
    assert parameters_of_type(PACKAGE_ROOT, "scenario", type_name) == []


# Scenario generation can't name anything challenge construction defines,
# so it can't read the question however the question reached it.
def test_scenario_generation_imports_nothing_from_challenge_construction() -> (
    None
):
    assert subpackage_imports(PACKAGE_ROOT, "scenario", "challenge") == []


# TaskParameters is received whole by no phase; code outside the phases, such
# as the task builder or a report on the regeneration log, may hold it.
@pytest.mark.parametrize("phase", ["scenario", "challenge"])
def test_no_phase_takes_task_parameters(phase: str) -> None:
    assert parameters_of_type(PACKAGE_ROOT, phase, "TaskParameters") == []


@pytest.mark.parametrize(
    ("source", "imported"),
    [
        ("import mbench.challenge.spec\n", "mbench.challenge.spec"),
        ("from mbench import challenge\n", "mbench.challenge"),
        ("from ..challenge.spec import Mode\n", "mbench.challenge.spec.Mode"),
    ],
    ids=["absolute", "the_subpackage_from_mbench", "relative"],
)
def test_an_import_of_challenge_construction_from_scenario_is_reported(
    tmp_path: Path, source: str, imported: str
) -> None:
    root = _package(tmp_path, "")
    _write(root, "scenario/generate.py", source)

    assert subpackage_imports(root, "scenario", "challenge") == [
        ForbiddenImport("mbench.scenario.generate", imported)
    ]


def test_an_import_of_challenge_construction_elsewhere_is_not_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "import mbench.challenge.spec\n")
    _write(root, "scenario/generate.py", "import mbench.challenges\n")

    assert subpackage_imports(root, "scenario", "challenge") == []


@pytest.mark.parametrize(
    "signature",
    [
        "def build(key: ScenarioKey) -> None: ...",
        "def build(key: 'ScenarioKey') -> None: ...",
        "def build(*, key: scenario.key.ScenarioKey | None) -> None: ...",
        "class Builder:\n    def build(self, key: ScenarioKey) -> None: ...",
    ],
    ids=["plain", "quoted", "dotted_keyword_only", "a_method"],
)
def test_a_parameter_typed_as_a_scenario_key_is_reported(
    tmp_path: Path, signature: str
) -> None:
    root = _package(tmp_path, "")
    _write(root, "challenge/build.py", signature + "\n")

    assert parameters_of_type(root, "challenge", "ScenarioKey") == [
        Parameter("mbench.challenge.build", "build", "key")
    ]


def test_a_scenario_key_outside_the_subpackage_is_not_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "def build(key: ScenarioKey) -> None: ...\n")
    _write(root, "challenge/build.py", "def build(seed: int) -> None: ...\n")

    assert parameters_of_type(root, "challenge", "ScenarioKey") == []


def test_every_kind_of_name_a_pack_declares_is_listed() -> None:
    lamp = EntityType(
        "LAMP",
        relations={"wickLength": WickLength},
        links={"hangsFrom": frozenset({"LAMP"})},
    )
    pack = LoadedPack(
        entity_types={lamp.name: lamp},
        action_types={"HANG_LAMP": InitAction("HANG_LAMP", lamp.name)},
        actors={"KEEPER": Actor("KEEPER")},
        speakers={"guide": replace(SPEAKER, id="guide", represents="KEEPER")},
        sources={
            "guide": Source("guide", SourceKind.SPEAKER, authority=1),
            "lamp_log": Source("lamp_log", SourceKind.DOCUMENT, authority=1),
        },
        owner="VISITOR",
        role_filters={"LIT_LAMP": RoleFilter("LIT_LAMP", lamp.name)},
        intents={"light_lamp": LoadedIntent("light_lamp", roles={}, steps=())},
    )

    assert declared_names(pack) == {
        "LAMP",
        "wickLength",
        "wick_length",
        "hangsFrom",
        "HANG_LAMP",
        "KEEPER",
        "guide",
        "lamp_log",
        "VISITOR",
        "LIT_LAMP",
        "light_lamp",
    }


@pytest.mark.parametrize(
    "source",
    [
        "LANTERN = 1\n",
        "def f(x):\n    return x.LANTERN\n",
        'X = "LANTERN"\n',
        'X = "no such LANTERN here"\n',
        "# the LANTERN\n",
    ],
    ids=["identifier", "attribute", "string", "inside_a_string", "comment"],
)
def test_a_pack_name_is_reported_however_it_is_written(
    tmp_path: Path, source: str
) -> None:
    root = _package(tmp_path, source)

    assert pack_names_written(root, {"LANTERN"}) == [
        WrittenName("mbench.core.legality", "LANTERN")
    ]


def test_a_pack_name_in_the_pack_spec_is_reported(tmp_path: Path) -> None:
    root = _package(tmp_path, "")
    _write(root, "packs/spec.py", "LANTERN = 1\n")

    assert pack_names_written(root, {"LANTERN"}) == [
        WrittenName("mbench.packs.spec", "LANTERN")
    ]


def test_a_concrete_pack_may_write_its_own_names(tmp_path: Path) -> None:
    root = _package(tmp_path, "")
    _write(root, "packs/finance/pack.py", "LANTERN = 1\n")

    assert pack_names_written(root, {"LANTERN"}) == []


def test_a_word_merely_containing_a_pack_name_is_not_reported(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "LANTERNS = 1\n")

    assert pack_names_written(root, {"LANTERN"}) == []


def test_a_declared_pack_lists_its_pools_and_value_classes() -> None:
    assert declared_only_names(BASE_PACK) == {
        MIRROR_SIZES,
        *(
            cls.__name__
            for cls in (
                MountCode,
                LensKind,
                MirrorSize,
                Magnification,
                Condition,
                CameraModel,
            )
        ),
    }


# The core writes its own classes' names, so they are not the pack's.
def test_a_core_class_a_pack_uses_is_not_listed_as_its_name() -> None:
    lamp = EntityType("LAMP", relations={"litOn": DayOffset})
    pack = LoadedPack(
        entity_types={lamp.name: lamp},
        action_types={},
        actors={},
        speakers={},
        sources={},
        owner="VISITOR",
        role_filters={},
    )

    assert declared_names(pack) == {"LAMP", "litOn", "VISITOR"}


def test_a_core_class_a_declared_pack_uses_is_not_listed() -> None:
    pack = drawing_the_install_day(INSTALL_DAYS)

    assert declared_only_names(pack) == declared_only_names(BASE_PACK)


def _distinctive_pack_names() -> set[str]:
    names = (
        declared_names(FINANCE_SUBSET)
        | declared_names(VALUE_GATE_FIXTURE)
        | declared_names(load_finance())
        | declared_only_names(FINANCE_PACK)
    )

    # A plain word such as "kind" or "email" can mean anything in other code,
    # so finding one there says nothing about knowing the pack.
    return {n for n in names if not (n.isalpha() and n.islower())}


def test_no_pack_name_is_written_outside_a_concrete_pack() -> None:
    names = _distinctive_pack_names()

    assert pack_names_written(PACKAGE_ROOT, names) == []
