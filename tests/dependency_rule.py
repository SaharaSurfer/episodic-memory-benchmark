import ast
import re
from pathlib import Path
from typing import NamedTuple

from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Pack
from mbench.packs.lookup import is_pack_folder
from mbench.packs.spec import LoadedPack

WORD = re.compile(r"[A-Za-z_]\w*")
CORE = "mbench.core."
# The graph viewer, a tool outside the pipeline that may import the package.
VIEWER = "tools.graph_viewer"


class ForbiddenImport(NamedTuple):
    importer: str
    imported: str


class WrittenName(NamedTuple):
    module: str
    name: str


def declared_names(pack: LoadedPack) -> set[str]:
    """Every name the pack declares, its value classes' tags included."""

    types = pack.entity_types.values()

    return {
        *pack.entity_types,
        *(relation for t in types for relation in t.relations),
        *(
            cls.tag
            for t in types
            for cls in t.relations.values()
            if _is_packs_own(cls)
        ),
        *(link for t in types for link in t.links),
        *pack.action_types,
        *pack.role_filters,
        *pack.intents,
        *pack.actors,
        *pack.speakers,
        *pack.sources,
        pack.owner,
    }


def declared_only_names(pack: Pack) -> set[str]:
    """The names loading drops from a pack: its pools and value classes."""

    return {
        *pack.values.pools,
        *(
            rel.cls.__name__
            for block in pack.types
            for rel in block.relations.values()
            if _is_packs_own(rel.cls)
        ),
    }


def _is_packs_own(cls: type[ValueClass]) -> bool:
    """Whether the pack defines the class, rather than using the core's."""

    # A pack may give a relation a core class, whose name the core writes.
    return not cls.__module__.startswith(CORE)


def concrete_pack_imports(package_root: Path) -> list[ForbiddenImport]:
    """Imports of a concrete pack from any module outside that pack."""

    package = package_root.name
    packs_prefix = f"{package}.packs."
    forbidden: list[ForbiddenImport] = []

    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        own_pack = _concrete_pack_of(package_root, relative)
        importer, importer_package = _module_and_package(package, relative)
        tree = ast.parse(path.read_text())

        for imported in _imported_modules(tree, importer_package):
            if not imported.startswith(packs_prefix):
                continue

            pack = imported.removeprefix(packs_prefix).split(".")[0]
            if _is_concrete_pack(package_root, pack) and pack != own_pack:
                forbidden.append(ForbiddenImport(importer, imported))

    return forbidden


def imports_of(package_root: Path, module: str) -> list[ForbiddenImport]:
    """Imports of the module or its submodules from anywhere in the package."""

    package = package_root.name
    found: list[ForbiddenImport] = []

    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        importer, importer_package = _module_and_package(package, relative)
        tree = ast.parse(path.read_text())

        found.extend(
            ForbiddenImport(importer, imported)
            for imported in _imported_modules(tree, importer_package)
            if imported == module or imported.startswith(f"{module}.")
        )

    return found


def subpackage_imports(
    package_root: Path, subpackage: str, imported_subpackage: str
) -> list[ForbiddenImport]:
    """Imports, from modules in one subpackage, of another or its modules."""

    package = package_root.name
    target = f"{package}.{imported_subpackage}"
    found: list[ForbiddenImport] = []

    for path in sorted((package_root / subpackage).rglob("*.py")):
        relative = path.relative_to(package_root)
        importer, importer_package = _module_and_package(package, relative)
        tree = ast.parse(path.read_text())

        found.extend(
            ForbiddenImport(importer, imported)
            for imported in _imported_modules(tree, importer_package)
            if imported == target or imported.startswith(f"{target}.")
        )

    return found


class Parameter(NamedTuple):
    module: str
    function: str
    parameter: str


def parameters_of_type(
    package_root: Path, subpackage: str, type_name: str
) -> list[Parameter]:
    """Function parameters in the subpackage whose annotation names the type."""

    package = package_root.name
    found: list[Parameter] = []

    for path in sorted((package_root / subpackage).rglob("*.py")):
        module, _ = _module_and_package(package, path.relative_to(package_root))
        functions = (
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        )

        for function in functions:
            arguments = function.args
            parameters = [
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *filter(None, [arguments.vararg, arguments.kwarg]),
            ]
            # Read as text, so a quoted or dotted annotation counts too.
            found.extend(
                Parameter(module, function.name, argument.arg)
                for argument in parameters
                if argument.annotation is not None
                and type_name in WORD.findall(ast.unparse(argument.annotation))
            )

    return found


def _is_concrete_pack(package_root: Path, name: str) -> bool:
    """Whether `packs.<name>` is a subpackage that is not pack machinery."""

    return is_pack_folder(package_root / "packs" / name)


def _concrete_pack_of(package_root: Path, relative: Path) -> str | None:
    """The concrete pack a module belongs to, if it belongs to one."""

    parts = relative.parts
    if parts[0] != "packs" or len(parts) < 3:
        return None

    return parts[1] if _is_concrete_pack(package_root, parts[1]) else None


def pack_names_written(
    package_root: Path, names: set[str]
) -> list[WrittenName]:
    """The names as whole words in modules outside the concrete packs."""

    written: list[WrittenName] = []

    # Reading the text, not the syntax tree, finds a name wherever it is
    # written: an identifier, an attribute, inside a string or in a comment.
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        if _concrete_pack_of(package_root, relative) is not None:
            continue

        module, _ = _module_and_package(package_root.name, relative)
        words = WORD.findall(path.read_text())
        written.extend(WrittenName(module, w) for w in words if w in names)

    return written


def _module_and_package(package: str, relative: Path) -> tuple[str, list[str]]:
    """Dotted module name, and the package its relative imports resolve from."""

    parts = [package, *relative.with_suffix("").parts]

    if parts[-1] == "__init__":
        parts.pop()
        return ".".join(parts), parts

    return ".".join(parts), parts[:-1]


def _imported_modules(tree: ast.Module, package: list[str]) -> list[str]:
    """Every module the tree imports, made absolute, in source order."""

    statements = (n for n in ast.walk(tree) if isinstance(n, ast.stmt))
    in_line_order = sorted(statements, key=lambda n: (n.lineno, n.col_offset))
    modules: list[str] = []

    for node in in_line_order:
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _absolute_module(node, package)

            # `from a import b` may import the submodule `a.b`.
            modules.extend(f"{base}.{alias.name}" for alias in node.names)

    return modules


def _absolute_module(node: ast.ImportFrom, package: list[str]) -> str:
    """Full dotted name of the module a `from` import names."""

    if node.level == 0:
        return node.module or ""

    anchor = package[: len(package) - node.level + 1]
    return ".".join([*anchor, *filter(None, [node.module])])
