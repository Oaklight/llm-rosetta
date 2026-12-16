"""Create and check an extension folder.

An extension is the installable unit of a shim or a transport: one folder
``packages/<id>/`` that is itself a Python package, imported as
``llm_rosetta_ext.<id>``.  It holds ``plugin.yaml``, ``pyproject.toml``,
``README.md``, ``__init__.py``, the vendor manifest ``provider.yaml``, the
``llm/<format>/provider.yaml`` leaves, optional ``auth.py`` / ``quota.py`` /
``transforms.py`` sidecars, an optional ``model_utils.py`` — the reserved
filename for a model-list/id helper, at the extension package root or inside one
of its own packages — an optional ``transport/`` package and ``tests/``.

:func:`run_ext_new` writes that shape from the templates in ``_ext_template/``.
:func:`run_ext_check` validates one folder, or every ``packages/*`` under a
root, and reports what it could not check as *skipped*, never as passed.

The folder is the package, so a build writes ``build/`` and ``*.egg-info`` inside
it.  The wheel check therefore builds from a clean copy.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_rosetta.authoring.kinds import PROBLEMS
from llm_rosetta.authoring.scaffold import _render, leaf_text, vendor_manifest_text
from llm_rosetta.authoring.tree_contract import run_migrate
from llm_rosetta.contracts import IR_VERSION, SURFACE_VERSION
from llm_rosetta.contracts.extension import (
    MANIFEST_FILENAME,
    ExtensionManifest,
    ExtensionManifestInvalid,
    parse_extension_manifest,
)
from llm_rosetta.extensions import KINDS
from llm_rosetta.extensions._cli import ExtVerb
from llm_rosetta.model_vocabulary import FORMATS_BY_TYPE

#: The template this module renders.
EXT_TEMPLATE_DIR = Path(__file__).with_name("_ext_template")

#: The namespace every extension is imported under.
NAMESPACE = "llm_rosetta_ext"

#: The shape of an extension id: the vendor key and the import name.
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")

#: A command verb: what follows ``llm-rosetta <id>``.
COMMAND_VERB = re.compile(r"^[a-z][a-z0-9-]*$")

#: Names a folder under ``packages/`` cannot take: they are the repository's own.
RESERVED_IDS = frozenset(
    {"scripts", "skills", "docs", "tests", "packages", "core", "contrib"}
)

#: Files and folders that are in the folder but not in the wheel.
_NOT_SHIPPED_FILES = frozenset({"pyproject.toml", "README.md"})
_NOT_SHIPPED_DIRS = frozenset({"tests", "build", "dist", "__pycache__"})

#: The template folder every extension starts from, whatever it provides.
BASE_KIND = "base"


class ExtensionScaffoldError(ValueError):
    """The inputs of ``ext new`` cannot make an extension."""


def chat_formats() -> tuple[str, ...]:
    """Return the chat formats the catalog defines."""
    return tuple(FORMATS_BY_TYPE["llm"])


def id_problem(ext_id: str) -> str | None:
    """Say why *ext_id* cannot be an extension id, or return ``None``."""
    if not ID_PATTERN.match(ext_id):
        return (
            f"id {ext_id!r}: an id is lowercase letters, digits and underscores, "
            "and starts with a letter"
        )
    if ext_id in RESERVED_IDS:
        return f"id {ext_id!r} is reserved ({', '.join(sorted(RESERVED_IDS))})"
    return None


def distribution_name(ext_id: str) -> str:
    """Return the PyPI distribution name of extension *ext_id*."""
    return "llm-rosetta-ext-" + ext_id.replace("_", "-")


def _class_name(ext_id: str) -> str:
    return "".join(part.capitalize() for part in ext_id.split("_")) + "Transport"


def _core_floor() -> str:
    from llm_rosetta import __version__

    match = re.match(r"(\d+)\.(\d+)", __version__)
    return f"{match.group(1)}.{match.group(2)}.0" if match else __version__


def _quote(items: list[str]) -> str:
    return ", ".join(f'"{item}"' for item in items)


def _template_files(kind: str) -> list[tuple[Path, str]]:
    """List ``(template, target)`` of one template folder, found by walking it.

    The target is the template's path below the folder, without ``.tmpl``.  A
    ``.part`` file is a partial the renderer composes, not a file of the
    extension, so the walk does not see it.
    """
    root = EXT_TEMPLATE_DIR / kind
    return [
        (path, path.relative_to(root).as_posix()[: -len(".tmpl")])
        for path in sorted(root.rglob("*.tmpl"))
    ]


def _partial(kind: str, name: str, values: dict[str, str]) -> str:
    return _render((EXT_TEMPLATE_DIR / kind / name).read_text(encoding="utf-8"), values)


def package_data(targets: Collection[str]) -> list[str]:
    """Return the package-data entries a tree needs, from the files it has.

    ``.py`` files in a package folder ship by themselves; every other file, and
    a ``.py`` in a folder with no ``__init__.py`` (a shim leaf is not a package),
    is listed.  The tree decides, so a shape the template does not know needs no
    edit here.
    """
    packages = {""} | {
        target[: -len("/__init__.py")]
        for target in targets
        if target.endswith("/__init__.py")
    }
    return sorted(
        target
        for target in targets
        if not target.startswith("tests/")
        and target not in _NOT_SHIPPED_FILES
        and target != "__init__.py"
        and (not target.endswith(".py") or target.rpartition("/")[0] not in packages)
    )


#: Where the shim kind's files sit in the extension folder: the folder is the
#: one vendor, so its manifest is at the root and the first lane directly under
#: the model-type directory (the shim tree contract; ``tree_contract.py``).
_SHIM_TARGETS = ("provider.yaml", "llm/provider.yaml")


def _shim_files(values: dict[str, str]) -> dict[str, str]:
    """The vendor manifest and the first lane, from the shim tree generator.

    The generator is the one the built-in tree's scaffolder uses
    (:func:`llm_rosetta.authoring.scaffold.vendor_manifest_text` and
    :func:`~llm_rosetta.authoring.scaffold.leaf_text`), so the two cannot write
    different shapes.
    """
    return {
        "provider.yaml": vendor_manifest_text(
            values["id"],
            api_key_env=values["api_key_env"],
            group=values["id"],
            group_label=values["name"],
        ),
        "llm/provider.yaml": leaf_text(
            values["id"],
            name=values["shim"],
            model_type="llm",
            format_=values["format"],
            display_name=values["name"],
            transport=values["transport_id"] or None,
        ),
    }


def _checked_inputs(
    ext_id: str,
    provides: Sequence[str],
    format_: str | None,
    name: str | None,
    verbs: Sequence[str],
) -> tuple[tuple[str, ...], str, str, tuple[str, ...]]:
    """Validate what ``ext new`` was asked for; return kinds, format, name, verbs."""
    problem = id_problem(ext_id)
    if problem is not None:
        raise ExtensionScaffoldError(problem)
    kinds = tuple(dict.fromkeys(provides))
    if not kinds:
        raise ExtensionScaffoldError("provides is empty: name at least one kind")
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ExtensionScaffoldError(
            f"unknown kind {', '.join(map(repr, unknown))}; available: "
            + ", ".join(KINDS)
        )
    if format_ is not None and "shims" not in kinds:
        raise ExtensionScaffoldError("format applies to the shims kind, not provided")
    if verbs and "commands" not in kinds:
        raise ExtensionScaffoldError("verb applies to the commands kind, not provided")
    format_ = format_ or "chat_completions"
    if "shims" in kinds and format_ not in chat_formats():
        raise ExtensionScaffoldError(
            f"format {format_!r} is not a chat format; available: "
            + ", ".join(chat_formats())
        )
    display = name or ext_id
    if re.search(r'["\\\x00-\x1f]', display):
        raise ExtensionScaffoldError(
            "name may not contain a quote, a backslash or a control character"
        )
    verbs = tuple(dict.fromkeys(verbs)) or (("run",) if "commands" in kinds else ())
    for verb in verbs:
        if not COMMAND_VERB.match(verb):
            raise ExtensionScaffoldError(
                f"verb {verb!r}: a verb is lowercase letters, digits and "
                "hyphens, and starts with a letter"
            )
    return kinds, format_, display, verbs


def _command_values(ext_id: str, verbs: Sequence[str], values: dict[str, str]) -> None:
    """Fill the placeholders of the commands kind for *verbs*."""
    values["command_entries"] = "\n".join(
        f'    {verb}: {{ en: "Run {ext_id} {verb}." }}' for verb in verbs
    )
    values["command_mapping"] = (
        "{" + ", ".join(f'"{verb}": {verb.replace("-", "_")}' for verb in verbs) + "}"
    )
    values["command_functions"] = "".join(
        _partial(
            "commands",
            "verb.py.part",
            {**values, "command": verb, "command_function": verb.replace("-", "_")},
        )
        for verb in verbs
    )


def _provides_summary(values: dict[str, str], verbs: Sequence[str]) -> str:
    """The README's list of what the extension provides."""
    lines = []
    if values["shim"]:
        lines.append(
            f"- shim `{values['shim']}`: default base URL "
            f"`https://example.invalid/v1`, credential `{values['api_key_env']}`"
        )
    if values["transport_id"]:
        lines.append(f"- transport `{values['transport_id']}`")
    lines.extend(f"- command `llm-rosetta {values['id']} {verb}`" for verb in verbs)
    return "\n".join(lines)


def render_extension(
    ext_id: str,
    *,
    provides: Sequence[str] = ("shims",),
    format_: str | None = None,
    name: str | None = None,
    verbs: Sequence[str] = (),
) -> dict[str, str]:
    """Render the files of a new extension.

    Args:
        ext_id: The extension id.
        provides: The kinds it provides: any of ``shims``, ``transports``,
            ``commands`` (the names of the template folders and of the
            ``provides`` keys).
        format_: A chat format from the catalog, for the ``shims`` kind
            (``chat_completions`` by default).
        name: The display name; the id by default.
        verbs: The command verbs of the ``commands`` kind, so
            ``llm-rosetta <id> <verb>`` runs one (``run`` by default).

    Returns:
        The file contents, keyed by path relative to the extension folder.

    Raises:
        ExtensionScaffoldError: The id, a kind, the format or a verb is not
            acceptable, or an option names a kind that is not provided.
    """
    kinds, format_, display, verbs = _checked_inputs(
        ext_id, provides, format_, name, verbs
    )
    transport_id = ext_id if "transports" in kinds else ""
    values = {
        "id": ext_id,
        "name": display,
        "name_yaml": f'"{display}"',
        "format": format_,
        "shim": f"{ext_id}--{format_}" if "shims" in kinds else "",
        "surface": str(SURFACE_VERSION),
        "ir": str(IR_VERSION),
        "transport_id": transport_id,
        "transport_class": _class_name(ext_id) if transport_id else "",
        "api_key_env": ext_id.upper() + "_API_KEY",
        "distribution": distribution_name(ext_id),
        "core_floor": _core_floor(),
        "command": "",
        "command_function": "",
        "command_entries": "",
        "command_functions": "",
        "command_mapping": "",
        "provides": "",
        "provides_summary": "",
        "packages": "",
        "package_data": "",
    }
    if verbs:
        _command_values(ext_id, verbs, values)
    values["provides"] = "".join(
        _partial(kind, "provides.yaml.part", values) for kind in kinds
    ).rstrip("\n")
    values["provides_summary"] = _provides_summary(values, verbs)
    templates = [
        (path, target)
        for kind in (BASE_KIND, *(k for k in KINDS if k in kinds))
        for path, target in _template_files(kind)
    ]
    targets = {target for _, target in templates}
    if "shims" in kinds:
        targets |= set(_SHIM_TARGETS)
    packages = [f"{NAMESPACE}.{ext_id}"] + [
        f"{NAMESPACE}.{ext_id}." + target[: -len("/__init__.py")].replace("/", ".")
        for _, target in templates
        if target.endswith("/__init__.py") and not target.startswith("tests/")
    ]
    values["packages"] = _quote(packages)
    values["package_data"] = _quote(package_data(targets | {MANIFEST_FILENAME}))
    files = {
        target: _render(path.read_text(encoding="utf-8"), values)
        for path, target in templates
    }
    if "shims" in kinds:
        files.update(_shim_files(values))
    return files


def _split_kinds(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def run_ext_new(args: argparse.Namespace) -> int:
    """Create ``<dest>/<id>/`` from the extension template.

    Args:
        args: The parsed flags (see :func:`add_ext_arguments`).

    Returns:
        A process exit code: 0 when the folder was written.
    """
    ext_id = getattr(args, "ext_id", "") or ""
    try:
        files = render_extension(
            ext_id,
            provides=_split_kinds(getattr(args, "provides", None) or "shims"),
            format_=getattr(args, "format", None),
            name=getattr(args, "name", None),
            verbs=tuple(getattr(args, "verb", None) or ()),
        )
    except ExtensionScaffoldError as exc:
        print(f"error   {exc}", file=sys.stderr)
        return 2
    folder = Path(getattr(args, "dest", None) or "packages") / ext_id
    if folder.exists():
        print(f"error   {folder} already exists", file=sys.stderr)
        return 2
    for relative, text in files.items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote   {path}")
    print(f"\nnext: llm-rosetta ext check {folder}")
    return 0


def add_ext_arguments(parser: argparse.ArgumentParser, *, command: str = "new") -> None:
    """Register the flags of ``ext new`` or ``ext check`` on *parser*.

    Args:
        parser: The parser for the subcommand.
        command: ``"new"``, ``"check"`` or ``"migrate"``.

    Raises:
        ValueError: *command* is neither.
    """
    if command == "new":
        parser.add_argument("ext_id", help="Extension id, e.g. together")
        parser.add_argument("--name", help="Display name; default the id")
        parser.add_argument(
            "--provides",
            default="shims",
            metavar="KINDS",
            help="What the extension provides, comma separated: "
            + ", ".join(KINDS)
            + " (default shims)",
        )
        parser.add_argument(
            "--format",
            help="Chat format of the first lane, for the shims kind. Available: "
            + ", ".join(chat_formats())
            + " (default chat_completions)",
        )
        parser.add_argument(
            "--verb",
            action="append",
            metavar="VERB",
            help="A command verb, for the commands kind: 'llm-rosetta <id> VERB' "
            "runs it; repeat for several (default run)",
        )
        parser.add_argument(
            "--dest",
            default="packages",
            help="Directory the extension folder is created in",
        )
    elif command == "check":
        parser.add_argument(
            "path",
            nargs="?",
            default=".",
            help="An extension folder, or a root whose packages/* are checked",
        )
        parser.add_argument(
            "--no-build",
            dest="build",
            action="store_false",
            help="Skip the wheel build (reported as skipped)",
        )
    elif command == "migrate":
        parser.add_argument(
            "path",
            nargs="?",
            default=".",
            help="An extension folder, or a root whose packages/* are migrated",
        )
        parser.add_argument(
            "--write",
            action="store_true",
            help="Apply the moves; without it the plan is printed and nothing moves",
        )
    else:
        raise ValueError(f"unknown ext command {command!r}")


# ---------------------------------------------------------------------------
# ext check
# ---------------------------------------------------------------------------


@dataclass
class ExtCheckResult:
    """What checking one extension folder found.

    Attributes:
        problems: One sentence per defect; empty when the folder is sound.
        skipped: One sentence per check that did not run.
        notes: One sentence per advisory finding; a note never fails the check.
    """

    problems: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _toml_loader() -> Any | None:
    for module in ("tomllib", "tomli"):
        if importlib.util.find_spec(module) is not None:
            return importlib.import_module(module)
    return None


def _read_manifest(folder: Path) -> ExtensionManifest:
    from llm_rosetta._vendor.yaml import load as yaml_load

    document = yaml_load((folder / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    return parse_extension_manifest(document)


def expected_wheel_files(folder: Path) -> set[str]:
    """List the wheel members the folder should produce.

    Everything except the packaging files, ``tests/`` and build leftovers.
    """
    files: set[str] = set()
    for path in folder.rglob("*"):
        relative = path.relative_to(folder)
        if not path.is_file() or relative.parts[0] in _NOT_SHIPPED_DIRS:
            continue
        if len(relative.parts) == 1 and relative.name in _NOT_SHIPPED_FILES:
            continue
        if "__pycache__" in relative.parts or relative.suffix == ".pyc":
            continue
        if any(part.endswith(".egg-info") for part in relative.parts):
            continue
        files.add(f"{NAMESPACE}/{folder.name}/{relative.as_posix()}")
    return files


def pip_available() -> bool:
    """Whether pip can be imported in this interpreter."""
    return importlib.util.find_spec("pip") is not None


def local_backend_available() -> bool:
    """Whether this interpreter can build a wheel without fetching a backend.

    Setuptools needs ``wheel`` before 70.1; from 70.1 it carries its own
    ``bdist_wheel`` command.
    """
    if importlib.util.find_spec("setuptools") is None:
        return False
    if importlib.util.find_spec("wheel") is not None:
        return True
    try:
        return importlib.util.find_spec("setuptools.command.bdist_wheel") is not None
    except Exception:  # noqa: BLE001 - a broken setuptools is not a backend
        return False


def _wheel_members(folder: Path) -> tuple[set[str] | None, str]:
    """Build a wheel from a clean copy of *folder* and list its members.

    Returns:
        The member names and an empty string, or ``None`` and the build error.
    """
    with tempfile.TemporaryDirectory(prefix="ext-check-") as work:
        source = Path(work) / "src" / folder.name
        shutil.copytree(
            folder,
            source,
            ignore=shutil.ignore_patterns(
                "build", "dist", "*.egg-info", "__pycache__", "*.pyc"
            ),
        )
        command = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q"]
        # An offline machine cannot fetch the build backend into an isolated
        # environment; use the one already installed when there is one.
        if local_backend_available():
            command.append("--no-build-isolation")
        out = Path(work) / "out"
        command += ["-w", str(out), str(source)]
        built = subprocess.run(command, capture_output=True, text=True)
        wheels = list(out.glob("*.whl")) if out.is_dir() else []
        if built.returncode != 0 or len(wheels) != 1:
            return None, (built.stderr.strip() or built.stdout.strip())[-400:]
        with zipfile.ZipFile(wheels[0]) as archive:
            return {n for n in archive.namelist() if n.startswith(NAMESPACE + "/")}, ""


def _check_pyproject(
    folder: Path, manifest: ExtensionManifest, result: ExtCheckResult
) -> None:
    path = folder / "pyproject.toml"
    if not path.is_file():
        result.problems.append("missing pyproject.toml")
        return
    loader = _toml_loader()
    if loader is None:
        result.skipped.append(
            "pyproject.toml content: no TOML parser (Python 3.10 without tomli)"
        )
        return
    try:
        document = loader.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        result.problems.append(f"pyproject.toml does not parse: {exc}")
        return
    project = document.get("project", {})
    want = distribution_name(manifest.id)
    if project.get("name") != want:
        result.problems.append(
            f"pyproject.toml project.name is {project.get('name')!r}, expected {want!r}"
        )
    if project.get("version") != manifest.version:
        result.problems.append(
            f"pyproject.toml project.version is {project.get('version')!r}, "
            f"plugin.yaml says {manifest.version!r}"
        )
    package = f"{NAMESPACE}.{manifest.id}"
    setuptools = document.get("tool", {}).get("setuptools", {})
    if setuptools.get("package-dir", {}).get(package) != ".":
        result.problems.append(
            f"pyproject.toml tool.setuptools.package-dir must map {package!r} to '.'"
        )
    if package not in setuptools.get("packages", []):
        result.problems.append(
            f"pyproject.toml tool.setuptools.packages must list {package!r}"
        )
    entry = project.get("entry-points", {}).get("llm_rosetta.extensions", {})
    if entry.get(manifest.id) != package:
        result.problems.append(
            f"pyproject.toml must declare the entry point "
            f"llm_rosetta.extensions: {manifest.id} = {package!r}"
        )


#: A module that spells ``config.jsonc`` and also parses or writes it by hand.
#: Host state belongs to the gateway: an extension asks it through
#: ``llm-rosetta gateway config show/apply --json``.  Naming the path alone is
#: fine — that is the ``--config`` argument the gateway takes.
_CONFIG_NAME_RE = re.compile(r"""["'][^"']*config\.jsonc["']""")
_CONFIG_WRITE_RE = re.compile(
    r"""write_text|json\.dump\(|strip_jsonc|open\([^)]*["']w["']"""
)


def _check_host_state(folder: Path, result: ExtCheckResult) -> None:
    """Report a module that parses or writes the gateway's config file.

    The check is a heuristic over the extension's own Python: a module that
    both names ``config.jsonc`` and writes or strips it is handling the host's
    document itself, which the gateway alone may do.  It is advisory: a note
    is printed and the extension still passes, because a repository migrating
    its packages one at a time must not fail on the ones it has not reached.
    """
    for path in sorted(folder.rglob("*.py")):
        relative = path.relative_to(folder)
        if relative.parts and relative.parts[0] in _NOT_SHIPPED_DIRS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if _CONFIG_NAME_RE.search(text) and _CONFIG_WRITE_RE.search(text):
            result.notes.append(
                f"{relative.as_posix()}: handles config.jsonc itself; the gateway "
                "owns that file — ask it with `llm-rosetta gateway config "
                "show/apply --json`"
            )


def _check_wheel(folder: Path, build: bool, result: ExtCheckResult) -> None:
    if not build:
        result.skipped.append("wheel contents: build not requested")
        return
    if not pip_available():
        result.skipped.append("wheel contents: pip is not available")
        return
    members, error = _wheel_members(folder)
    if members is None:
        result.problems.append(f"wheel build failed: {error}")
        return
    expected = expected_wheel_files(folder)
    for missing in sorted(expected - members):
        result.problems.append(f"wheel lacks {missing}")
    for extra in sorted(members - expected):
        result.problems.append(f"wheel ships {extra}, which is not in the folder")


def check_extension(folder: Path, *, build: bool = True) -> ExtCheckResult:
    """Validate one extension folder.

    Args:
        folder: The extension folder, ``<root>/packages/<id>``.
        build: Build a wheel from a clean copy and compare its members with
            the folder.  The check is reported as skipped when pip is absent.

    Returns:
        The problems and the skipped checks.
    """
    result = ExtCheckResult()
    folder = Path(folder).resolve()
    problem = id_problem(folder.name)
    if problem is not None:
        result.problems.append(problem.replace("id ", "folder ", 1))
    if not (folder / MANIFEST_FILENAME).is_file():
        result.problems.append(f"no {MANIFEST_FILENAME}")
        return result
    try:
        manifest = _read_manifest(folder)
    except ExtensionManifestInvalid as exc:
        result.problems.extend(f"{MANIFEST_FILENAME}: {p}" for p in exc.problems)
        return result
    except Exception as exc:  # noqa: BLE001 - a malformed file is a finding
        result.problems.append(f"{MANIFEST_FILENAME} does not parse: {exc}")
        return result
    if manifest.id != folder.name:
        result.problems.append(
            f"folder is {folder.name!r} but {MANIFEST_FILENAME} declares id "
            f"{manifest.id!r}; they must be the same string"
        )
    for relative in ("README.md", "__init__.py"):
        if not (folder / relative).is_file():
            result.problems.append(f"missing {relative}")
    if not (folder / "tests").is_dir():
        result.problems.append("missing tests/")
    for kind in KINDS:
        result.problems.extend(PROBLEMS[kind](folder, manifest))
    _check_host_state(folder, result)

    _check_pyproject(folder, manifest, result)
    _check_wheel(folder, build, result)
    return result


def _targets(path: Path) -> list[Path]:
    if (path / MANIFEST_FILENAME).is_file() or not (path / "packages").is_dir():
        return [path]
    return sorted(
        p
        for p in (path / "packages").iterdir()
        if p.is_dir() and not p.name.startswith((".", "__"))
    )


def run_ext_check(
    target: str | Path | argparse.Namespace, *, build: bool | None = None
) -> int:
    """Check an extension folder, or every ``packages/*`` under a root.

    Prints one line per problem and per skipped check.

    Args:
        target: A path, or the parsed flags of ``ext check``.
        build: Build a wheel to compare its contents; the flag's value, or
            true, by default.

    Returns:
        A process exit code: 0 when no problem was found.  A skipped check does
        not change the code and is printed apart from the problems.
    """
    if isinstance(target, argparse.Namespace):
        path = Path(getattr(target, "path", ".") or ".")
        if build is None:
            build = bool(getattr(target, "build", True))
    else:
        path = Path(target)
        build = True if build is None else build
    path = path.expanduser().resolve()
    failed = 0
    for folder in _targets(path):
        result = check_extension(folder, build=build)
        for line in result.problems:
            print(f"problem {folder.name}: {line}")
        for line in result.skipped:
            print(f"skipped {folder.name}: {line}")
        for line in result.notes:
            print(f"note    {folder.name}: {line}")
        if result.problems:
            failed += 1
        else:
            print(f"ok      {folder.name}")
    return 1 if failed else 0


def run_ext_migrate(args: argparse.Namespace) -> int:
    """Move an extension's shim tree onto the contract, or print the plan.

    The folder is the one vendor of its parent
    (:func:`~llm_rosetta.authoring.tree_contract.run_migrate` with ``only``).
    A leaf at the wrong depth moves; one that cannot be moved without a guess is
    reported and left.  Nothing else changes: not ``plugin.yaml``, not the
    sidecars' contents.  A move can leave ``pyproject.toml``'s package-data
    naming the old path, which ``ext check`` finds in the wheel.

    Args:
        args: The parsed flags (see :func:`add_ext_arguments`).

    Returns:
        ``0`` when every folder had nothing to do or was migrated, ``1`` when a
        dry run found work.
    """
    path = Path(getattr(args, "path", ".") or ".").expanduser().resolve()
    write = bool(getattr(args, "write", False))
    code = 0
    for folder in _targets(path):
        code = max(code, run_migrate(folder.parent, write=write, only=folder.name))
        if write:
            print(f"then:   llm-rosetta ext check {folder}")
    return code


#: The ``ext`` actions this module supplies; ``llm_rosetta.cli`` hands them to
#: ``extensions._cli.ext_main``, so the extension package imports no dev tool.
EXT_VERBS: tuple[ExtVerb, ...] = (
    ExtVerb(
        "new",
        "Create the folder of a new extension",
        lambda parser: add_ext_arguments(parser, command="new"),
        run_ext_new,
    ),
    ExtVerb(
        "check",
        "Check an extension folder",
        lambda parser: add_ext_arguments(parser, command="check"),
        run_ext_check,
    ),
    ExtVerb(
        "migrate",
        "Move an extension's shim tree onto the contract",
        lambda parser: add_ext_arguments(parser, command="migrate"),
        run_ext_migrate,
    ),
)
