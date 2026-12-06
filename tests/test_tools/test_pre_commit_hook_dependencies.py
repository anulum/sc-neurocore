# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The hosted pre-commit job installs what its local Python hooks import

"""Every module-level import of a local Python hook is installed by the pre-commit workflow.

The hosted pre-commit workflow installs only the hash-locked files its install step names
and then runs every hook over every file. A local ``language: system`` hook that runs
``python ...`` imports its entry module and, transitively, the repository modules that
entry imports. A third-party import at module level that none of those locks pins fails the
hook with ``ModuleNotFoundError`` before it checks anything (``coverage-scope-drift`` after
``tools/coverage_scope.py`` started to import ``coverage``). A development environment that
has every package installed cannot see this, so the contract is checked statically here.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
import importlib.metadata
from pathlib import Path
import re
import shlex
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/pre-commit.yml"
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==")


def _canonical(name: str) -> str:
    """Return a distribution name in PEP 503 normal form.

    Parameters
    ----------
    name : str
        Distribution name as written.

    Returns
    -------
    str
        Lower-case name with runs of ``-``, ``_`` and ``.`` folded to ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _workflow() -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Read the hook job's Python version and the lock files its install step names.

    Returns
    -------
    tuple of (tuple of int, tuple of str)
        The ``setup-python`` version and the ``-r`` lock paths, in order.
    """
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    steps = [step for job in jobs.values() for step in job["steps"]]
    versions = [
        str(step["with"]["python-version"])
        for step in steps
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]
    installs = [
        str(step["run"])
        for step in steps
        if "pip install --require-hashes" in str(step.get("run", ""))
    ]
    assert len(versions) == 1 and len(installs) == 1, (versions, installs)
    words = shlex.split(installs[0].replace("\\\n", " "))
    locks = tuple(words[index + 1] for index, word in enumerate(words) if word == "-r")
    assert locks, installs[0]
    return tuple(int(part) for part in versions[0].split(".")), locks


def _pinned(locks: tuple[str, ...]) -> set[str]:
    """Return the canonical names of every distribution the lock files pin.

    Parameters
    ----------
    locks : tuple of str
        Repository-relative lock files.

    Returns
    -------
    set of str
        Canonical distribution names.
    """
    names: set[str] = set()
    for lock in locks:
        for line in (ROOT / lock).read_text(encoding="utf-8").splitlines():
            match = _PIN.match(line)
            if match:
                names.add(_canonical(match.group(1)))
    return names


def _version_gate(test: ast.expr, version: tuple[int, ...]) -> bool | None:
    """Evaluate an ``if`` test that compares ``sys.version_info`` with a tuple.

    Parameters
    ----------
    test : ast.expr
        The ``if`` statement's test.
    version : tuple of int
        Interpreter version the hook runs under.

    Returns
    -------
    bool or None
        The outcome under ``version``, or None when the test is anything else.
    """
    if not (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and ast.unparse(test.left) == "sys.version_info"
        and isinstance(test.comparators[0], ast.Tuple)
    ):
        return None
    bound = ast.literal_eval(test.comparators[0])
    operations = {
        ast.GtE: lambda a, b: a >= b,
        ast.Gt: lambda a, b: a > b,
        ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b,
    }
    operation = operations.get(type(test.ops[0]))
    return None if operation is None else bool(operation(version, bound))


_IMPORT_FAILURES = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _catches_import_failure(handler: ast.ExceptHandler) -> bool:
    """Tell whether an ``except`` clause catches a failed import.

    Parameters
    ----------
    handler : ast.ExceptHandler
        One handler of a ``try`` statement.

    Returns
    -------
    bool
        True for a bare ``except`` and for one naming ``ImportError``,
        ``ModuleNotFoundError``, ``Exception`` or ``BaseException``.
    """
    if handler.type is None:
        return True
    names = {node.id for node in ast.walk(handler.type) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(handler.type) if isinstance(node, ast.Attribute)}
    return bool(names & _IMPORT_FAILURES)


def _outside_stdlib(statement: ast.Import | ast.ImportFrom) -> bool:
    """Tell whether an import names a module outside the standard library.

    Parameters
    ----------
    statement : ast.Import or ast.ImportFrom
        One import statement.

    Returns
    -------
    bool
        True for a relative import and for any top-level name the standard library lacks.
    """
    if isinstance(statement, ast.ImportFrom):
        if statement.level:
            return True
        return str(statement.module).split(".")[0] not in sys.stdlib_module_names
    return any(alias.name.split(".")[0] not in sys.stdlib_module_names for alias in statement.names)


def _module_level_imports(
    statements: list[ast.stmt], version: tuple[int, ...]
) -> Iterator[ast.Import | ast.ImportFrom]:
    """Yield the imports a module can run when it is imported.

    Every block that runs at import time is followed: both branches of an ``if`` (only the
    taken one for a ``sys.version_info`` comparison, only the ``else`` of
    ``if TYPE_CHECKING:``, the body of ``if not TYPE_CHECKING:``), the body, ``else`` and
    ``finally`` of a ``try``, the bodies of ``with``, ``for`` and ``while``, and a class
    body, which runs when the class is defined. The body of a ``try`` whose handler catches
    a failed import is left out, since the hook survives its failure; that handler's own
    imports are followed whenever the guarded body imports anything outside the standard
    library, because they then run in the hook's minimal environment. Imports inside
    functions and methods run only when called.

    Parameters
    ----------
    statements : list of ast.stmt
        A module body or a nested block of it.
    version : tuple of int
        Interpreter version the hook runs under.

    Yields
    ------
    ast.Import or ast.ImportFrom
        Each import statement that can run at import time.
    """
    for statement in statements:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            yield statement
        elif isinstance(statement, ast.If):
            test = ast.unparse(statement.test)
            if test in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
                yield from _module_level_imports(statement.orelse, version)
                continue
            if test in {"not TYPE_CHECKING", "not typing.TYPE_CHECKING"}:
                yield from _module_level_imports(statement.body, version)
                continue
            taken = _version_gate(statement.test, version)
            if taken is not False:
                yield from _module_level_imports(statement.body, version)
            if taken is not True:
                yield from _module_level_imports(statement.orelse, version)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            if any(_catches_import_failure(handler) for handler in statement.handlers):
                guarded = list(_module_level_imports(statement.body, version))
                if any(_outside_stdlib(imported) for imported in guarded):
                    for handler in statement.handlers:
                        yield from _module_level_imports(handler.body, version)
            else:
                yield from _module_level_imports(statement.body, version)
            yield from _module_level_imports(statement.orelse, version)
            yield from _module_level_imports(statement.finalbody, version)
        elif isinstance(statement, ast.ClassDef):
            yield from _module_level_imports(statement.body, version)
        elif isinstance(statement, (ast.With, ast.For, ast.While)):
            yield from _module_level_imports(statement.body, version)
            yield from _module_level_imports(getattr(statement, "orelse", []), version)


def _executed_statements(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield every statement a module runs when it is imported, outside function bodies.

    Parameters
    ----------
    statements : list of ast.stmt
        A module body or a nested block of it.

    Yields
    ------
    ast.stmt
        Each statement, then the statements of its nested blocks.
    """
    for statement in statements:
        yield statement
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            block = getattr(statement, field, None)
            if isinstance(block, list):
                yield from _executed_statements(block)
        for handler in getattr(statement, "handlers", []):
            yield from _executed_statements(handler.body)


def _path_additions(statements: list[ast.stmt], root: Path) -> list[Path]:
    """Return the import roots a module adds with ``sys.path.insert`` or ``sys.path.append``.

    Calls outside function bodies count, guarded ones included. An argument that
    names ``"src"`` adds the repository's ``src`` directory; any other adds the root.

    Parameters
    ----------
    statements : list of ast.stmt
        A module body.
    root : Path
        Repository root.

    Returns
    -------
    list of Path
        The added roots, in statement order.
    """
    added = []
    for statement in _executed_statements(statements):
        call = statement.value if isinstance(statement, ast.Expr) else None
        if not (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) in {"sys.path.insert", "sys.path.append"}
            and call.args
        ):
            continue
        literals = [
            node.value for node in ast.walk(call.args[-1]) if isinstance(node, ast.Constant)
        ]
        added.append(root / "src" if "src" in literals else root)
    return added


def _local(module: str, bases: tuple[Path, ...]) -> list[Path]:
    """Return the repository files that importing ``module`` executes.

    Parameters
    ----------
    module : str
        Dotted module name.
    bases : tuple of Path
        Import roots the hook's interpreter searches.

    Returns
    -------
    list of Path
        Parent package ``__init__`` files and the module file; empty when not local.
    """
    parts = module.split(".")
    for base in bases:
        if not ((base / parts[0]).is_dir() or (base / f"{parts[0]}.py").is_file()):
            continue
        files = []
        for depth in range(1, len(parts) + 1):
            stem = base.joinpath(*parts[:depth])
            if (stem / "__init__.py").is_file():
                files.append(stem / "__init__.py")
            elif stem.with_suffix(".py").is_file():
                files.append(stem.with_suffix(".py"))
        return files
    return []


def _relative(path: Path, statement: ast.ImportFrom) -> list[Path]:
    """Return the repository files a relative ``from`` import executes.

    Parameters
    ----------
    path : Path
        The importing file.
    statement : ast.ImportFrom
        A relative import of it.

    Returns
    -------
    list of Path
        The anchor package's ``__init__``, every package or module along the dotted name,
        and each imported name that is itself a module or a subpackage.
    """
    stem = path.parent
    for _ in range(statement.level - 1):
        stem = stem.parent
    candidates = [stem / "__init__.py"]
    for part in statement.module.split(".") if statement.module else ():
        stem = stem / part
        candidates += [stem / "__init__.py", stem.with_suffix(".py")]
    for alias in statement.names:
        candidates += [stem / f"{alias.name}.py", stem / alias.name / "__init__.py"]
    return [candidate for candidate in candidates if candidate.is_file()]


def walk(
    entries: tuple[Path, ...], bases: tuple[Path, ...], version: tuple[int, ...], root: Path = ROOT
) -> tuple[dict[str, set[str]], set[Path]]:
    """Follow entry files through the repository and collect their outside imports.

    Parameters
    ----------
    entries : tuple of Path
        The files the hook executes first, parent package ``__init__`` files included.
    bases : tuple of Path
        Import roots the hook's interpreter searches, first match wins. A followed module
        that inserts into ``sys.path`` outside a function adds its root in front.
    version : tuple of int
        Interpreter version the hook runs under.
    root : Path, default ROOT
        Repository root the reported file names are relative to.

    Returns
    -------
    tuple of (dict of str to set of str, set of Path)
        Top-level outside import names, mapped to the repository files that import them,
        and every repository file the walk visited.
    """
    found: dict[str, set[str]] = {}
    seen: set[Path] = set()
    pending = list(reversed(entries))
    roots = list(bases)
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots[:0] = [added for added in _path_additions(tree.body, root) if added not in roots]
        for statement in _module_level_imports(tree.body, version):
            if isinstance(statement, ast.ImportFrom) and statement.level:
                pending.extend(_relative(path, statement))
                continue
            if isinstance(statement, ast.ImportFrom):
                module = str(statement.module)
                names = [module] + [f"{module}.{alias.name}" for alias in statement.names]
            else:
                names = [alias.name for alias in statement.names]
            for name in names:
                top = name.split(".")[0]
                if top in sys.stdlib_module_names:
                    continue
                files = _local(name, tuple(roots))
                if files:
                    pending.extend(files)
                elif not any(
                    (base / top).is_dir() or (base / f"{top}.py").is_file() for base in roots
                ):
                    found.setdefault(top, set()).add(path.relative_to(root).as_posix())
    return found, seen


def third_party_imports(
    entries: tuple[Path, ...], bases: tuple[Path, ...], version: tuple[int, ...], root: Path = ROOT
) -> dict[str, set[str]]:
    """Return the outside imports that the entry files reach at import time.

    Parameters
    ----------
    entries : tuple of Path
        The files the hook executes first.
    bases : tuple of Path
        Import roots the hook's interpreter searches.
    version : tuple of int
        Interpreter version the hook runs under.
    root : Path, default ROOT
        Repository root the reported file names are relative to.

    Returns
    -------
    dict of str to set of str
        Top-level import name, mapped to the repository files that import it.
    """
    return walk(entries, bases, version, root)[0]


def _providers() -> dict[str, set[str]]:
    """Map each importable top-level name to the installed distributions that ship it.

    The names come from ``top_level.txt`` when a distribution has one and otherwise from
    its installed file list, so a wheel without ``top_level.txt`` (NumPy) is mapped too.

    Returns
    -------
    dict of str to set of str
        Top-level import name, mapped to canonical distribution names.
    """
    providers: dict[str, set[str]] = {}
    for distribution in importlib.metadata.distributions():
        name = _canonical(distribution.metadata["Name"])
        declared = (distribution.read_text("top_level.txt") or "").split()
        tops = set(declared)
        if not tops:
            for file in distribution.files or ():
                head = file.parts[0]
                if len(file.parts) == 1:
                    head = head.split(".", 1)[0] if head.endswith((".py", ".so", ".pyd")) else ""
                if head.isidentifier() and head != "__pycache__":
                    tops.add(head)
        for top in tops:
            providers.setdefault(top, set()).add(name)
    return providers


def _python_hooks() -> list[dict[str, str]]:
    """Return the local system hooks whose entry runs a Python file or module.

    Returns
    -------
    list of dict of str to str
        The hooks, in configuration order.
    """
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    return [
        hook
        for repo in config["repos"]
        if repo["repo"] == "local"
        for hook in repo["hooks"]
        if hook.get("language") == "system" and str(hook["entry"]).split()[0] == "python"
    ]


def _entry(hook: dict[str, str], root: Path = ROOT) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Resolve the files a hook executes first and its interpreter's import roots.

    Parameters
    ----------
    hook : dict of str to str
        One hook of ``.pre-commit-config.yaml``.
    root : Path, default ROOT
        Repository root, the hook's working directory.

    Returns
    -------
    tuple of (tuple of Path, tuple of Path)
        For ``python -m pkg.mod``, the parent package ``__init__`` files and the module (or
        the package's ``__main__``), with the working directory as import root; for
        ``python path.py``, the script, with its own directory and the working directory.
    """
    words = shlex.split(hook["entry"])
    if words[1] == "-m":
        files = _local(words[2], (root,))
        package = root.joinpath(*words[2].split("."))
        if (package / "__init__.py").is_file():
            files.append(package / "__main__.py")
        return tuple(files), (root,)
    script = root / words[1]
    return (script,), (script.parent, root)


def test_the_workflow_names_one_interpreter_and_the_locks_it_installs() -> None:
    """The install step this contract reads is the one the workflow runs."""
    version, locks = _workflow()
    assert version[:2] == (3, 12)
    assert locks == ("requirements/pre-commit.txt", "requirements/runtime.txt")
    assert {"pre-commit", "coverage", "numpy"} <= _pinned(locks)


@pytest.mark.parametrize("hook", _python_hooks(), ids=lambda hook: hook["id"])
def test_every_local_python_hook_imports_only_what_the_workflow_installs(
    hook: dict[str, str],
) -> None:
    """A hook's module-level third-party imports are pinned by the installed locks.

    Parameters
    ----------
    hook : dict of str to str
        One local ``language: system`` hook that runs Python.
    """
    version, locks = _workflow()
    pinned = _pinned(locks)
    entries, bases = _entry(hook)
    assert entries and all(entry.is_file() for entry in entries), hook["entry"]
    providers = _providers()
    missing = {}
    for top, files in sorted(third_party_imports(entries, bases, version).items()):
        shipped = providers.get(top, set())
        assert shipped, (
            f"{hook['id']}: no installed distribution provides {top!r} ({sorted(files)})"
        )
        if not shipped & pinned:
            missing[top] = (sorted(shipped), sorted(files))
    assert not missing, f"{hook['id']}: imported at module level but not in {locks}: {missing}"


def _write(root: Path, files: dict[str, str]) -> None:
    """Write a small source tree.

    Parameters
    ----------
    root : Path
        Directory the relative names are written under.
    files : dict of str to str
        Relative file name, mapped to its text.
    """
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def test_the_walk_follows_every_block_and_package_that_runs_at_import(tmp_path: Path) -> None:
    """Imports that run at import time are found, through local packages and every block.

    Parameters
    ----------
    tmp_path : Path
        Stand-in repository root.
    """
    _write(
        tmp_path,
        {
            "src/inner/__init__.py": "import inner_dependency\n",
            "src/guarded/__init__.py": "import guarded_root_dependency\n",
            "pkg/__init__.py": "import pkg_init_dependency\n",
            "pkg/helper.py": "from . import sibling, subpkg\nimport helper_dependency\n",
            "pkg/sibling.py": "import json\nimport sibling_dependency\n",
            "pkg/subpkg/__init__.py": "import subpkg_dependency\n",
            "pkg/deep/__init__.py": "",
            "pkg/deep/mod.py": "from ..mid.leaf import value\n",
            "pkg/mid/__init__.py": "import mid_init_dependency\n",
            "pkg/mid/leaf.py": "import leaf_dependency\n",
            "entry.py": (
                "from __future__ import annotations\n"
                "import sys\n"
                "from typing import TYPE_CHECKING\n"
                "from pkg.helper import thing\n"
                "import pkg.deep.mod\n"
                'sys.path.insert(0, str(ROOT / "src"))\n'
                "from inner import value\n"
                "if TYPE_CHECKING:\n    import typing_only\nelse:\n    import runtime_else_dependency\n"
                "if not TYPE_CHECKING:\n    import not_typing_dependency\n"
                "try:\n    import optional_dependency\nexcept ImportError:\n    import fallback_dependency\n"
                "try:\n    import tomllib\nexcept ModuleNotFoundError:\n    import tomli as tomllib\n"
                "try:\n    x = 1\nexcept ValueError:\n    pass\nelse:\n    import try_else_dependency\n"
                "finally:\n    import finally_dependency\n"
                "with open(__file__) as handle:\n    import with_dependency\n"
                "if sys.version_info >= (3, 11):\n    import tomllib\nelse:\n    import old_backport\n"
                "if sys.version_info < (3, 11):\n    import other_backport\n"
                "def later():\n    import only_when_called\n"
                "class Later:\n    import class_body_dependency\n"
                "    def method(self):\n        import only_when_method_called\n"
            ),
        },
    )
    entry = (tmp_path / "entry.py",)
    expected = [
        "class_body_dependency",
        "fallback_dependency",
        "finally_dependency",
        "helper_dependency",
        "inner_dependency",
        "leaf_dependency",
        "mid_init_dependency",
        "not_typing_dependency",
        "pkg_init_dependency",
        "runtime_else_dependency",
        "sibling_dependency",
        "subpkg_dependency",
        "try_else_dependency",
        "with_dependency",
    ]
    found = third_party_imports(entry, (tmp_path,), (3, 12, 16), root=tmp_path)
    assert sorted(found) == expected
    assert found["sibling_dependency"] == {"pkg/sibling.py"}
    older = third_party_imports(entry, (tmp_path,), (3, 10, 0), root=tmp_path)
    assert sorted(older) == sorted([*expected, "old_backport", "other_backport"])


def test_guarded_path_insertions_and_module_parents_are_followed(tmp_path: Path) -> None:
    """A guarded ``sys.path`` insertion and the parent packages of ``-m`` count.

    Parameters
    ----------
    tmp_path : Path
        Stand-in repository root.
    """
    _write(
        tmp_path,
        {
            "src/inner/__init__.py": "import inner_dependency\n",
            "pkg6/__init__.py": "import pkg6_init_dependency\n",
            "pkg6/tool.py": (
                "import sys\n"
                'SRC = str(ROOT / "src")\n'
                "if SRC not in sys.path:\n"
                '    sys.path.insert(0, str(ROOT / "src"))\n'
                "import inner\n"
            ),
            "pkg7/__init__.py": "",
            "pkg7/__main__.py": "import pkg7_main_dependency\n",
            "tools/script.py": "import neighbour\n",
            "tools/neighbour.py": "import neighbour_dependency\n",
        },
    )
    entries, bases = _entry({"entry": "python -m pkg6.tool --check"}, root=tmp_path)
    assert entries == (tmp_path / "pkg6/__init__.py", tmp_path / "pkg6/tool.py")
    found = third_party_imports(entries, bases, (3, 12, 16), root=tmp_path)
    assert sorted(found) == ["inner_dependency", "pkg6_init_dependency"]
    entries, bases = _entry({"entry": "python -m pkg7"}, root=tmp_path)
    assert sorted(third_party_imports(entries, bases, (3, 12, 16), root=tmp_path)) == [
        "pkg7_main_dependency"
    ]
    entries, bases = _entry({"entry": "python tools/script.py --check"}, root=tmp_path)
    assert bases == (tmp_path / "tools", tmp_path)
    assert sorted(third_party_imports(entries, bases, (3, 12, 16), root=tmp_path)) == [
        "neighbour_dependency"
    ]
