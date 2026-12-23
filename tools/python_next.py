# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the next CPython can already check in this repository

"""Check the repository on a CPython that NumPy does not support yet.

``compile`` compiles every tracked Python file with the running interpreter and turns
each warning of the compiler into an error, so a deprecated construct is found before
it is removed. ``select`` prints the test modules whose imports need only packages
that are installed; they can run while NumPy and SciPy have no wheel for the
interpreter. ``compare`` reads the JUnit reports of two runs of these modules, one on a
supported interpreter and one on the next, and names every test that passes only on the
first. A test that fails on both needs something the machine lacks, so it says nothing
about the interpreter. ``.github/workflows/python-next.yml`` runs all three every week.

Usage::

    python tools/python_next.py compile
    python tools/python_next.py select tests/test_tools
    python tools/python_next.py compare supported.xml next.xml
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Iterator, Sequence
from functools import cache
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = {
    "benchmarks": "benchmarks",
    "scripts": "scripts",
    "sc_neurocore": "src/sc_neurocore",
    "tests": "tests",
    "tools": "tools",
}
"""Top-level import names that lead into this repository, and their folders."""


def tracked_sources(root: Path) -> list[Path]:
    """Return every Python file git tracks, in the order of its path.

    Parameters
    ----------
    root : Path
        Checkout to read.

    Returns
    -------
    list[Path]
        Absolute paths.
    """
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"], cwd=root, check=True, capture_output=True
    )
    return [root / name for name in listing.stdout.decode("utf-8").split("\0") if name]


def compile_problems(paths: Sequence[Path]) -> list[str]:
    """Return what the running interpreter reports while it compiles the files.

    Parameters
    ----------
    paths : Sequence[Path]
        Files to compile; nothing is executed or written.

    Returns
    -------
    list[str]
        One line per file that does not compile or that causes a warning.
    """
    problems = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for path in paths:
            try:
                compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
            except (SyntaxError, ValueError, Warning) as error:
                problems.append(f"{path}: {type(error).__name__}: {error}")
    return problems


def _module_imports(path: Path, package: tuple[str, ...]) -> Iterator[str]:
    """Yield the dotted names a file imports when it is imported, not those in its functions."""
    pending: list[ast.AST] = [ast.parse(path.read_bytes())]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join((*above, *filter(None, [node.module])))
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)
        pending.extend(ast.iter_child_nodes(node))


def _import_graph(root: Path) -> Callable[[Path], tuple[frozenset[str], frozenset[Path]]]:
    """Return a cached reader of a file's third-party names and first-party files."""
    folders = {name: root / folder for name, folder in SOURCE_ROOTS.items()}

    @cache
    def read(path: Path) -> tuple[frozenset[str], frozenset[Path]]:
        """Split the imports of one file into foreign names and files of this repository."""
        package = next(
            (name, *path.relative_to(folder).parts[:-1])
            for name, folder in folders.items()
            if path.is_relative_to(folder)
        )
        foreign, files = set(), set()
        for name in _module_imports(path, package):
            top, *parts = name.split(".")
            if top in sys.stdlib_module_names:
                continue
            if top not in folders:
                foreign.add(top)
                continue
            place = folders[top]
            candidates = [place / "__init__.py"]
            for part in parts:
                place = place / part
                candidates += [place.with_name(f"{part}.py"), place / "__init__.py"]
            files |= {candidate for candidate in candidates if candidate.is_file()}
        return frozenset(foreign), frozenset(files)

    return read


def runnable_modules(root: Path, folder: str) -> list[str]:
    """Return the test modules whose imports need only packages installed here.

    The imports are followed through the files of this repository. An import inside a
    function counts as optional: the test that needs it reports its absence itself.

    Parameters
    ----------
    root : Path
        Checkout to read.
    folder : str
        Folder below ``root`` that is searched for ``test_*.py``.

    Returns
    -------
    list[str]
        Paths relative to ``root``, sorted.
    """
    read = _import_graph(root)
    installed = cache(lambda name: find_spec(name) is not None)
    runnable = []
    for module in sorted((root / folder).rglob("test_*.py")):
        seen, pending, complete = {module}, [module], True
        while pending and complete:
            foreign, files = read(pending.pop())
            complete = all(installed(name) for name in foreign)
            pending += files - seen
            seen |= files
        if complete:
            runnable.append(module.relative_to(root).as_posix())
    return runnable


def passed_tests(report: Path) -> set[str]:
    """Return the tests a JUnit report records as passed.

    Parameters
    ----------
    report : Path
        File written by ``pytest --junitxml``.

    Returns
    -------
    set[str]
        Class name and test name of each case without a failure, an error or a skip.
    """
    from defusedxml.ElementTree import parse

    return {
        f"{case.get('classname')}::{case.get('name')}"
        for case in parse(report).iter("testcase")
        if not any(case.find(outcome) is not None for outcome in ("failure", "error", "skipped"))
    }


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    """Run one of the three checks.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command line without the program name; the process's own by default.
    root : Path, default=ROOT
        Checkout to read.

    Returns
    -------
    int
        0 when the check passes. 1 when a file does not compile cleanly, no test module
        can run, or a test passes on the supported interpreter only.
    """
    parser = argparse.ArgumentParser(description="Check the repository on the next CPython.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compile", help="compile every tracked file, warnings as errors")
    select = commands.add_parser("select", help="print the test modules that can run")
    select.add_argument("folder")
    compare = commands.add_parser("compare", help="name the tests that pass only on the first")
    compare.add_argument("supported", type=Path)
    compare.add_argument("next", type=Path)
    options = parser.parse_args(argv)
    if options.command == "compile":
        sources = tracked_sources(root)
        problems = compile_problems(sources)
        print("\n".join([*problems, f"{len(sources)} files, {len(problems)} with a problem"]))
        return int(bool(problems) or not sources)
    if options.command == "compare":
        supported = passed_tests(options.supported)
        lost = sorted(supported - passed_tests(options.next))
        print(
            "\n".join([*lost, f"{len(supported)} pass on the supported Python, {len(lost)} lost"])
        )
        return int(bool(lost) or not supported)
    modules = runnable_modules(root, options.folder)
    print("\n".join(modules))
    return int(not modules)


if __name__ == "__main__":
    raise SystemExit(main())
