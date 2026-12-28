#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Check of the imports in the documentation examples

"""Check that every ``sc_neurocore`` import in a Python example of the documentation exists.

A page that imports a class nobody wrote fails at the first line a reader copies. The check reads the
source files and imports nothing, so it needs no optional dependency. An example that Python cannot
parse, such as a bare signature, is counted and not checked.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import textwrap
from collections.abc import Iterator, Sequence
from pathlib import Path

PACKAGE = "sc_neurocore"
EXAMPLE = re.compile(
    r"^(?P<indent>[ \t]*)```(?:python|py)\b[^\n]*\n(?P<code>.*?)^(?P=indent)```",
    re.MULTILINE | re.DOTALL,
)


def module_file(source: Path, module: str) -> Path | None:
    """Return the file of a module below ``source``, or None when there is none.

    Parameters
    ----------
    source : Path
        Directory that holds the package.
    module : str
        Dotted module name.

    Returns
    -------
    Path | None
        The module's file, or the package's ``__init__.py``.
    """
    base = source.joinpath(*module.split("."))
    for path in (base / "__init__.py", base.with_suffix(".py")):
        if path.is_file():
            return path
    return None


def module_names(source: Path, module: str, known: dict[str, set[str]] | None = None) -> set[str]:
    """Return every name a module can offer, read from its source.

    Parameters
    ----------
    source : Path
        Directory that holds the package.
    module : str
        Dotted name of an existing module.
    known : dict[str, set[str]] | None, default=None
        Names of the modules read so far. A module in it is not read again, and each module read
        is added.

    Returns
    -------
    set[str]
        Names bound outside functions and classes, in any branch, with the names of a star import. A
        module with its own ``__getattr__`` may offer each of its string constants.
    """
    known = {} if known is None else known
    if module in known:
        return known[module]
    path = module_file(source, module)
    if path is None:
        return set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names: set[str] = set()
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and any(item.name == "*" for item in node.names):
            parent = package.rsplit(".", node.level - 1)[0] if node.level else ""
            names |= module_names(source, ".".join(filter(None, (parent, node.module))), known)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(item.asname or item.name).partition(".")[0] for item in node.names}
        else:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            pending.extend(ast.iter_child_nodes(node))
    if "__getattr__" in names:
        names |= {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
    known[module] = names
    return names


def package_imports(tree: ast.Module) -> Iterator[tuple[int, str, str | None]]:
    """Yield the package imports of one example that a reader always runs.

    Parameters
    ----------
    tree : ast.Module
        The parsed example.

    Yields
    ------
    tuple[int, str, str | None]
        Line in the example, module and imported name. An import below ``if`` or ``try`` is left out,
        since the example says itself that the name can be missing.
    """
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == PACKAGE:
            for item in node.names:
                yield node.lineno, node.module or "", item.name
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == PACKAGE:
                    yield node.lineno, item.name, None


def missing_imports(
    text: str, source: Path, known: dict[str, set[str]] | None = None
) -> tuple[list[tuple[int, str]], int]:
    """Return the imports of one page that do not exist, and the number of unchecked examples.

    Parameters
    ----------
    text : str
        The Markdown page.
    source : Path
        Directory that holds the package.
    known : dict[str, set[str]] | None, default=None
        Names of the modules read for earlier pages, so that each module is read once.

    Returns
    -------
    tuple[list[tuple[int, str]], int]
        Line on the page and dotted name of each missing import, then how many examples Python could
        not parse.
    """
    known = {} if known is None else known
    missing: list[tuple[int, str]] = []
    unparsed = 0
    for example in EXAMPLE.finditer(text):
        first = text.count("\n", 0, example.start("code"))
        try:
            tree = ast.parse(textwrap.dedent(example["code"]))
        except SyntaxError:
            unparsed += 1
            continue
        for line, module, name in package_imports(tree):
            if module_file(source, module) is None:
                missing.append((first + line, module))
            elif name not in (None, "*") and not (
                name in module_names(source, module, known)
                or module_file(source, f"{module}.{name}")
            ):
                missing.append((first + line, f"{module}.{name}"))
    return missing, unparsed


def main(argv: Sequence[str] | None = None) -> int:
    """Check the tracked pages and print each missing import.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name.

    Returns
    -------
    int
        1 when an import does not exist or no page was found, 0 otherwise.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args(argv).root
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.md"],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    )
    pages = [name for name in listing.stdout.split("\0") if name and "CHANGELOG" not in name]
    if not pages:
        print("No Markdown page is tracked: nothing to check.")
        return 1
    found = skipped = 0
    known: dict[str, set[str]] = {}
    for page in pages:
        text = (root / page).read_text(encoding="utf-8")
        missing, unparsed = missing_imports(text, root / "src", known)
        skipped += unparsed
        found += len(missing)
        for line, name in missing:
            print(f"{page}:{line}: {name} does not exist")
    print(f"{len(pages)} pages, {found} missing imports, {skipped} examples not parsed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
