# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generator of the Markdown API reference


"""Generate the maintained Markdown API reference from Python docstrings."""

import argparse
import ast
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

# The command is also run by filename from outside the checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.header_year import present_year, settled_text, write_settled


EXCLUDED_SOURCE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".ipynb_checkpoints",
        ".mypy_cache",
        ".nox",
        ".pixi",
        ".pytest_cache",
        ".ruff_cache",
        ".svn",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "env",
        "node_modules",
        "site",
        "venv",
    }
)


class MethodDoc(TypedDict):
    """Structured documentation extracted from a public class method."""

    name: str
    args: list[str]
    doc: str | None


class ClassDoc(TypedDict):
    """Structured documentation extracted from a public class definition."""

    name: str
    doc: str | None
    methods: list[MethodDoc]


class FunctionDoc(TypedDict):
    """Structured documentation extracted from a public module function."""

    name: str
    args: list[str]
    doc: str | None


def _is_public_name(name: str) -> bool:
    """Return whether ``name`` belongs in the public API reference."""
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def _parameter_names(arguments: ast.arguments, *, bound: bool = False) -> list[str]:
    """Preserve parameter names and kind separators, omitting a bound receiver."""
    positional_only = [arg.arg for arg in arguments.posonlyargs]
    positional = [arg.arg for arg in arguments.args]
    if bound:
        if positional_only:
            positional_only = positional_only[1:]
        elif positional:
            positional = positional[1:]

    names = positional_only + (["/"] if positional_only else []) + positional
    if arguments.vararg:
        names.append(f"*{arguments.vararg.arg}")
    elif arguments.kwonlyargs:
        names.append("*")
    names.extend(arg.arg for arg in arguments.kwonlyargs)
    if arguments.kwarg:
        names.append(f"**{arguments.kwarg.arg}")
    return names


def parse_file(filepath: str | Path) -> tuple[list[ClassDoc], list[FunctionDoc]]:
    """Extract public declarations without importing or executing their module.

    Parameters
    ----------
    filepath : str | Path
        UTF-8 Python source file to parse with the standard-library AST.

    Returns
    -------
    tuple[list[ClassDoc], list[FunctionDoc]]
        Class and function records containing docstrings and parameter names
        with Python kind separators. Bound method receivers are omitted;
        static methods retain all parameters. Defaults and annotations are
        omitted from the name-only reference.

    Notes
    -----
    File access errors propagate as ``OSError``. Invalid UTF-8 raises
    ``UnicodeError``. The parser reports invalid Python as ``SyntaxError``
    with the source path.
    """
    filepath = Path(filepath)
    tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))

    classes: list[ClassDoc] = []
    functions: list[FunctionDoc] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if not _is_public_name(node.name):
                continue
            methods: list[MethodDoc] = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if not _is_public_name(item.name):
                        continue
                    doc = ast.get_docstring(item)
                    methods.append(
                        {
                            "name": item.name,
                            "args": _parameter_names(
                                item.args,
                                bound=not any(
                                    isinstance(decorator, ast.Name)
                                    and decorator.id == "staticmethod"
                                    for decorator in item.decorator_list
                                ),
                            ),
                            "doc": doc,
                        }
                    )
            doc = ast.get_docstring(node)
            classes.append({"name": node.name, "doc": doc, "methods": methods})
        elif isinstance(node, ast.FunctionDef):
            if not _is_public_name(node.name):
                continue
            doc = ast.get_docstring(node)
            functions.append({"name": node.name, "args": _parameter_names(node.args), "doc": doc})

    return classes, functions


def _iter_source_files(src_dir: str | Path) -> list[Path]:
    src_path = Path(src_dir)
    files: list[Path] = []

    for filepath in src_path.rglob("*.py"):
        relative_parts = filepath.relative_to(src_path).parts
        if filepath.name == "__init__.py":
            continue
        if any(part in EXCLUDED_SOURCE_DIRS for part in relative_parts[:-1]):
            continue
        files.append(filepath)

    return sorted(files)


def _markdown_text(text: str) -> str:
    return text.replace("[", "&#91;").replace("]", "&#93;")


def build_markdown(src_dir: str | Path) -> str:
    """Build and return the Markdown API reference for a source directory.

    Parameters
    ----------
    src_dir : str | Path
        Root of the ``sc_neurocore`` package source tree.

    Returns
    -------
    str
        The full Markdown document, terminated by a single trailing newline.
    """
    src_path = Path(src_dir)
    year = present_year()
    md = f"""<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–{year} Miroslav Šotek. All rights reserved.
© Code 2020–{year} Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — API reference
-->

# SC-NeuroCore API Reference

"""

    for filepath in _iter_source_files(src_path):
        rel_path = filepath.relative_to(src_path)
        module_name = ".".join(rel_path.with_suffix("").parts)

        classes, functions = parse_file(filepath)

        if not classes and not functions:
            continue

        md += f"## Module `{module_name}`\n\n"

        for cls in classes:
            md += f"### Class `{cls['name']}`\n"
            if cls["doc"]:
                md += f"{_markdown_text(cls['doc'])}\n\n"

            for method in cls["methods"]:
                args = ", ".join(method["args"]).replace("*", r"\*")
                md += f"- **{method['name']}**({args})\n"
                if method["doc"]:
                    md += f"  - {_markdown_text(method['doc'].splitlines()[0])}\n"
            md += "\n"

        for func in functions:
            args = ", ".join(func["args"])
            md += f"### Function `{func['name']}({args})`\n"
            if func["doc"]:
                md += f"{_markdown_text(func['doc'])}\n\n"

        md += "---\n\n"

    return f"{md.rstrip()}\n"


def generate_markdown(src_dir: str | Path, output_file: str | Path) -> None:
    """Write the reference when the public API or its documentation has changed.

    Parameters
    ----------
    src_dir : str | Path
        Root of the package source tree.
    output_file : str | Path
        Destination in an existing directory. A page with identical content keeps its date.
    """
    output_path = Path(output_file)
    write_settled(output_path, build_markdown(src_dir))
    print(f"Generated {output_path}")


def check_markdown(src_dir: str | Path, output_file: str | Path) -> bool:
    """Return whether ``output_file`` matches freshly generated documentation.

    Parameters
    ----------
    src_dir : str | Path
        Root of the ``sc_neurocore`` package source tree.
    output_file : str | Path
        Committed page to check. A valid earlier header year is retained when the
        rest of the generated document has not changed.

    Returns
    -------
    bool
        ``True`` when the committed file exists and is byte-identical to the
        freshly generated document, ``False`` otherwise.
    """
    output_path = Path(output_file)
    if not output_path.exists():
        return False
    expected = settled_text(build_markdown(src_dir), output_path)
    return output_path.read_text(encoding="utf-8") == expected


def _default_paths() -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "src" / "sc_neurocore", repo_root / "docs" / "API_REFERENCE.md"


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate the Markdown API reference or check that it is up to date.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments (defaults to ``sys.argv``). ``--check`` verifies
        freshness without writing; the default action regenerates the file.

    Returns
    -------
    int
        Process exit code: ``0`` on success, ``1`` when ``--check`` finds the
        committed reference stale.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if docs/API_REFERENCE.md is stale instead of regenerating it.",
    )
    args = parser.parse_args(argv)

    src, out = _default_paths()
    if args.check:
        if check_markdown(src, out):
            print(f"{out} is up to date")
            return 0
        print(
            f"::error::{out} is stale; run `python scripts/generate_docs.py` and commit the result"
        )
        return 1

    generate_markdown(src, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
