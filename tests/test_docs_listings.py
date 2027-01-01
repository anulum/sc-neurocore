# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hold the signatures that a page lists to the source

"""Compare every listing of signatures in the documentation with the module that it names.

A page shows signatures in a ``pyi`` block, whose first line names the module. The block may leave
out members and write ``...`` for a default, and it may carry comments. What it states has to be
what the source states.

Where the first line ends with ``, excerpt``, the block shows statements out of a function. Each of
them has to be in the module, and ``...`` marks what the page leaves out.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LISTING = re.compile(r"^```pyi\n(.*?)^```$", re.M | re.S)
MODULE = re.compile(r"# (sc_neurocore(?:\.\w+)*)(, excerpt)?\n")


def named(body: list[ast.stmt]) -> dict[str, ast.stmt]:
    """Return the functions, classes and variables of a body by name.

    Parameters
    ----------
    body : list[ast.stmt]
        Statements of a module or a class.

    Returns
    -------
    dict[str, ast.stmt]
        The first statement for each name.
    """
    found: dict[str, ast.stmt] = {}
    for node in body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            found.setdefault(node.name, node)
        elif isinstance(node, ast.AnnAssign | ast.Assign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            found.setdefault(ast.unparse(target), node)
    return found


def head(node: ast.stmt) -> str:
    """Write what a listing has to state of a statement, on one line.

    Parameters
    ----------
    node : ast.stmt
        A function, a class or a variable.

    Returns
    -------
    str
        Decorators, name, parameters, types and defaults, without the body.
    """
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        node.body = [ast.Expr(ast.Constant(...))]
    if isinstance(node, ast.ClassDef):
        node.bases = [base for base in node.bases if not ast.unparse(base).startswith("_")]
    return ast.unparse(node).replace("np.ndarray[Any, Any]", "np.ndarray")


def differences(listed: list[ast.stmt], source: list[ast.stmt], owner: str = "") -> list[str]:
    """Say where a listing differs from the source.

    Parameters
    ----------
    listed : list[ast.stmt]
        Statements of the listing.
    source : list[ast.stmt]
        Statements of the module or class that it names.
    owner : str, default=""
        Name of the class with a dot, for the messages.

    Returns
    -------
    list[str]
        One sentence for each difference; empty when the listing is right.
    """
    found: list[str] = []
    real = named(source)
    for name, node in named(listed).items():
        if name not in real:
            found.append(f"{owner}{name} is not in the source")
            continue
        origin = real[name]
        if isinstance(node, ast.ClassDef) and isinstance(origin, ast.ClassDef):
            found += differences(node.body, origin.body, f"{owner}{name}.")
        stated, true = head(node), head(origin)
        pattern = (
            re.escape(stated).replace(re.escape(" = ..."), " = .+?").replace("=\\.\\.\\.", "=.+?")
        )
        if not re.fullmatch(pattern, true, re.S):
            found.append(f"{owner}{name}: the page has {stated!r}, the source {true!r}")
    return found


def left_out(node: ast.stmt) -> bool:
    """Tell whether a statement is the ``...`` of an excerpt."""
    return isinstance(node, ast.Expr) and ast.unparse(node) == "..."


def missing(excerpt: list[ast.stmt], source: list[ast.stmt]) -> list[str]:
    """Name the statements of an excerpt that the source does not hold.

    Parameters
    ----------
    excerpt : list[ast.stmt]
        Statements that the page shows.
    source : list[ast.stmt]
        Statements of the module or of the block around them.

    Returns
    -------
    list[str]
        The text of each statement that is not found; empty when all are.
    """
    found: list[str] = []
    everything = [node for top in source for node in ast.walk(top) if isinstance(node, ast.stmt)]
    for shown in excerpt:
        if left_out(shown) or any(ast.dump(shown) == ast.dump(node) for node in everything):
            continue
        body = getattr(shown, "body", [])
        same = [
            node
            for node in everything
            if body and type(node) is type(shown) and _opening(node) == _opening(shown)
        ]
        found += missing(body, same) if same else [ast.unparse(shown)]
    return found


def _opening(node: ast.stmt) -> list[str]:
    """Return what stands in front of the body of a loop, a condition or a function."""
    fields = ("target", "iter", "test", "name", "args", "returns", "items")
    return [
        ast.dump(part) if isinstance(part, ast.AST) else str(part)
        for part in (getattr(node, field, None) for field in fields)
    ]


def listings() -> list[object]:
    """Return the text of each listing, named after its page and line."""
    found: list[object] = []
    for page in sorted((ROOT / "docs").rglob("*.md")):
        if "internal" in page.parts:
            continue
        text = page.read_text(encoding="utf-8")
        for match in LISTING.finditer(text):
            place = f"{page.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}"
            found.append(pytest.param(match[1], id=place))
    return found


@pytest.mark.parametrize("listing", listings())
def test_a_listing_states_the_signatures_of_the_source(listing: str) -> None:
    """Names, parameters, types and defaults are those of the module in the first line."""
    module = MODULE.match(listing)
    assert module, "the first line names no module"
    base = ROOT.joinpath("src", *module[1].split("."))
    file = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    source = ast.parse(file.read_text(encoding="utf-8")).body
    check = missing if module[2] else differences
    assert check(ast.parse(listing).body, source) == []


SOURCE = '''
LIMIT: int = 3

@dataclass
class Report(_Private):
    """A report."""
    count: int = 0

    @property
    def share(self) -> float:
        return self.count / LIMIT

def load(path: Path, *, strict: bool = True) -> np.ndarray[Any, Any]:
    """Load."""
'''


@pytest.mark.parametrize(
    ("listing", "expected"),
    [
        ("LIMIT: int = 3", []),
        ("@dataclass\nclass Report:\n    count: int = 0  # how many", []),
        ("def load(path: Path, *, strict: bool = ...) -> np.ndarray: ...", []),
        ("class Report: ...", ["Report"]),
        ("@dataclass\nclass Report:\n    total: int = 0", ["Report.total is not in the source"]),
        ("@dataclass\nclass Report:\n    count: int = 1", ["Report.count"]),
        ("@dataclass\nclass Report:\n    def share(self) -> float: ...", ["Report.share"]),
        ("def load(path: Path, strict: bool = True) -> np.ndarray: ...", ["load"]),
        ("def save() -> None: ...", ["save is not in the source"]),
    ],
)
def test_a_listing_that_states_something_else_is_named(listing: str, expected: list[str]) -> None:
    """A wrong default, a lost decorator, a missing star and an unknown name are found."""
    found = differences(ast.parse(listing).body, ast.parse(SOURCE).body)
    assert len(found) == len(expected)
    assert all(text.startswith(start) for text, start in zip(found, expected, strict=True))


@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        ("return self.count / LIMIT", []),
        ("def share(self) -> float:\n    ...\n    return self.count / LIMIT", []),
        ("def share(self) -> int:\n    ...", ["def share(self) -> int:\n    ..."]),
        ("def share(self) -> float:\n    ...\n    return 1.0", ["return 1.0"]),
        ("return self.count", ["return self.count"]),
    ],
)
def test_an_excerpt_that_the_source_does_not_hold_is_named(
    excerpt: str, expected: list[str]
) -> None:
    """Every statement counts, also behind the mark for what is left out."""
    assert missing(ast.parse(excerpt).body, ast.parse(SOURCE).body) == expected
