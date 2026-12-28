# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Resolve registered Studio branch exceptions

"""Match Studio guard clauses to the licensed markers and measured branch gaps."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

PREFIX = "src/sc_neurocore/studio/"
FIXTURES = Path("tests/fixtures")


@dataclass
class Expectations:
    """Absolute coordinates resolved from one source and its relative guard entries."""

    missing: set[int] = field(default_factory=set)
    edges: set[tuple[int, int]] = field(default_factory=set)
    headers: set[int] = field(default_factory=set)
    excluded: set[int] = field(default_factory=set)
    partial: set[int] = field(default_factory=set)


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    """Identify a licensed occurrence independently of its current line number."""
    return row["path"], row["function"], row["code_sha256"]


def _controller(node: ast.stmt, parent: ast.AST) -> int:
    """Locate a conditional exit or the fallback after the last successful case."""
    if isinstance(parent, ast.If):
        return parent.lineno
    body: list[ast.stmt] = getattr(parent, "body", [])
    index = body.index(node)
    if not index or not isinstance(body[index - 1], ast.If):
        raise ValueError("missing controlling condition")
    return body[index - 1].lineno


def _offsets(value: object) -> bool:
    """Reject booleans and floats even when Python equates them to an integer."""
    return isinstance(value, list) and all(type(offset) is int for offset in value)


def _validate_coordinates(row: dict[str, Any]) -> None:
    """Check the JSON types before a comparison can accept true as line one."""
    if not _offsets(row["lines"]) or not _offsets(row["nested_markers"]):
        raise ValueError(f"{row['path']}: expected integer offsets for lines and nested markers")
    edges = row["edges"]
    if not isinstance(edges, list) or any(not _offsets(edge) or len(edge) != 2 for edge in edges):
        raise ValueError(f"{row['path']}: expected pairs of integer offsets for edges")


def _validate_gaps(row: dict[str, Any], form: str, expected_lines: list[int], origin: int) -> None:
    """Check the allowed gaps against the actual shape before accepting any offsets."""
    edges = row["edges"]
    if form == "partial":
        if len(edges) != 1 or edges[0][0] != 0:
            raise ValueError("expected one partial outcome")
    elif edges != ([] if form == "ExceptHandler" else [[origin, expected_lines[0]]]):
        raise ValueError("guard edge differs from clause")
    if expected_lines != row["lines"]:
        raise ValueError("guard lines differ from clause")


def _record(
    result: Expectations,
    row: dict[str, Any],
    node: ast.stmt | ast.ExceptHandler,
    lines: list[str],
    parents: dict[ast.AST, ast.AST],
) -> None:
    """Verify the clause, accounting for exceptions, partial branches and nested markers."""
    start = node.lineno
    end = node.end_lineno or start
    header = start
    expected_lines = [0]
    form = type(node).__name__
    if isinstance(node, ast.If):
        form = (
            "partial"
            if "pragma: no branch" in lines[start - 1]
            else "if-" + "-".join(type(child).__name__ for child in node.body)
        )
        end = node.body[-1].end_lineno or start
        expected_lines = [] if form == "partial" else [child.lineno - start for child in node.body]
    elif isinstance(node, ast.ExceptHandler):
        owner = parents[node]
        if not isinstance(owner, ast.Try):
            raise ValueError("unexpected exception handler")
        header = owner.body[0].lineno
        expected_lines.extend(child.lineno - start for child in node.body)
    elif isinstance(node, (ast.Raise, ast.Return, ast.Continue)):
        header = _controller(node, parents[node])
    else:
        raise ValueError("unsupported guard")
    _validate_gaps(row, form, expected_lines, header - start)
    clause = lines[start - 1 : end]
    nested = [i for i, line in enumerate(clause) if i and "pragma: no" in line]
    if (
        row["form"] != form
        or row["nested_markers"] != nested
        or sha256("\n".join(clause).encode()).hexdigest() != row["clause_sha256"]
    ):
        raise ValueError(f"{row['path']}:{start} changed guard clause")
    result.headers.add(header)
    if form == "partial":
        result.partial.add(start)
    else:
        result.excluded.update(range(start, end + 1))
    result.missing.update(start + offset for offset in row["lines"])
    result.edges.update((start + left, start + right) for left, right in row["edges"])


def _resolve(path: str, entries: list[dict[str, Any]]) -> Expectations:
    """Require one location per marker in the innermost enclosing function."""
    source = Path(path).read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    pending = {_identity(row): row for row in entries}
    result = Expectations()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.stmt, ast.ExceptHandler)):
            continue
        code, _, comment = lines[node.lineno - 1].partition("#")
        if comment.strip() not in {
            "pragma: no cover - named invariant",
            "pragma: no branch - named invariant",
        }:
            continue
        parent = parents[node]
        while not isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            parent = parents[parent]
        if isinstance(parent, ast.Module):
            raise ValueError(f"{path}: guard outside a function")
        key = path, parent.name, sha256(code.strip().encode()).hexdigest()
        if key not in pending:
            raise ValueError(f"{path}:{node.lineno} duplicate or unregistered guard")
        _record(result, pending.pop(key), node, lines, parents)
    if pending:
        raise ValueError(f"{path}: stale guard entries")
    return result


def expectations(paths: list[str]) -> dict[str, Expectations]:
    """Resolve the requested files against the complete Studio register.

    Parameters
    ----------
    paths : list[str]
        Repository-relative Studio sources. An empty list audits every registered file.

    Returns
    -------
    dict[str, Expectations]
        Exact coordinates for each measured file, including files without guards.

    Raises
    ------
    ValueError
        An identity differs from the register or a source path is invalid.
    """
    manifest = json.loads((FIXTURES / "studio_guard_manifest.json").read_text(encoding="utf-8"))
    register = json.loads((FIXTURES / "coverage_exclusions.json").read_text(encoding="utf-8"))
    licensed = [_identity(r) for r in register["licensed"] if r["path"].startswith(PREFIX)]
    keys = [_identity(r) for r in manifest]
    if sorted(licensed) != sorted(keys) or len(keys) != len(set(keys)):
        raise ValueError("Studio guard register and manifest differ or contain duplicates")
    for row in manifest:
        _validate_coordinates(row)
    selected = paths or sorted({key[0] for key in keys})
    if len(set(selected)) != len(selected) or not selected:
        raise ValueError("expected distinct Studio sources")
    results = {}
    for path in selected:
        if not path.startswith(PREFIX) or not path.endswith(".py") or ".." in Path(path).parts:
            raise ValueError(f"invalid Studio source {path}")
        results[path] = _resolve(path, [row for row in manifest if row["path"] == path])
    return results
