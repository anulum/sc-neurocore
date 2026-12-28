# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Host-aware time limits in changed tests

"""Check tracked tests with python tools/time_limit_ratchet.py --base REV.

Stage new files first. The index and working tree are compared together with
the published revision. Page checks use the Studio TypeScript installation.
A test deliberately exercising expiry may explain it on the offending line
with a comment beginning "expires: " followed by its reason. Python programs that
a test holds in strings are read as well, and a changed one that cannot be read
is named. docs/development/maintenance_tools.md lists the limits it recognises.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import textwrap
import tokenize
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_HUNK = re.compile(r"^@@ -[\d,]+ \+(\d+)(?:,(\d+))? @@")
_PAGE = re.compile(r"\.[cm]?[jt]sx?$")
_TIMEOUT = re.compile(r"(^|_)timeout(_(s|ms|sec|seconds))?$")
_IMPORT = re.compile(r"^\s*(import\s+[\w{]|from\s+[\w.{}]+\s+import\b)", re.MULTILINE)

_Point = tuple[int, int]


class _Limit(NamedTuple):
    """Where the numbers of a limit, its expression and the explanations near it stand."""

    numbers: set[_Point]
    expression: _Point
    reasons: set[_Point]


def changed_tests(root: Path, base: str) -> dict[str, set[int]]:
    """Collect only added sides of hunks, letting Git pair moves before filtering."""

    def git(*args: str) -> str:
        """Read Git output and propagate missing revisions and repository errors."""
        return subprocess.check_output(
            ["git", "-C", str(root), *args], timeout=time_limit(60)
        ).decode("utf-8", "replace")

    revision = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip()
    patch = git(
        "-c",
        "core.quotePath=false",
        "diff",
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--no-ext-diff",
        "--no-textconv",
        "-M",
        "-U0",
        revision,
        "--",
    )
    changes: dict[str, set[int]] = {}
    path = ""
    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            path = ""
        elif line.startswith("+++ ") and not path:
            name = line[4:].rstrip("\t")
            if name.startswith('"'):
                name = ast.literal_eval(name)
            if name.startswith("b/"):
                path = name[2:]
        elif path and (match := _HUNK.match(line)):
            file = Path(path)
            test_dir = bool({"tests", "__tests__", "e2e", "test"}.intersection(file.parts[:-1]))
            if (
                file.suffix == ".py"
                and (test_dir or file.name.startswith("test_") or file.name.endswith("_test.py"))
            ) or (_PAGE.search(path) and (test_dir or re.search(r"\.(test|spec)\.", file.name))):
                start = int(match[1])
                changes.setdefault(path, set()).update(range(start, start + int(match[2] or 1)))
    return {key: rows for key, rows in changes.items() if rows}


def _call_limits(node: ast.Call) -> Iterator[ast.expr]:
    """Select time arguments by keyword or known positional signature."""
    for keyword in node.keywords:
        if keyword.arg and _TIMEOUT.search(keyword.arg):
            yield keyword.value
    if isinstance(node.func, ast.Attribute):
        method = node.func.attr
    elif isinstance(node.func, ast.Name):
        method = node.func.id
    else:
        return
    if method in {"wait", "join", "result", "exception", "timeout", "settimeout"} and node.args:
        yield node.args[0]
    if (
        method
        in {"wait", "acquire", "wait_for", "wait_for_condition", "communicate", "as_completed"}
        and len(node.args) > 1
    ):
        yield node.args[1]


def _defaults(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.expr]:
    """Check the defaults of limits even when some callers supply scaled arguments."""
    waits = node.name.lstrip("_").startswith(("wait", "poll"))
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    for arg, default in (
        *zip(positional[::-1], args.defaults[::-1], strict=False),
        *zip(args.kwonlyargs, args.kw_defaults, strict=True),
    ):
        if default and (_TIMEOUT.search(arg.arg) or (waits and arg.arg == "seconds")):
            yield default


def _candidates(nodes: list[ast.AST]) -> Iterator[ast.expr]:
    """Find timeout expressions, excluding delays between attempts."""
    for node in nodes:
        if isinstance(node, ast.Call):
            yield from _call_limits(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _defaults(node)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            if isinstance(node.left, ast.Call) and ast.unparse(node.left.func).split(".")[-1] in {
                "monotonic",
                "perf_counter",
                "time",
            }:
                yield node.right
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.BinOp)
            and isinstance(node.left.op, ast.Sub)
        ):
            if isinstance(node.left.left, ast.Call) and ast.unparse(node.left.left.func).split(".")[
                -1
            ] in {"monotonic", "perf_counter", "time"}:
                yield node.comparators[0]


def _scopes(
    scope: ast.AST, outer: dict[str, ast.expr]
) -> Iterator[tuple[list[ast.AST], dict[str, ast.expr]]]:
    """Give the nodes of a module and of each function with the assignments that they see."""
    nodes = list(ast.iter_child_nodes(scope))
    functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)
        else:
            nodes.extend(ast.iter_child_nodes(node))
    # A parameter hides the assignment of the same name outside its function.
    parameters = {node.arg for node in nodes if isinstance(node, ast.arg)}
    seen = {name: value for name, value in outer.items() if name not in parameters}
    for node in nodes:
        if isinstance(node, ast.Assign):
            seen |= {
                target.id: node.value for target in node.targets if isinstance(target, ast.Name)
            }
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            seen[node.target.id] = node.value
    yield nodes, seen
    for function in functions:
        yield from _scopes(function, seen)


def _resolve(
    value: ast.expr, constants: dict[str, ast.expr], seen: tuple[str, ...] = ()
) -> set[ast.expr]:
    """Resolve numeric expressions without following cycles."""
    if isinstance(value, ast.Constant) and type(value.value) in (int, float):
        return {value}
    if isinstance(value, ast.Name) and value.id in constants and value.id not in seen:
        return _resolve(constants[value.id], constants, (*seen, value.id))
    if isinstance(value, ast.UnaryOp):
        return _resolve(value.operand, constants, seen)
    if isinstance(value, ast.IfExp):
        return _resolve(value.body, constants, seen) | _resolve(value.orelse, constants, seen)
    if isinstance(value, ast.BinOp):
        left, right = _resolve(value.left, constants, seen), _resolve(value.right, constants, seen)
        return left | right if left and right else set()
    return set()


def _strings(tree: ast.Module) -> Iterator[tuple[ast.expr, str]]:
    """Yield each string that may hold a program, with a name in place of every inserted value.

    A carriage return becomes a line feed, because the parser ends a line at both.
    """
    parts: set[ast.expr] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts.update(node.values)
            text = "".join(
                str(part.value) if isinstance(part, ast.Constant) else "_" for part in node.values
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in parts:
            text = node.value
        else:
            continue
        if "(" in text:
            yield node, text.replace("\r", "\n")


def _origins(literal: str, start: _Point) -> tuple[str, list[list[_Point]]]:
    """Read a string literal again and tell, line by line, where each character is spelled.

    A program may be written with escaped line ends, joined literals and continued lines, so
    its own line numbers say nothing about the file that holds it.
    """
    value = ""
    lines: list[list[_Point]] = [[]]
    raw = quote = ""
    depth = 0
    for token in tokenize.generate_tokens(io.StringIO(f"({literal})").readline):
        row, column = token.start
        point = (start[0] + row - 1, column + (start[1] - 1 if row == 1 else 0))
        body = token.string
        if token.type == tokenize.OP and body in {"{", "}"}:
            depth += 1 if body == "{" else -1
            if (body, depth) == ("{", 1):
                value += "_"
                lines[-1].append(point)
        if depth or token.type not in {
            tokenize.STRING,
            tokenize.FSTRING_START,
            tokenize.FSTRING_MIDDLE,
        }:
            continue
        if token.type != tokenize.FSTRING_MIDDLE:
            prefix, quote, body = re.split("(\"\"\"|'''|\"|')", body, maxsplit=1)
            raw = "r" if "r" in prefix.lower() else ""
            body = body.removesuffix(quote)
        for piece in re.findall(r"[^\n]*\n|[^\n]+", body):
            for character in ast.literal_eval(f"{raw}{quote}{piece} {quote}")[:-1]:
                character = character.replace("\r", "\n")
                value += character
                lines[-1].append(point)
                if character == "\n":
                    lines.append([])
            point = (point[0] + 1, 0)
    return value, lines


def _read(source: str) -> tuple[list[_Limit], list[range]]:
    """Find the limits of a program and of the programs it holds in strings.

    The second list gives the lines of each string that holds a program which could not be
    read, so that a report never passes over it in silence.
    """
    tree = ast.parse(source)
    lines = source.split("\n")

    def place(node: ast.expr) -> _Point:
        """Count the column in characters, where the parser counts bytes."""
        before = lines[node.lineno - 1].encode()[: node.col_offset]
        return node.lineno, len(before.decode())

    reasons: set[_Point] = set()
    if "expires:" in source:
        reasons = {
            token.start
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT and re.match(r"#\s*expires:\s*\S", token.string)
        }
    limits = [
        _Limit({place(number) for number in numbers}, place(expression), reasons)
        for nodes, constants in _scopes(tree, {})
        for expression in _candidates(nodes)
        if (numbers := _resolve(expression, constants))
    ]
    unread: list[range] = []
    for node, text in _strings(tree):
        span = range(node.lineno, (node.end_lineno or node.lineno) + 1)
        program = textwrap.dedent(text)
        try:
            inner, inner_unread = _read(program)
        except (SyntaxError, ValueError):
            if _IMPORT.search(text):
                unread.append(span)
            continue
        if inner_unread:
            unread.append(span)
        if not inner:
            continue
        value, origins = _origins(ast.get_source_segment(source, node) or "", place(node))
        if value != text:
            unread.append(span)
            continue
        origins = [
            origin[len(whole) - len(rest) :]
            for origin, whole, rest in zip(
                origins, text.split("\n"), program.split("\n"), strict=True
            )
        ]
        for limit in inner:
            row, column = limit.expression
            limits.append(
                _Limit(
                    {origins[row - 1][column] for row, column in limit.numbers},
                    origins[row - 1][column],
                    {origins[row - 1][column] for row, column in limit.reasons} | reasons,
                )
            )
    return limits, unread


def _python_limits(source: str, rows: set[int]) -> tuple[dict[int, bool], list[int]]:
    """Map changed limits to their explanations and name the changed strings not read."""
    limits, unread = _read(source)
    findings: dict[int, bool] = {}
    for numbers, expression, reasons in limits:
        explained = {row for row, _ in reasons}
        for line in ({row for row, _ in numbers} & rows) or ({expression[0]} & rows):
            findings[line] = line in explained and findings.get(line, True)
    return findings, sorted({span[0] for span in unread if rows.intersection(span)})


def check(root: Path, base: str) -> int:
    """Check both languages and return one for violations, zero for clean changes."""
    results: dict[str, dict[int, bool]] = {}
    unread: list[tuple[str, int]] = []
    pages = {}
    for path, rows in sorted(changed_tests(root, base).items()):
        source = (root / path).read_text(encoding="utf-8-sig")
        if path.endswith(".py"):
            results[path], strings = _python_limits(source, rows)
            unread += [(path, line) for line in strings]
        else:
            pages[path] = [source, sorted(rows)]
    if pages:
        output = subprocess.run(
            ["node", str(Path(__file__).with_name("page_time_limits.mjs"))],
            input=json.dumps(pages),
            text=True,
            capture_output=True,
            timeout=time_limit(90),
            check=False,
        )
        if output.returncode:
            raise ValueError(output.stderr)
        for path, items in json.loads(output.stdout).items():
            results[path] = {int(line): ok for line, ok in items.items()}
    failures = exceptions = 0
    for path, items in sorted(results.items()):
        for line, ok in sorted(items.items()):
            if ok:
                exceptions += 1
            else:
                helper = "time_limit" if path.endswith(".py") else "hostTime"
                print(f"{path}:{line}: use {helper}() for this test limit")
                failures += 1
    for path, line in unread:
        print(f"{path}:{line}: a program in this string could not be read")
    print(
        f"{failures} unscaled limits, {exceptions} explained expiries, {len(unread)} programs not read"
    )
    return int(bool(failures))


def main() -> int:
    """Run the published-base comparison and distinguish unreadable inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", type=Path, default=_ROOT)
    args = parser.parse_args()
    try:
        return check(args.root, args.base)
    except (
        OSError,
        ValueError,
        SyntaxError,
        tokenize.TokenError,
        subprocess.SubprocessError,
    ) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
