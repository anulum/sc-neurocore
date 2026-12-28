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
with a comment beginning "expires: " followed by its reason.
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

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_HUNK = re.compile(r"^@@ -[\d,]+ \+(\d+)(?:,(\d+))? @@")
_PAGE = re.compile(r"\.[cm]?[jt]sx?$")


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
        if keyword.arg in {
            "timeout",
            "timeout_s",
            "timeout_seconds",
            "timeout_ms",
            "close_timeout",
            "open_timeout",
        }:
            yield keyword.value
    if isinstance(node.func, ast.Attribute):
        method = node.func.attr
    elif isinstance(node.func, ast.Name):
        method = node.func.id
    else:
        return
    if method == "wait" and ast.unparse(node.func) in {"asyncio.wait", "concurrent.futures.wait"}:
        return
    if method in {"wait", "join", "result", "exception", "timeout"} and node.args:
        yield node.args[0]
    if (
        method in {"acquire", "wait_for", "wait_for_condition", "communicate", "as_completed"}
        and len(node.args) > 1
    ):
        yield node.args[1]


def _wait_defaults(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.expr]:
    """Check wait helper defaults even when some callers supply scaled arguments."""
    if not node.name.lstrip("_").startswith(("wait", "poll")):
        return
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    for arg, value in zip(positional[::-1], args.defaults[::-1], strict=False):
        if arg.arg in {"seconds", "timeout", "timeout_s", "timeout_seconds"}:
            yield value
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if (
            arg.arg in {"seconds", "timeout", "timeout_s", "timeout_seconds"}
            and default is not None
        ):
            yield default


def _candidates(nodes: list[ast.AST]) -> Iterator[ast.expr]:
    """Find timeout expressions, excluding delays between attempts."""
    for node in nodes:
        if isinstance(node, ast.Call):
            yield from _call_limits(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _wait_defaults(node)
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
) -> set[int]:
    """Resolve numeric expressions without following cycles."""
    if isinstance(value, ast.Constant) and type(value.value) in (int, float):
        return {value.lineno}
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


def _child_limits(tree: ast.Module, rows: set[int]) -> dict[int, bool]:
    """Check literal child programs with a physical source line mapping."""
    findings: dict[int, bool] = {}
    # Child interpreters receive literal programs as strings. Parse the
    # program only when its physical lines map back to the source file.
    for assignment in ast.walk(tree):
        if not isinstance(assignment, ast.Assign) or not isinstance(assignment.value, ast.Constant):
            continue
        program = assignment.value.value
        if not isinstance(program, str) or not any(
            isinstance(t, ast.Name)
            and t.id.lower().strip("_") in {"child", "service", "script", "program", "code"}
            for t in assignment.targets
        ):
            continue
        offset = assignment.value.lineno - 1
        if (
            not program.count("\n")
            or program.count("\n") != (assignment.value.end_lineno or 0) - assignment.value.lineno
        ):
            continue
        try:
            child = _python_limits(textwrap.dedent(program), {line - offset for line in rows})
        except SyntaxError:
            # Other languages and string templates are not Python programs.
            continue
        findings.update({line + offset: ok for line, ok in child.items()})
    return findings


def _python_limits(source: str, rows: set[int]) -> dict[int, bool]:
    """Map changed numeric limits to their expiry explanations."""
    tree = ast.parse(source)
    findings = _child_limits(tree, rows)
    if "expires:" not in source:
        reasons: set[int] = set()
    else:
        reasons = {
            tok.start[0]
            for tok in tokenize.generate_tokens(io.StringIO(source).readline)
            if tok.type == tokenize.COMMENT and re.match(r"#\s*expires:\s*\S", tok.string)
        }
    for nodes, constants in _scopes(tree, {}):
        for expr in _candidates(nodes):
            literal = _resolve(expr, constants)
            for line in (literal & rows) or ({expr.lineno} & rows if literal else ()):
                findings[line] = line in reasons
    return findings


def check(root: Path, base: str) -> int:
    """Check both languages and return one for violations, zero for clean changes."""
    results: dict[str, dict[int, bool]] = {}
    pages = {}
    for path, rows in changed_tests(root, base).items():
        source = (root / path).read_text(encoding="utf-8-sig")
        if path.endswith(".py"):
            results[path] = _python_limits(source, rows)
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
    print(f"{failures} unscaled limits, {exceptions} explained expiries")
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
