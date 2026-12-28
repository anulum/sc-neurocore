# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exercise Studio branch measurement contracts

"""Drive the Studio branch gate on measured Python programs and the live register."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import indent

import pytest

from tools.host_limits import time_limit
from tools.studio_guard_manifest import expectations

_Clause = tuple[str, str, list[int], list[list[int]]]

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/sc_neurocore/studio/example.py"
REJECT = """    if size < 0:  # pragma: no cover - named invariant
        raise ValueError("negative size")"""
NORMALISE = """    if size is not None:  # pragma: no branch - named invariant
        size = int(size)"""
HANDLE = """    except OverflowError:  # pragma: no cover - named invariant
        return bytes()"""


def test_studio_guard_register_matches_all_sources() -> None:
    """Resolve all licensed identities and reject drift even outside the current shard."""
    actual = expectations([])
    sources = ROOT / "src/sc_neurocore/studio"
    marked = {
        path.relative_to(ROOT).as_posix()
        for path in sources.rglob("*.py")
        if " - named invariant" in path.read_text(encoding="utf-8")
    }
    assert actual.keys() == marked


def _run(
    root: Path,
    expression: str,
    change: str = "",
    *,
    fails: bool = False,
    split: bool = False,
    layout: tuple[str, str, str] = ("", REJECT, ""),
) -> subprocess.CompletedProcess[str]:
    """Measure real branch execution and invoke the gate from an isolated project root."""
    choice = "        if size == 0:\n            return b''\n" if split else ""
    prefix, rejection, suffix = layout
    program = f"""def allocate(size):
{prefix}{rejection}
{suffix}{NORMALISE}
    try:
{choice}        return bytes(size)
{HANDLE}
"""
    clauses: list[_Clause] = [
        (rejection, "if-Raise", [1], [[0, 1]]),
        (NORMALISE, "partial", [], [[0, 2]]),
        (HANDLE, "ExceptHandler", [0, 1], []),
    ]
    return _measure_program(root, program, clauses, expression, change=change, fails=fails)


def _measure_program(
    root: Path,
    program: str,
    clauses: list[_Clause],
    expression: str,
    *,
    change: str = "",
    fails: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Measure the caller with the real program and both matching registers."""
    source = root / SOURCE
    source.parent.mkdir(parents=True)
    source.write_text(program, encoding="utf-8")
    fixtures = root / "tests/fixtures"
    fixtures.mkdir(parents=True)
    shutil.copy(ROOT / "tests/studio_raw_branches.coveragerc", root / "tests")
    licensed = []
    manifest = []
    for clause, form, lines, edges in clauses:
        condition = clause.partition("#")[0].strip()
        row = {
            "path": SOURCE,
            "function": "allocate",
            "code_sha256": sha256(condition.encode()).hexdigest(),
        }
        licensed.append(row)
        manifest.append(
            dict(
                row,
                clause_sha256=sha256(clause.encode()).hexdigest(),
                form=form,
                lines=lines,
                edges=edges,
                nested_markers=[],
            )
        )
    (fixtures / "coverage_exclusions.json").write_text(
        json.dumps({"licensed": licensed}), encoding="utf-8"
    )
    (fixtures / "studio_guard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = sha256(source.read_bytes()).hexdigest()
    (root / "before").write_text(f"{digest}  {SOURCE}\n", encoding="utf-8")
    body = expression.replace("\n", "\n    ")
    (root / "test_caller.py").write_text(
        f"from example import allocate\n\ndef test_allocate():\n    {body}\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(source.parent), str(ROOT))),
        COVERAGE_FILE=str(root / ".coverage"),
        COVERAGE_RCFILE=str(root / "tests/studio_raw_branches.coveragerc"),
        STUDIO_BRANCH_SOURCES=SOURCE,
    )
    command = [sys.executable, "-m", "coverage"]
    measured = subprocess.run(
        [*command, "run", "-m", "pytest", "-q", "--junitxml=cases.xml", "test_caller.py"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(180),
    )
    assert measured.returncode == (1 if fails else 0), measured.stdout + measured.stderr
    subprocess.run(
        [*command, "combine", "."], cwd=root, env=env, check=True, timeout=time_limit(60)
    )
    if change:
        source.write_text(source.read_text(encoding="utf-8") + change, encoding="utf-8")
    return _check(root, root)


def _check(root: Path, *producers: Path) -> subprocess.CompletedProcess[str]:
    """Check only the selected producers from the same source checkout."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.studio_branch_gate",
            "--source",
            SOURCE,
            *(word for directory in producers for word in ("--producer", str(directory))),
            "--output",
            "reports",
        ],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        timeout=time_limit(90),
    )


def test_measured_header_and_both_outcomes_are_accounted_for(tmp_path: Path) -> None:
    """Separate the executed header from the uncovered rejection.

    Parameters
    ----------
    tmp_path : Path
        Empty project root.
    """
    result = _run(tmp_path, "assert allocate(2) == bytes(2)")
    assert result.returncode == 0, result.stderr
    raw, approved = (
        json.loads((tmp_path / "reports" / f"{view}.json").read_text(encoding="utf-8"))
        for view in ("raw", "approved")
    )
    for report in raw, approved:
        assert (
            report["meta"]["trace_sha256"]
            == sha256((tmp_path / "reports/trace").read_bytes()).hexdigest()
        )
        assert report["meta"]["source_sha256"] == {
            SOURCE: sha256((tmp_path / SOURCE).read_bytes()).hexdigest()
        }
    assert raw["files"][SOURCE]["missing_branches"] == [[2, 3], [4, 6]]
    assert [2, 4] in raw["files"][SOURCE]["executed_branches"]
    assert approved["files"][SOURCE]["excluded_lines"] == [2, 3, 8, 9]
    assert [4, 5] in approved["files"][SOURCE]["executed_branches"]
    assert not approved["files"][SOURCE]["missing_lines"]


_INSIDE_BRANCH = ("    if size:\n", indent(REJECT, "    "), "        size += 1\n")


@pytest.mark.parametrize(
    ("layout", "caller", "origin", "targets"),
    [
        (
            ("    if isinstance(size, str):\n        size = int(size)\n", REJECT, ""),
            "assert allocate('3') == bytes(3) and allocate(2) == bytes(2)",
            2,
            [3, 4],
        ),
        (
            (
                "    parts = size\n    total = 0\n    for size in parts:\n",
                indent(REJECT, "    "),
                "        total += size\n    size = total\n",
            ),
            "assert allocate([2, 3]) == bytes(5)",
            4,
            [5, 8],
        ),
        (
            _INSIDE_BRANCH,
            "assert allocate(0) == b'' and allocate(2) == bytes(3)",
            2,
            [3, 6],
        ),
    ],
    ids=["after-condition", "first-in-loop", "first-in-branch"],
)
def test_entering_a_guard_can_remove_a_preceding_branch(
    tmp_path: Path, layout: tuple[str, str, str], caller: str, origin: int, targets: list[int]
) -> None:
    """The raw trace proves both paths even if only one remains eligible to count."""
    result = _run(tmp_path, caller, layout=layout)
    assert result.returncode == 0, result.stderr
    raw, approved = (
        json.loads((tmp_path / "reports" / f"{view}.json").read_bytes())["files"][SOURCE]
        for view in ("raw", "approved")
    )
    assert [b for a, b in raw["executed_branches"] if a == origin] == targets
    assert len(set(targets) & set(approved["excluded_lines"])) == 1
    assert origin in approved["executed_lines"]
    assert origin not in {a for a, _ in approved["executed_branches"]}
    assert not approved["missing_branches"]
    assert approved["executed_branches"]


def test_entry_cannot_excuse_an_untested_sibling(tmp_path: Path) -> None:
    """Even when the approved view drops the decision, the raw bypass must run."""
    result = _run(tmp_path, "assert allocate(2) == bytes(3)", layout=_INSIDE_BRANCH)
    assert result.returncode == 1
    assert "extra outcomes [(2, 6)]" in result.stderr
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize(
    ("expression", "change", "reason"),
    [
        ("assert callable(allocate)", "", "untested header"),
        ("try:\n    allocate(-1)\nexcept ValueError:\n    pass\nallocate(1)", "", "raw gaps"),
        ("allocate(1)", "allocate(2)\n", "source digest mismatch"),
    ],
    ids=["uncalled", "guard-executed", "replaced-source"],
)
def test_branch_gate_refuses_unjustified_results(
    tmp_path: Path, expression: str, change: str, reason: str
) -> None:
    """Reject unsupported exemptions and reports that no longer describe their source.

    Parameters
    ----------
    tmp_path : Path
        Empty project root.
    expression : str
        Executable caller.
    change : str
        Text appended after measurement.
    reason : str
        Expected refusal.
    """
    result = _run(tmp_path, expression, change)
    assert result.returncode == 1
    assert reason in result.stderr


def test_used_exception_handler_is_no_longer_an_exemption(tmp_path: Path) -> None:
    """An actual overflow invalidates the two registered lines of its handler."""
    result = _run(tmp_path, "assert allocate(2) == bytes(2)\nassert allocate(10**30) == b''")
    assert result.returncode == 1, result.stdout
    assert "absent lines [8, 9]" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_observed_bypass_invalidates_a_partial_branch(tmp_path: Path) -> None:
    """A conditional whose two paths ran must lose its partial exemption."""
    program = f"""def allocate(size):
{NORMALISE}
    return bytes(size or 0)
"""
    result = _measure_program(
        tmp_path,
        program,
        [(NORMALISE, "partial", [], [[0, 2]])],
        "assert allocate('2') == bytes(2)\nassert allocate(None) == b''",
    )
    assert result.returncode == 1, result.stdout
    assert "absent outcomes [(2, 4)]" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_declaration_cannot_prove_execution_of_a_protected_operation(tmp_path: Path) -> None:
    """A global declaration at the registered site never executes a statement."""
    program = f"""calls = 0


def allocate(size):
    try:
        global calls
        calls += 1
        return bytes(size)
{HANDLE}
"""
    result = _measure_program(
        tmp_path,
        program,
        [(HANDLE, "ExceptHandler", [0, 1], [])],
        "import example\nassert allocate(2) == bytes(2)\nassert example.calls == 1",
    )
    assert result.returncode == 1, result.stdout
    assert "unexecuted headers [6]" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_failed_condition_cannot_excuse_both_outcomes(tmp_path: Path) -> None:
    """Comparing an object with zero raises before either registered exit is taken."""
    fallback = '    raise RuntimeError("unexpected size")  # pragma: no cover - named invariant'
    program = f"""def allocate(size):
{REJECT}
{fallback}
"""
    result = _measure_program(
        tmp_path,
        program,
        [(REJECT, "if-Raise", [1], [[0, 1]]), (fallback, "Raise", [0], [[-2, 0]])],
        "import pytest\nwith pytest.raises(TypeError):\n    allocate(object())",
    )
    assert result.returncode == 1, result.stdout
    assert "decisions without an observed exit [2]" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_excluded_executed_line_needs_an_exact_licence(tmp_path: Path) -> None:
    """A suffix can fool the coverage pattern without matching a registered marker."""
    program = """def allocate(size):
    size = int(size)  # pragma: no cover - named invariant, checked by the caller
    return bytes(size)
"""
    result = _measure_program(tmp_path, program, [], "assert allocate('3') == bytes(3)")
    assert result.returncode == 1, result.stdout
    assert "unregistered exclusions [2]" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_complete_branch_trace_cannot_hide_failed_assertions(tmp_path: Path) -> None:
    """Refuse a real pytest failure even when the caller exercised every required outcome.

    Parameters
    ----------
    tmp_path : Path
        Empty project root.
    """
    result = _run(tmp_path, "assert allocate(2) == bytes(3)", fails=True)
    assert result.returncode == 1
    assert "unsuccessful pytest run" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_only_named_successful_producers_can_complete_a_branch(tmp_path: Path) -> None:
    """An adjacent failed test must not fill the gap left by the named run."""
    root = tmp_path / "ordinary"
    failed = tmp_path / "failed"
    zero = tmp_path / "zero"
    ordinary = _run(root, "assert allocate(2) == bytes(2)", split=True)
    assert ordinary.returncode == 1 and "extra outcomes" in ordinary.stderr
    assert not (root / "reports").exists()
    bad = _run(failed, "assert allocate(0) == bytes(1)", fails=True, split=True)
    assert bad.returncode == 1 and "unsuccessful pytest run" in bad.stderr
    unnamed = _check(root, root)
    assert unnamed.returncode == 1
    assert "extra lines [8]" in unnamed.stderr
    assert "extra outcomes [(7, 8)]" in unnamed.stderr
    refused = _check(root, root, failed)
    assert refused.returncode == 1 and "unsuccessful pytest run" in refused.stderr
    assert not (root / "reports").exists()

    other = _run(zero, "assert allocate(0) == b''", split=True)
    assert other.returncode == 1 and "extra outcomes" in other.stderr
    accepted = _check(root, root, zero)
    assert accepted.returncode == 0, accepted.stderr
    raw = json.loads((root / "reports/raw.json").read_text(encoding="utf-8"))
    assert [7, 8] in raw["files"][SOURCE]["executed_branches"]
    assert [7, 9] in raw["files"][SOURCE]["executed_branches"]
    assert (zero / ".coverage").is_file()
    assert (root / ".coverage").is_file()


def test_missing_measurement_refuses_even_with_a_complete_peer(tmp_path: Path) -> None:
    """Never silently drop a producer or overwrite a previous report."""
    assert _run(tmp_path, "assert allocate(2) == bytes(2)").returncode == 0
    reports = tmp_path / "reports"
    prior = (reports / "raw.json").read_bytes()
    existing = _check(tmp_path, tmp_path)
    assert existing.returncode == 1 and "output already exists" in existing.stderr
    assert (reports / "raw.json").read_bytes() == prior
    reports.rename(tmp_path / "first")
    missing = tmp_path / "missing"
    missing.mkdir()
    for name in ("cases.xml", "before"):
        shutil.copy(tmp_path / name, missing)
    result = _check(tmp_path, tmp_path, missing)
    assert result.returncode == 1 and "missing coverage data" in result.stderr
    assert not reports.exists()

    duplicate = _check(tmp_path, tmp_path, tmp_path)
    assert duplicate.returncode == 1 and "duplicate producer" in duplicate.stderr


def test_line_only_run_cannot_contribute_branch_evidence(tmp_path: Path) -> None:
    """Even a passing run covering the right lines must have recorded branches."""
    assert _run(tmp_path, "assert allocate(2) == bytes(2)").returncode == 0
    (tmp_path / "reports").rename(tmp_path / "first")
    env = dict(
        os.environ,
        PYTHONPATH=str((tmp_path / SOURCE).parent),
        COVERAGE_FILE=str(tmp_path / ".coverage"),
        COVERAGE_RCFILE=os.devnull,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "-m",
            "pytest",
            "-q",
            "--junitxml=cases.xml",
            "test_caller.py",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=time_limit(180),
    )
    result = _check(tmp_path, tmp_path)
    assert result.returncode == 1 and "no executed branch data" in result.stderr
    assert not (tmp_path / "reports").exists()
