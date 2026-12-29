# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Planned CI module membership and executed receipts

"""Exercise complete per-lane discovery, selection and execution verification."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import pytest
from tools.pytest_shard_plan import main
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[2]


def _command(*args: str) -> subprocess.CompletedProcess[bytes]:
    """Run the planner used by the repository's ordinary CI runners."""
    return subprocess.run(
        [sys.executable, "-m", "tools.pytest_shard_plan", *args],
        cwd=_ROOT,
        capture_output=True,
        check=False,
        timeout=time_limit(600),
    )


def _discover(*args: str) -> bytes:
    """Get the complete paths from the production batch runner."""
    return subprocess.run(
        ["bash", "tools/run_full_cov.sh", "--list-files", *args],
        cwd=_ROOT,
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    ).stdout


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    """Build a cold plan for the live coverage and compatibility suites."""
    full = tmp_path / "coverage.nul"
    compat = tmp_path / "compatibility.nul"
    full.write_bytes(_discover())
    compat.write_bytes(_discover("--no-cov"))
    output = tmp_path / "plan.json"
    result = _command(
        "create",
        f"--coverage-discovery={full}",
        f"--compatibility-discovery={compat}",
        "--lanes=3.11,3.12",
        "--coverage-lane=3.12",
        "--shard-count=8",
        f"--history={tmp_path / 'history'}",
        "--target-seconds=900",
        f"--output={output}",
    )
    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout.count(b"cold start") == 2
    return output


def test_live_plan_covers_each_lane_once(plan: Path) -> None:
    """Each matrix lane consumes its complete discovery exactly once."""
    for lane, options in (("3.11", ("--no-cov",)), ("3.12", ())):
        selections = []
        for index in range(1, 9):
            result = _command("select", f"--plan={plan}", f"--lane={lane}", f"--shard={index}/8")
            assert result.returncode == 0, result.stderr.decode()
            assert result.stdout.endswith(b"\0")
            selections.extend(result.stdout[:-1].split(b"\0"))
        assert sorted(selections) == sorted(_discover(*options)[:-1].split(b"\0"))


@pytest.mark.parametrize("address", ["1/7", "0/8", "9/8"])
def test_select_refuses_invalid_matrix_address(plan: Path, address: str) -> None:
    """Reject count drift and both out-of-range indices without emitting modules."""
    wrong = _command("select", f"--plan={plan}", "--lane=3.12", f"--shard={address}")
    assert wrong.returncode == 2
    assert b"disagrees with the plan" in wrong.stderr
    assert not wrong.stdout


def _verify(
    plan: Path, reports: Path, coverage_lane: str = "3.12"
) -> subprocess.CompletedProcess[bytes]:
    """Verify a plan and its execution from the runner's original discovery."""
    return _command(
        "verify",
        f"--plan={plan}",
        f"--reports={reports}",
        f"--coverage-discovery={plan.parent / 'coverage.nul'}",
        f"--compatibility-discovery={plan.parent / 'compatibility.nul'}",
        f"--coverage-lane={coverage_lane}",
    )


def test_verification_refuses_missing_extra_and_incomplete_runner_receipts(
    plan: Path, tmp_path: Path
) -> None:
    """Require exactly the planned artefacts and complete receipts in each."""
    reports = tmp_path / "reports"
    reports.mkdir()
    omitted = _verify(plan, reports)
    assert omitted.returncode == 2 and b"Missing" in omitted.stderr
    last = reports
    for lane, groups in json.loads(plan.read_bytes())["lanes"].items():
        for index, modules in enumerate(groups, 1):
            directory = reports / f"test-results-py{lane}-shard{index}"
            directory.mkdir()
            last = directory / "shard-executed.nul"
            last.write_bytes(b"\0".join(name.encode() for name in modules) + b"\0")
    assert _verify(plan, reports).returncode == 0
    extra = reports / "test-results-py3.12-shard9"
    extra.mkdir()
    receipt = extra / "shard-executed.nul"
    receipt.write_bytes(last.read_bytes())
    unexpected = _verify(plan, reports)
    assert unexpected.returncode == 2
    assert b"Missing [], extra ['test-results-py3.12-shard9']" in unexpected.stderr
    receipt.unlink()
    extra.rmdir()

    last.write_bytes(last.read_bytes().split(b"\0", 1)[1])
    incomplete = _verify(plan, reports)
    assert incomplete.returncode == 2 and b"Executed test modules disagree" in incomplete.stderr
    original = json.loads(plan.read_bytes())
    original["lanes"]["3.12"][-1].pop(0)
    plan.write_text(json.dumps(original))
    missing = _verify(plan, reports)
    assert (
        missing.returncode == 2
        and b"Plan does not match discovery for Python 3.12" in missing.stderr
    )
    unknown_coverage = _verify(plan, reports, coverage_lane="3.14")
    assert (
        unknown_coverage.returncode == 2 and b"missing the coverage lane" in unknown_coverage.stderr
    )


def test_another_test_directory_has_its_own_plan(tmp_path: Path) -> None:
    """A suite outside ``tests`` is planned, selected and verified only under its own directory."""
    folder = "studio/desktop/tests"
    modules = sorted(
        path.relative_to(_ROOT).as_posix() for path in (_ROOT / folder).glob("test_*.py")
    )
    discovery, _ = _discovery_files(tmp_path, modules)
    plan = tmp_path / "plan.json"
    lists = (f"--coverage-discovery={discovery}", f"--compatibility-discovery={discovery}")
    create = (
        "create",
        *lists,
        "--lanes=3.14",
        "--coverage-lane=3.14",
        "--shard-count=2",
        f"--history={tmp_path / 'history'}",
        "--target-seconds=900",
        f"--output={plan}",
    )
    refused = _command(*create)
    assert refused.returncode == 2 and b"canonical test paths" in refused.stderr
    assert not plan.exists()

    own = f"--tests-root={folder}"
    assert _command(own, *create).returncode == 0
    reports = tmp_path / "reports"
    selected: list[bytes] = []
    for index in (1, 2):
        select = ("select", f"--plan={plan}", "--lane=3.14", f"--shard={index}/2")
        assert _command(*select).returncode == 2
        shard = _command(own, *select)
        assert shard.returncode == 0, shard.stderr.decode()
        receipt = reports / f"test-results-py3.14-shard{index}" / "shard-executed.nul"
        receipt.parent.mkdir(parents=True)
        receipt.write_bytes(shard.stdout)
        selected.extend(shard.stdout[:-1].split(b"\0"))
    assert sorted(selected) == [name.encode() for name in modules]
    verify = ("verify", f"--plan={plan}", f"--reports={reports}", *lists, "--coverage-lane=3.14")
    assert _command(own, *verify).returncode == 0
    assert _command(*verify).returncode == 2


@pytest.mark.parametrize(
    ("folder", "value"),
    [
        ("studio/desktop/tests", "studio/desktop/tests"),
        ("studio/desktop/tests", "studio/desktop/test_x.py"),
        ("studio/desktop/tests", "test_x.py"),
        ("studio/desktop/tests/test_bundle.py", "studio/desktop/tests/test_bundle.py"),
        ("/srv/tests", "/srv/tests/test_x.py"),
    ],
)
def test_a_plan_refuses_paths_outside_its_test_directory(
    tmp_path: Path, folder: str, value: str
) -> None:
    """The directory itself, a neighbour of it and an absolute path are none of its modules."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": 1, "lanes": {"3.14": [[value]]}}))
    result = _command(
        f"--tests-root={folder}",
        "select",
        f"--plan={plan}",
        "--lane=3.14",
        "--shard=1/1",
    )
    assert result.returncode == 2 and b"canonical test paths" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    "value",
    [
        "tests/../test_world.py",
        "/tests/test_world.py",
        "tests/test_world.py",
        "tests/not_pytest.py",
        "tests\\test_world.py",
        None,
    ],
)
def test_shared_plan_refuses_unsafe_or_duplicate_module_paths(
    tmp_path: Path, value: object
) -> None:
    """A foreign or repeated path cannot reach the shard runner's arguments."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": 1, "lanes": {"3.12": [["tests/test_world.py", value]]}}))
    result = _command("select", f"--plan={plan}", "--lane=3.12", "--shard=1/1")
    assert result.returncode == 2
    assert not result.stdout


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"schema": 2}, "Unsupported pytest shard plan"),
        (
            {"schema": True, "lanes": {"3.12": [["tests/test_x.py"]]}},
            "Unsupported pytest shard plan",
        ),
        ({"schema": 1, "lanes": []}, "requires at least one lane"),
        ({"schema": 1, "lanes": {"main": [["tests/test_x.py"]]}}, "Invalid lane"),
        ({"schema": 1, "lanes": {"3.12": [[]]}}, "Each planned shard must have modules"),
    ],
)
def test_plan_schema_rejects_unusable_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], record: object, message: str
) -> None:
    """An unusable downloaded plan cannot select a test shard."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(record))
    assert main(["select", f"--plan={plan}", "--lane=3.12", "--shard=1/1"]) == 2
    output = capsys.readouterr()
    assert message in output.err
    assert not output.out


def _discovery_files(root: Path, modules: list[str]) -> tuple[Path, Path]:
    """Store complete module discovery lists in the runner's wire format."""
    coverage = root / "coverage.nul"
    compatibility = root / "compatibility.nul"
    data = b"\0".join(name.encode() for name in modules) + b"\0"
    coverage.write_bytes(data)
    compatibility.write_bytes(data)
    return coverage, compatibility


@pytest.mark.parametrize(
    ("target", "diagnostic", "measured"),
    [
        ("900", "longest projected shard 18.0 s", 4),
        ("10", "Try 5 shards", 4),
        ("5", "alone takes 6.0 s", 4),
        ("10", "measured 2/5 modules", 2),
        ("5", "alone takes 6.0 s", 1),
    ],
)
def test_growth_diagnostics_use_per_lane_live_measurements(
    tmp_path: Path, target: str, diagnostic: str, measured: int
) -> None:
    """Budget messages use the actual partition and ignore stale timing entries."""
    modules = [f"tests/test_operation_{index}.py" for index in range(5)]
    coverage, compatibility = _discovery_files(tmp_path, modules)
    history = tmp_path / "history"
    history.mkdir()
    timed = {name: 6.0 for name in modules[:measured]}
    timed["tests/test_removed.py"] = 1_000.0
    (history / "3.12.json").write_text(json.dumps({"schema": 1, "durations": timed}))
    plan = tmp_path / "plan.json"
    result = _command(
        "create",
        f"--coverage-discovery={coverage}",
        f"--compatibility-discovery={compatibility}",
        "--lanes=3.12,3.13",
        "--coverage-lane=3.12",
        "--shard-count=2",
        f"--history={history}",
        f"--target-seconds={target}",
        f"--output={plan}",
    )
    assert result.returncode == 0, result.stderr.decode()
    assert diagnostic in result.stdout.decode()
    if measured <= 2:
        assert b"Try " not in result.stdout
        assert b"longest projected" not in result.stdout
    assert b"test_removed.py" not in result.stdout
    assert b"Python 3.13: cold start" in result.stdout
    scheduled = json.loads(plan.read_text())["lanes"]["3.12"]
    assert sorted(sum(scheduled, [])) == modules


@pytest.mark.parametrize(
    ("lanes", "target", "compatibility_data", "message"),
    [
        ("3.12,3.12", "900", b"tests/test_x.py\0", "Declare unique"),
        ("3.12", "nan", b"tests/test_x.py\0", "positive and finite"),
        ("3.12", "900", b"tests/test_x.py", "empty or incomplete"),
        ("3.12", "900", b"tests/test_unknown.py\0", "Compatibility discovery must be a subset"),
    ],
)
def test_create_refuses_incomplete_planning_inputs(
    tmp_path: Path, lanes: str, target: str, compatibility_data: bytes, message: str
) -> None:
    """Invalid discovery or lane settings fail before publishing a plan."""
    coverage, compatibility = _discovery_files(tmp_path, ["tests/test_x.py"])
    compatibility.write_bytes(compatibility_data)
    plan = tmp_path / "plan.json"
    result = _command(
        "create",
        f"--coverage-discovery={coverage}",
        f"--compatibility-discovery={compatibility}",
        f"--lanes={lanes}",
        "--coverage-lane=3.12",
        "--shard-count=1",
        f"--history={tmp_path / 'history'}",
        f"--target-seconds={target}",
        f"--output={plan}",
    )
    assert result.returncode == 2
    assert message in result.stderr.decode()
    assert not plan.exists()
