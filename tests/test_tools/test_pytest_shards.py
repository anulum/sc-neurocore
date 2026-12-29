# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Duration scheduler CLI and measured JUnit history

"""Exercise module assignment and history updates through the scheduler CLI."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import subprocess

import pytest

from tools.pytest_shards import main, partition, read_timings
from tools.host_limits import time_limit


def test_weighted_assignment_balances_load_and_includes_new_modules() -> None:
    """Historical rows cannot omit new tests or add removed tests to discovery."""
    files = ["a", "b", "c", "new"]
    weights = {"a": 12.0, "b": 8.0, "c": 4.0, "removed": 4.0}
    shards = partition(files, 2, weights)
    assert shards == [["a", "c"], ["b", "new"]]
    assert sorted(sum(shards, [])) == files
    assert partition(files, 2, {}) == [["a", "c"], ["b", "new"]]


@pytest.mark.parametrize(("files", "count"), [(["a"], 2), (["a", "a"], 1), (["a"], 0), ([""], 1)])
def test_invalid_partition_refuses_missing_or_duplicate_members(
    files: list[str], count: int
) -> None:
    """Every shard must be nonempty and every discovered module unique."""
    with pytest.raises(ValueError, match="unique discovered"):
        partition(files, count, {})


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        '{"schema":2}',
        '{"schema":true,"durations":{}}',
        '{"schema":1,"durations":[]}',
        '{"schema":1,"durations":{"x":true}}',
        '{"schema":1,"durations":{"x":null}}',
        '{"schema":1,"durations":{"x":NaN}}',
        '{"schema":1,"durations":{"x":0}}',
        json.dumps({"schema": 1, "durations": {"x": 1 << 4096}}),
    ],
)
def test_invalid_history_is_refused(tmp_path: Path, payload: str) -> None:
    """Malformed caches cannot change scheduling silently."""
    history = tmp_path / "history.json"
    history.write_text(payload)
    assert main(["select", "--shard=1/1", f"--timings={history}"]) == 2


def test_cold_history_and_valid_measurements(tmp_path: Path) -> None:
    """Missing hints preserve complete cold scheduling; valid integers become seconds."""
    history = tmp_path / "history.json"
    assert read_timings(None) == read_timings(history) == {}
    history.write_text('{"schema":1,"durations":{"a":2,"b":0.5}}')
    assert read_timings(history) == {"a": 2.0, "b": 0.5}


def test_scheduler_process_partitions_the_live_repository(tmp_path: Path) -> None:
    """All eight CLI selections cover actual discovered modules exactly once."""
    root = Path(__file__).resolve().parents[2]
    files = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "tests").rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    )
    timings = tmp_path / "durations.json"
    timings.write_text(json.dumps({"schema": 1, "durations": {files[0]: 12}}))
    selected = []
    for index in range(1, 9):
        result = subprocess.run(
            [
                sys.executable,
                str(root / "tools/pytest_shards.py"),
                "select",
                f"--shard={index}/8",
                f"--timings={timings}",
            ],
            input="\0".join(files) + "\0",
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        batch = result.stdout.rstrip("\0").split("\0")
        assert batch
        selected.extend(batch)
    assert sorted(selected) == files


@pytest.mark.parametrize(
    ("data", "status", "selected", "message"),
    [
        (b"alpha", 2, b"", b"Discovery must be NUL-terminated"),
        (b"alpha\0", 0, b"alpha\0", b""),
    ],
)
def test_select_cli_preserves_nul_paths(
    data: bytes, status: int, selected: bytes, message: bytes
) -> None:
    """The process accepts a NUL-terminated discovery list on its input and refuses an open one."""
    result = subprocess.run(
        [sys.executable, "-m", "tools.pytest_shards", "select", "--shard=1/1"],
        cwd=Path(__file__).resolve().parents[2],
        input=data,
        capture_output=True,
        check=False,
        timeout=time_limit(600),
    )
    assert result.returncode == status and result.stdout == selected
    assert result.stderr.strip() == message


@pytest.mark.parametrize("shard", ["0/2", "3/2", "bad"])
def test_select_cli_rejects_invalid_shards(shard: str) -> None:
    """Invalid addressing refuses before reading discovery."""
    assert main(["select", f"--shard={shard}"]) == 2


def test_record_cli_retains_unobserved_live_history_and_aggregates_cases(
    tmp_path: Path,
) -> None:
    """JUnit setup/call/teardown totals update live modules without erasing partial history."""
    tests = tmp_path / "tests"
    tests.mkdir()
    for name in ("test_first.py", "test_second.py", "third_test.py"):
        (tests / name).touch()
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test-results-batch-001.xml").write_text(
        '<testsuite><testcase classname="tests.test_first.Class" time="1.5"/>'
        '<testcase classname="tests.test_first" time="2"/>'
        '<testcase classname="tests.third_test"/>'
        '<testcase classname="external.unknown" time="1"/></testsuite>'
    )
    output = tmp_path / "next" / "durations.json"
    previous = tmp_path / "previous.json"
    previous.write_text(
        json.dumps(
            {
                "schema": 1,
                "durations": {
                    "tests/test_second.py": 9,
                    "tests/removed.py": 5,
                },
            }
        )
    )
    arguments = ["record", f"--reports={reports}", f"--previous={previous}", f"--output={output}"]
    with contextlib.chdir(tmp_path):
        assert main(arguments) == 0
    assert read_timings(output) == {
        "tests/test_first.py": 3.5,
        "tests/test_second.py": 9,
        "tests/third_test.py": 0.001,
    }


@pytest.mark.parametrize(
    "body",
    [
        "<broken>",
        "<testsuite/>",
        '<testsuite><testcase classname="tests.test_first" time="-1"/></testsuite>',
        '<testsuite><testcase classname="tests.test_first" time="NaN"/></testsuite>',
        # A downloaded report may not declare entities; the standard parser would expand this one.
        '<!DOCTYPE t [<!ENTITY m "tests.test_first">]>'
        '<testsuite><testcase classname="&m;" time="1"/></testsuite>',
    ],
)
def test_record_cli_refuses_invalid_reports_without_replacing_history(
    tmp_path: Path, body: str
) -> None:
    """An unreadable or empty observation cannot replace previous scheduling evidence."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_first.py").touch()
    (tmp_path / "test-results-batch-001.xml").write_text(body)
    output = tmp_path / "history.json"
    output.write_text("preserve")
    with contextlib.chdir(tmp_path):
        assert main(["record", f"--reports={tmp_path}", f"--output={output}"]) == 2
    assert output.read_text() == "preserve"


def test_record_cli_measures_the_modules_of_another_test_directory(tmp_path: Path) -> None:
    """A suite outside ``tests`` keeps its own history, and other modules stay out of it."""
    folder = tmp_path / "studio/desktop/tests"
    folder.mkdir(parents=True)
    (folder / "test_bundle.py").touch()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_first.py").touch()
    (tmp_path / "test-results-batch-001.xml").write_text(
        '<testsuite><testcase classname="studio.desktop.tests.test_bundle" time="4"/>'
        '<testcase classname="tests.test_first" time="2"/></testsuite>'
    )
    output = tmp_path / "durations.json"
    arguments = ["record", f"--reports={tmp_path}", f"--output={output}"]
    with contextlib.chdir(tmp_path):
        assert main([*arguments, "--tests-root=studio/desktop/tests"]) == 0
        assert read_timings(output) == {"studio/desktop/tests/test_bundle.py": 4.0}
        assert main(arguments) == 0
    assert read_timings(output) == {"tests/test_first.py": 2.0}


def test_record_process_keeps_only_its_lane_measurements(tmp_path: Path) -> None:
    """Different Python lanes may report the same module with independent timings."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_operation.py").touch()
    reports = tmp_path / "reports"
    for lane, seconds in (("3.11", 2.0), ("3.12", 11.0)):
        lane_root = reports / f"test-results-py{lane}-shard1"
        lane_root.mkdir(parents=True)
        (lane_root / "test-results-batch-001.xml").write_text(
            f'<testsuite><testcase classname="tests.test_operation" time="{seconds}"/></testsuite>'
        )
    output = tmp_path / "history.json"
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "tools/pytest_shards.py"),
            "record",
            f"--reports={reports}",
            "--artifact-prefix=test-results-py3.11-shard",
            f"--output={output}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )
    assert result.returncode == 0, result.stderr
    assert read_timings(output) == {"tests/test_operation.py": 2.0}
