# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sharded full-suite runner covers every batch once and gates the union

"""Run the real batch runner on a small repository and gate the shard union.

The hosted coverage leg is split into shards because a single instrumented run
outgrew the runner's time limit. These tests run ``tools/run_full_cov.sh``
itself, with real pytest and coverage subprocesses, on a three-module project.
They check four things:

- the shards partition modules before memory-reclaiming batches;
- the union reaches the exact gate only when every shard's data is present;
- a missing shard or an uncovered branch fails;
- a red batch ends the run red, after the batches behind it have run.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from coverage import CoverageData
from tools.ci_workflow_inventory import ci_job
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[2]
_RUNNER = _ROOT / "tools" / "run_full_cov.sh"

_PYPROJECT = """\
[tool.coverage.run]
source = ["sc_neurocore"]
source_dirs = ["src/sc_neurocore"]
parallel = true
relative_files = true
branch = true

[tool.coverage.report]
include = ["src/sc_neurocore/*"]
fail_under = 100
"""

_LIMITS = Path("sc_neurocore/studio/platform/evidence_limits.py")
_TESTS = {
    "test_alpha.py": (
        "from sc_neurocore.studio.platform.evidence_limits import parse_evidence_input_limit\n\n\n"
        "def test_explicit_limit():\n    assert parse_evidence_input_limit('8192') == 8192\n"
    ),
    "test_beta.py": (
        "import pytest\n"
        "from sc_neurocore.studio.platform.evidence_limits import parse_evidence_input_limit\n\n\n"
        "def test_zero_is_not_a_budget():\n"
        "    with pytest.raises(ValueError, match='positive integer'):\n"
        "        parse_evidence_input_limit('0')\n"
    ),
    "test_gamma.py": (
        "from sc_neurocore.studio.platform.evidence_limits import parse_evidence_input_limit\n\n\n"
        "def test_default_limit():\n    assert parse_evidence_input_limit(None) == 256 * 1024**2\n"
    ),
}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Build a three-module project that uses the repository's runner unchanged."""
    if shutil.which("bash") is None:  # pragma: no cover - every supported host has bash
        pytest.skip("bash is not available")
    (tmp_path / "tools").mkdir()
    shutil.copy2(_ROOT / "tools/coverage_inputs.py", tmp_path / "tools")
    shutil.copy2(_RUNNER, tmp_path / "tools" / "run_full_cov.sh")
    shutil.copy2(_ROOT / "tools" / "pytest_shards.py", tmp_path / "tools" / "pytest_shards.py")
    shutil.copy2(
        _ROOT / "tools" / "pytest_shard_plan.py", tmp_path / "tools" / "pytest_shard_plan.py"
    )
    shutil.copy2(_ROOT / "tools/random_test_order.py", tmp_path / "tools")
    (tmp_path / "pyproject.toml").write_text(_PYPROJECT, encoding="utf-8")
    # Each shard exercises a different decision of the same shipped module.
    # Keep its package path so that coverage sees the same source across runs.
    destination = tmp_path / "src" / _LIMITS
    destination.parent.mkdir(parents=True)
    for folder in _LIMITS.parents[:-1]:
        (tmp_path / "src" / folder / "__init__.py").touch()
    shutil.copy2(_ROOT / "src" / _LIMITS, destination)
    tests = tmp_path / "tests"
    tests.mkdir()
    for name, body in _TESTS.items():
        (tests / name).write_text(body, encoding="utf-8")
    return tmp_path


# A detached caller hands an ignored interrupt on, which bash could not trap; a terminal does not.
_HEARS_CTRL_C = """\
import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp("bash", ["bash", *sys.argv[1:]])
"""


def _run(
    project: Path, *args: str, extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the copied runner with this interpreter first on PATH and no outer coverage.

    The outer coverage session's process hooks are removed from the environment,
    so the child runs measure only the small project and never write into the
    repository's own coverage data. ``extra`` adds environment variables. The runner
    has a session of its own, so an interrupt for its process group reaches no other.
    """
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "PYTEST_"))
    }
    environment["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), environment["PATH"]])
    environment.update(extra or {})
    return subprocess.run(
        [sys.executable, "-c", _HEARS_CTRL_C, "tools/run_full_cov.sh", "--batch-size=1", *args],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        check=False,
        start_new_session=True,
    )


def _executed_modules(project: Path) -> list[str]:
    """Read module identities from the real pytest JUnit results."""
    return sorted(
        case.attrib["classname"]
        for report in (project / "test-results").glob("test-results-batch-*.xml")
        for case in ET.parse(report).iter("testcase")
    )


def _run_shards(project: Path, union: Path, count: int, *, batch_size: int = 1) -> list[list[str]]:
    """Run every shard and keep each shard's data as the hosted job publishes it."""
    union.mkdir(exist_ok=True)
    ran = []
    for index in range(1, count + 1):
        shutil.rmtree(project / "test-results", ignore_errors=True)
        result = _run(project, f"--shard={index}/{count}", f"--batch-size={batch_size}")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "coverage data left in" in result.stdout
        assert "TOTAL" not in result.stdout
        ran.append(_executed_modules(project))
        shutil.copy2(project / ".coverage", union / f".coverage.shard-{index}")
    return ran


@pytest.mark.parametrize("batch_size", [1, 2])
def test_shards_partition_modules_and_the_union_passes_the_exact_gate(
    project: Path, batch_size: int
) -> None:
    """Changing batch size preserves module ownership and exact union coverage."""
    union = project / "union"
    assert _run_shards(project, union, 2, batch_size=batch_size) == [
        ["tests.test_alpha", "tests.test_gamma"],
        ["tests.test_beta"],
    ]

    result = _run(project, f"--combine-from={union}", "--expect-shards=2", "--cov-fail-under=100")

    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"^TOTAL\s.*\s100\.00%$", result.stdout, re.MULTILINE)
    assert (project / "coverage.xml").is_file()
    assert sorted(path.name for path in union.iterdir()) == [
        ".coverage.shard-1",
        ".coverage.shard-2",
    ]


def test_a_missing_shard_or_an_uncovered_line_fails_the_union(project: Path) -> None:
    """The union refuses the wrong shard count, and one shard alone stays below 100 %."""
    union = project / "union"
    _run_shards(project, union, 2)

    wrong_count = _run(project, f"--combine-from={union}", "--expect-shards=3")
    assert wrong_count.returncode == 1
    assert "expected 3 shard coverage files" in wrong_count.stderr

    alone = project / "alone"
    alone.mkdir()
    shutil.copy2(union / ".coverage.shard-1", alone / ".coverage.shard-1")
    partial = _run(project, f"--combine-from={alone}", "--expect-shards=1", "--cov-fail-under=100")
    assert partial.returncode != 0
    assert "less than fail-under=100" in partial.stdout + partial.stderr


@pytest.mark.parametrize("damage", ["cut", "empty", "no-files", "identical"])
def test_each_shard_must_supply_readable_measurements(project: Path, damage: str) -> None:
    """Require both inputs even when one real run alone covers the entire package.

    Parameters
    ----------
    project : Path
        Isolated checkout with the shipped runner and the Studio budget parser.
    damage : str
        A truncated, empty, unmeasured or independently valid second trace.
    """
    run = _run(project, "--batch-size=3")
    assert run.returncode == 0, run.stdout + run.stderr
    previous = (project / ".coverage").read_bytes()
    report = project / "coverage.xml"
    report.unlink()
    union = project / "union"
    union.mkdir()
    (union / ".coverage.shard-1").write_bytes(previous)
    second = union / ".coverage.shard-2"
    if damage == "no-files":
        # Produce a real database from a run outside the measured module.
        unrelated = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--branch",
                f"--data-file={second}",
                f"--include={project / 'src' / _LIMITS}",
                "tools/coverage_inputs.py",
                "--each",
                str(union / ".coverage.shard-1"),
            ],
            cwd=project,
            env={
                k: v for k, v in os.environ.items() if not k.startswith(("COVERAGE_", "COV_CORE_"))
            },
            text=True,
            capture_output=True,
            check=False,
            timeout=time_limit(60),
        )
        assert unrelated.returncode == 0, unrelated.stderr
        empty = CoverageData(basename=str(second), read_only=True)
        empty.read()
        assert not empty.measured_files()
    else:
        second.write_bytes({"cut": previous[:32], "empty": b"", "identical": previous}[damage])
    original = second.read_bytes()

    result = _run(project, f"--combine-from={union}", "--expect-shards=2")

    assert second.read_bytes() == original
    if damage == "identical":
        assert result.returncode == 0, result.stdout + result.stderr
        assert ET.parse(report).getroot().attrib["line-rate"] == "1"
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert second.name in result.stderr
        assert not report.exists()
        assert (project / ".coverage").read_bytes() == previous


def test_unreadable_platform_input_preserves_the_previous_union(project: Path) -> None:
    """Reject a damaged extra trace before replacing a successful local report.

    Parameters
    ----------
    project : Path
        Checkout containing the isolated Studio measurements and the runner.
    """
    union = project / "union"
    _run_shards(project, union, 2)
    args = (f"--combine-from={union}", "--expect-shards=2")
    platform = project / "platform"
    platform.mkdir()
    extra = {"SCN_EXTRA_COVERAGE_DIR": str(platform)}
    shutil.copy2(union / ".coverage.shard-1", platform / ".coverage.valid")
    good = _run(project, *args, extra=extra)
    assert good.returncode == 0, good.stdout + good.stderr
    previous = (project / ".coverage").read_bytes()
    report = (project / "coverage.xml").read_bytes()
    damaged = platform / ".coverage.damaged"
    damaged.write_bytes(previous[:32])

    result = _run(project, *args, extra=extra)

    assert result.returncode == 1 and damaged.name in result.stderr
    assert (project / ".coverage").read_bytes() == previous
    assert (project / "coverage.xml").read_bytes() == report


def test_wrong_shard_identity_cannot_replace_a_missing_shard(project: Path) -> None:
    """A renamed duplicate cannot satisfy the expected shard identities by count."""
    union = project / "union"
    _run_shards(project, union, 2)
    (union / ".coverage.shard-2").rename(union / ".coverage.shard-99")

    result = _run(project, f"--combine-from={union}", "--expect-shards=2")

    assert result.returncode == 1
    assert "missing coverage shard 2/2" in result.stderr


def test_listing_is_read_only_and_retains_whitespace_and_both_pytest_patterns(
    project: Path,
) -> None:
    """List exact NUL-separated selections without invoking pytest or erasing data."""
    nested = project / "tests" / "group with spaces"
    nested.mkdir()
    (nested / "delta_test.py").write_text("raise RuntimeError('listing must not import')\n")
    coverage = project / ".coverage"
    coverage.write_bytes(b"preserve previous coverage")

    first = _run(project, "--list-files", "--shard=1/2")
    second = _run(project, "--list-files", "--shard=2/2", "--batch-size=2")

    assert first.returncode == second.returncode == 0
    assert first.stdout.split("\0") == [
        "tests/group with spaces/delta_test.py",
        "tests/test_beta.py",
        "",
    ]
    assert second.stdout.split("\0") == ["tests/test_alpha.py", "tests/test_gamma.py", ""]
    assert coverage.read_bytes() == b"preserve previous coverage"
    assert not (project / "test-results").exists()


def test_compatibility_shards_execute_every_behavioral_module_once(project: Path) -> None:
    """Every compatibility shard runs real pytest without creating coverage data."""
    executed = []
    for index in range(1, 4):
        result = _run(project, "--no-cov", f"--shard={index}/3", "--batch-size=2")
        assert result.returncode == 0, result.stdout + result.stderr
        executed.extend(_executed_modules(project))
    assert sorted(executed) == ["tests.test_alpha", "tests.test_beta", "tests.test_gamma"]
    assert not (project / ".coverage").exists()


def test_a_random_order_runs_every_module_and_names_its_seed(project: Path) -> None:
    """Each batch is mixed by the seed of the run, and the line above it names that seed."""
    result = _run(project, "--no-cov", "--batch-size=2", "--random-order=11")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _executed_modules(project) == ["tests.test_alpha", "tests.test_beta", "tests.test_gamma"]
    assert "batch 1/2 (2 modules) in the random order 11\n" in result.stdout
    assert "batch 2/2 (1 modules) in the random order 11\n" in result.stdout
    (project / "tests/test_alpha.py").write_text(
        "seen = []\n\n\ndef test_a():\n    seen.append(1)\n\n\ndef test_b():\n    assert seen\n"
    )
    outcomes = {
        _run(project, "--no-cov", "--shard=1/3", f"--random-order={seed}").returncode
        for seed in range(4)
    }
    assert outcomes == {0, 1}


def test_formal_proofs_keep_single_coverage_custody(project: Path) -> None:
    """Compatibility discovery excludes only the existing interpreter-independent proofs."""
    path = "tests/test_catalogue_formal_smoke.py"
    (project / path).write_text("raise RuntimeError('listing must not import')\n")
    coverage = _run(project, "--list-files")
    behavioral = _run(project, "--list-files", "--no-cov")

    assert coverage.returncode == behavioral.returncode == 0
    assert path in coverage.stdout.split("\0")
    assert set(coverage.stdout.split("\0")) - set(behavioral.stdout.split("\0")) == {path}


def test_weighted_shards_run_every_module_once_and_gate_the_same_union(project: Path) -> None:
    """Real pytest batches honor measured weights without changing coverage closure."""
    durations = project / "durations.json"
    durations.write_text(
        json.dumps(
            {
                "schema": 1,
                "durations": {
                    "tests/test_alpha.py": 10,
                    "tests/test_beta.py": 6,
                    "tests/test_gamma.py": 4,
                },
            }
        )
    )
    union = project / "union"
    union.mkdir()
    ran = []
    for index in (1, 2):
        shutil.rmtree(project / "test-results", ignore_errors=True)
        result = _run(project, f"--shard={index}/2", f"--timings={durations}")
        assert result.returncode == 0, result.stdout + result.stderr
        ran.append(_executed_modules(project))
        shutil.copy2(project / ".coverage", union / f".coverage.shard-{index}")
    assert ran == [["tests.test_alpha"], ["tests.test_beta", "tests.test_gamma"]]
    result = _run(project, f"--combine-from={union}", "--expect-shards=2")
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"^TOTAL\s.*\s100\.00%$", result.stdout, re.MULTILINE)


def test_malformed_timing_cache_cannot_start_tests_or_remove_coverage(project: Path) -> None:
    """A corrupt scheduling hint fails before any destructive or pytest operation."""
    durations = project / "durations.json"
    durations.write_text('{"schema":1,"durations":{"tests/test_alpha.py":-1}}')
    coverage = project / ".coverage"
    coverage.write_bytes(b"preserve")
    result = _run(project, "--shard=1/2", f"--timings={durations}")
    assert result.returncode == 2
    assert "positive finite seconds" in result.stderr
    assert coverage.read_bytes() == b"preserve"
    assert not (project / "test-results").exists()


def test_unsharded_runner_still_gates_the_complete_suite(project: Path) -> None:
    """The default CLI runs every module and reports exact union coverage."""
    result = _run(project, "--batch-size=2")

    assert result.returncode == 0, result.stdout + result.stderr
    assert _executed_modules(project) == ["tests.test_alpha", "tests.test_beta", "tests.test_gamma"]
    assert re.search(r"^TOTAL\s.*\s100\.00%$", result.stdout, re.MULTILINE)
    assert (project / "coverage.xml").is_file()


def test_a_failed_batch_cannot_report_a_successful_union(project: Path) -> None:
    """An actual failing pytest case ends its shard red and without a coverage report."""
    (project / "tests/test_alpha.py").write_text("def test_failure():\n    assert False\n")

    result = _run(project, "--shard=1/2")

    assert result.returncode == 1
    assert "batch 1 failed" in result.stderr
    assert "FULL-SUITE SUMMARY" not in result.stdout
    assert not (project / "coverage.xml").exists()


def test_the_batches_behind_a_red_one_run_and_every_red_one_is_named(project: Path) -> None:
    """One run shows all red modules: the first and the last here, with a green one between."""
    for name in ("test_alpha.py", "test_gamma.py"):
        (project / "tests" / name).write_text("def test_failure():\n    assert False\n")

    result = _run(project)

    assert result.returncode == 1
    assert _executed_modules(project) == ["tests.test_alpha", "tests.test_beta", "tests.test_gamma"]
    assert result.stderr.splitlines()[-1] == "2 of 3 batches failed: 1 3"
    assert not (project / "coverage.xml").exists()


def test_an_interrupt_ends_the_run_before_the_next_batch(project: Path) -> None:
    """Ctrl-C reaches the whole process group; pytest reports it, and no further batch starts."""
    (project / "tests/test_alpha.py").write_text(
        "import os\nimport signal\n\n\n"
        "def test_ctrl_c():\n    os.killpg(0, signal.SIGINT)\n    signal.pause()\n"
    )

    result = _run(project)

    assert result.returncode == 130, result.stdout + result.stderr
    assert "KeyboardInterrupt" in result.stdout
    assert "batch 2/3" not in result.stdout


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--shard=3/2",), "shard must be K/N"),
        (("--shard=0/2",), "shard must be K/N"),
        (("--shard=1-2",), "shard must be K/N"),
        (("--shard=1/4",), "shard count 4 exceeds module count 3"),
        (("--combine-from=union",), "needs --expect-shards"),
        (("--expect-shards=2",), "needs --combine-from"),
        (("--random-order=soon",), "must be a whole number: soon"),
        (("--combine-from=union", "--expect-shards=2", "--shard=1/2"), "excludes --shard"),
        (
            ("--combine-from=union", "--expect-shards=2", "--no-cov"),
            "excludes --shard, --no-cov and --list-files",
        ),
        (("--combine-from=union", "--list-files"), "excludes --shard"),
    ],
)
def test_inconsistent_shard_arguments_are_refused_before_any_test_runs(
    project: Path, arguments: tuple[str, ...], message: str
) -> None:
    """A malformed shard request exits 2 without starting pytest."""
    result = _run(project, *arguments)

    assert result.returncode == 2
    assert message in result.stderr
    assert "batch 1/3" not in result.stdout


def _excepted_project(project: Path, *, registered: bool, evidence_matches: bool) -> Path:
    """Give the project a never-called GPU function, the exception gate and its register.

    Parameters
    ----------
    project : Path
        The project from the fixture.
    registered : bool
        Whether the register names the function's return line.
    evidence_matches : bool
        Whether the evidence record digests the function's source as it is.

    Returns
    -------
    Path
        The union directory holding both shards' data.
    """
    import hashlib

    gpu = project / "src" / "sc_neurocore" / "_gpu.py"
    gpu.write_text('def gpu():\n    return "gpu"\n', encoding="utf-8")
    shutil.copy2(_ROOT / "tools" / "coverage_exception_gate.py", project / "tools")
    line = '    return "gpu"'
    entries = (
        [
            {
                "path": "src/sc_neurocore/_gpu.py",
                "line": 2,
                "source_sha256": hashlib.sha256(line.encode()).hexdigest(),
            }
        ]
        if registered
        else []
    )
    register = {
        "schema": "sc_neurocore.coverage_platform_exceptions.v1",
        "decisions": ["523df20b", "fd2fcd90"],
        "evidence": "tools/gpu_waveform_encoder_evidence.json",
        "source_set": ["src/sc_neurocore/_gpu.py"],
        "entries": entries,
    }
    digest = hashlib.sha256(gpu.read_bytes()).hexdigest() if evidence_matches else "0" * 64
    evidence = {
        "schema": "sc_neurocore.gpu_waveform_encoder_evidence.v1",
        "decisions": ["523df20b", "fd2fcd90"],
        "source_sha256": {"src/sc_neurocore/_gpu.py": digest},
        "excepted_lines_covered": [{"path": "src/sc_neurocore/_gpu.py", "line": 2}]
        if registered
        else [],
    }
    (project / "tools" / "coverage_platform_exceptions.json").write_text(json.dumps(register))
    (project / "tools" / "gpu_waveform_encoder_evidence.json").write_text(json.dumps(evidence))
    (project / "tests" / "test_delta.py").write_text(
        "import sc_neurocore._gpu\n\n\ndef test_import():\n    assert sc_neurocore._gpu.gpu\n"
    )
    union = project / "union"
    _run_shards(project, union, 2)
    return union


def test_the_exception_gate_mode_passes_a_union_missing_only_a_registered_line(
    project: Path,
) -> None:
    """With SCN_COVERAGE_EXCEPTION_GATE=1 the registered, evidenced line may stay uncovered."""
    union = _excepted_project(project, registered=True, evidence_matches=True)
    result = _run(
        project,
        f"--combine-from={union}",
        "--expect-shards=2",
        extra={"SCN_COVERAGE_EXCEPTION_GATE": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 of 1 missing excepted by the register; pass" in result.stdout
    assert (project / "coverage.json").is_file() and (project / "coverage.xml").is_file()


@pytest.mark.parametrize(
    ("registered", "evidence_matches", "finding"),
    [
        (False, True, "src/sc_neurocore/_gpu.py:2 is not covered and not in the register"),
        (True, False, "src/sc_neurocore/_gpu.py differs from the physical-GPU evidence"),
    ],
)
def test_the_exception_gate_mode_fails_an_unregistered_or_unevidenced_line(
    project: Path, registered: bool, evidence_matches: bool, finding: str
) -> None:
    """An uncovered line outside the register, or a source that left its evidence, fails."""
    union = _excepted_project(project, registered=registered, evidence_matches=evidence_matches)
    result = _run(
        project,
        f"--combine-from={union}",
        "--expect-shards=2",
        extra={"SCN_COVERAGE_EXCEPTION_GATE": "1"},
    )
    assert result.returncode == 1
    assert finding in result.stdout


_LEGACY = "def never_called():\n    return 3\n"
_PINNED_RULE = "${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/legacy.py"


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
def test_the_union_report_leaves_out_a_pinned_file_measured_where_its_rule_did_not_hold(
    project: Path, pinned: bool
) -> None:
    """A one-file rule that missed during measurement still keeps its file out of the union.

    With the source-root variable set to another directory, as for a child that runs inside a
    copy of the tree, the pinned rule names a path that is not this file, so the shard measures
    the file. The union derives the report's omissions from the run's list and passes the gate.
    The same file without the rule fails the gate.

    Parameters
    ----------
    project : Path
        The small project that runs the repository's runner.
    pinned : bool
        Whether the run's omit list pins the uncovered file.
    """
    (project / "src/sc_neurocore/legacy.py").write_text(_LEGACY, encoding="utf-8")
    # Keep the default-budget decision in the shard. Import the legacy module
    # alongside it so that its definition, but not its body, gets a real hit.
    (project / "tests/test_gamma.py").write_text(
        "import sc_neurocore.legacy\n" + _TESTS["test_gamma.py"], encoding="utf-8"
    )
    omit = f'omit = ["{_PINNED_RULE}"]\n' if pinned else ""
    (project / "pyproject.toml").write_text(
        _PYPROJECT.replace("branch = true\n", "branch = true\n" + omit), encoding="utf-8"
    )
    elsewhere = {"SC_NEUROCORE_SOURCE_ROOT": str(project / "another-checkout")}
    union = project / "union"
    union.mkdir()
    for index in (1, 2):
        shard = _run(project, f"--shard={index}/2", extra=elsewhere)
        assert shard.returncode == 0, shard.stdout + shard.stderr
        shutil.copy2(project / ".coverage", union / f".coverage.shard-{index}")

    raw = CoverageData(basename=str(union / ".coverage.shard-1"), read_only=True)
    raw.read()
    assert raw.lines("src/sc_neurocore/legacy.py") == [1]

    result = _run(project, f"--combine-from={union}", "--expect-shards=2", "--cov-fail-under=100")

    output = result.stdout + result.stderr
    if pinned:
        assert result.returncode == 0, output
        assert "legacy.py" not in result.stdout
        assert re.search(r"^TOTAL\s.*\s100\.00%$", result.stdout, re.MULTILINE)
    else:
        assert result.returncode != 0
        assert re.search(r"^src/sc_neurocore/legacy\.py\s+2\s+1\s", result.stdout, re.MULTILINE)
        assert "less than fail-under=100" in output


def test_shared_plan_runs_real_batches_and_records_exact_modules(project: Path) -> None:
    """Real pytest batches obey the shared plan and let the recorder verify completion."""
    artifact = project / "pytest-plan"
    artifact.mkdir()
    discovery = artifact / "coverage-modules.nul"
    discovery.write_bytes(_run(project, "--list-files").stdout.encode())
    (artifact / "compatibility-modules.nul").write_bytes(discovery.read_bytes())
    plan = artifact / "plan.json"
    history = project / "history"
    history.mkdir()

    def planner(*args: str) -> subprocess.CompletedProcess[str]:
        """Run the actual planner CLI in the small real-test checkout."""
        return subprocess.run(
            [sys.executable, "-m", "tools.pytest_shard_plan", *args],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=time_limit(60),
            check=False,
        )

    options = (
        f"--coverage-discovery={discovery}",
        f"--compatibility-discovery={discovery}",
        "--lanes=3.14",
        "--coverage-lane=3.14",
        "--shard-count=2",
        f"--history={history}",
        "--target-seconds=900",
    )
    planned = planner("create", *options, f"--output={plan}")
    assert planned.returncode == 0, planned.stderr
    assert "cold start" in planned.stdout
    reports = project / "pytest-reports"
    reports.mkdir()
    for index in (1, 2):
        result = _run(
            project, f"--shard={index}/2", "--lane=3.14", f"--shard-plan={plan}", "--no-cov"
        )
        assert result.returncode == 0, result.stdout + result.stderr
        (project / "test-results").rename(reports / f"test-results-py3.14-shard{index}")
    verify_script = next(
        step["run"]
        for step in ci_job("test-timings")["steps"]
        if "tools.pytest_shard_plan verify" in step.get("run", "")
    )

    def verify_checkout() -> subprocess.CompletedProcess[str]:
        """Execute the hosted verification step against the downloaded plan and real reports."""
        return subprocess.run(
            ["bash", "-eo", "pipefail", "-c", verify_script],
            cwd=project,
            env={
                **os.environ,
                "RUNNER_TEMP": str(project),
                "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            },
            capture_output=True,
            text=True,
            timeout=time_limit(60),
            check=False,
        )

    checked = verify_checkout()
    assert checked.returncode == 0, checked.stderr
    recorded = subprocess.run(
        [
            sys.executable,
            "tools/pytest_shards.py",
            "record",
            f"--reports={reports}",
            "--artifact-prefix=test-results-py3.14-shard",
            f"--output={history / '3.14.json'}",
        ],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )
    assert recorded.returncode == 0, recorded.stderr
    assert len(json.loads((history / "3.14.json").read_text())["durations"]) == len(_TESTS)
    warm = planner("create", *options, f"--output={project / 'warm-plan.json'}")
    assert warm.returncode == 0, warm.stderr
    assert "longest projected shard" in warm.stdout
    (project / "tests" / "test_omitted.py").write_text(_TESTS["test_gamma.py"], encoding="utf-8")
    rejected = verify_checkout()
    assert rejected.returncode != 0, "verification accepted an unplanned test in the checkout"
    assert "Plan does not match discovery for Python 3.14" in rejected.stderr
