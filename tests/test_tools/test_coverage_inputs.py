# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Coverage input acceptance

"""Run the input checker against real Studio measurements and child processes."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, cast

from coverage import CoverageData
import pytest
import yaml

from tools.ci_workflow_inventory import ci_job
from tools.coverage_inputs import main
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[2]
_CHECK = [sys.executable, "tools/coverage_inputs.py"]


def _run(*args: str | Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Invoke the checker or the hosted shell command from the checkout."""
    return subprocess.run(
        args,
        cwd=_ROOT,
        env={**os.environ, **env},
        text=True,
        capture_output=True,
        timeout=time_limit(60),
        check=False,
    )


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Record one public allocation calculation and an idle interpreter.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Allocate the isolated measurement directory shared by these cases.

    Returns
    -------
    tuple[Path, Path]
        Parallel measurements from the parent and its unmeasured child.
    """
    folder = tmp_path_factory.mktemp("budget")
    config = folder / "profile.ini"
    config.write_text(
        "[run]\nparallel=True\npatch=subprocess\ninclude=*/constructor_buffer_budget.py\n"
    )
    program = folder / "budget.py"
    program.write_text(
        "from runpy import run_path\n"
        "import subprocess, sys\n"
        "count = run_path(sys.argv[1])['constructor_buffer_elements']\n"
        "assert count('AmariNeuralField', {'n':7}) == 63\n"
        "subprocess.run([sys.executable, '-c', 'print(1)'], check=True, timeout=float(sys.argv[2]))\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COVERAGE_", "COV_CORE_", "PYTEST_"))
    }
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            f"--rcfile={config}",
            program,
            _ROOT / "src/sc_neurocore/studio/constructor_buffer_budget.py",
            str(time_limit(30)),
        ],
        cwd=folder,
        env=env,
        text=True,
        capture_output=True,
        timeout=time_limit(60),
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    files = list(folder.glob(".coverage.*"))
    assert len(files) == 2
    selected = {}
    for path in files:
        data = CoverageData(basename=str(path), read_only=True)
        data.read()
        selected[bool(data.measured_files())] = path
    return selected[True], selected[False]


def test_idle_child_cannot_stand_in_for_a_second_run(traces: tuple[Path, Path]) -> None:
    """Require each producer to contribute even if its sibling supplied every line."""
    active, idle = traces
    result = _run(*_CHECK, "--group", idle, active, "--parallel", active.parent / ".coverage")
    assert result.returncode == 0, result.stderr
    for option in ("--group", "--each"):
        result = _run(*_CHECK, "--group", active, option, idle)
        assert result.returncode == 1 and idle.name in result.stderr


def test_trailing_damage_survives_for_diagnosis(tmp_path: Path, traces: tuple[Path, Path]) -> None:
    """Check every file after a positive observation without modifying the data."""
    active, idle = traces
    cut = tmp_path / "cut"
    content = active.read_bytes()[:32]
    cut.write_bytes(content)
    result = _run(*_CHECK, "--group", active, idle, cut)
    assert result.returncode == 1 and cut.name in result.stderr
    assert cut.read_bytes() == content

    lost = tmp_path / "never-written"
    result = _run(*_CHECK, "--group", active, lost)
    assert result.returncode == 1 and lost.name in result.stderr
    assert not lost.exists()


def test_parallel_prefix_is_literal_and_requires_a_run(
    tmp_path: Path, traces: tuple[Path, Path]
) -> None:
    """Keep journals, adjacent producer names and nested branch files out of a run."""
    active, _ = traces
    prefix = tmp_path / "[clock].data"
    (tmp_path / "branches").mkdir()
    shutil.copyfile(active, tmp_path / "branches" / "[clock].data.1")
    shutil.copyfile(active, tmp_path / "[clock].data-extra.1")
    (tmp_path / "[clock].data.1-journal").write_bytes(b"journal")
    result = _run(*_CHECK, "--parallel", prefix)
    assert result.returncode == 1 and prefix.name in result.stderr
    shutil.copyfile(active, tmp_path / "[clock].data.1")
    assert main(["--parallel", str(prefix)]) == 0
    assert _run(*_CHECK).returncode == 2


def test_a_module_that_nothing_ran_is_no_measurement(tmp_path: Path) -> None:
    """Coverage records the unrun modules of a named source with no line of them executed."""
    package = tmp_path / "source"
    package.mkdir()
    source = _ROOT / "src/sc_neurocore/studio/platform/evidence_limits.py"
    shutil.copy2(source, package)
    program = tmp_path / "program.py"
    program.write_text("print(1)\n")
    trace = tmp_path / "unrun.data"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COVERAGE_", "COV_CORE_"))}
    run = subprocess.run(
        [sys.executable, "-m", "coverage", "run", "--rcfile=/dev/null", f"--data-file={trace}"]
        + [f"--source={package}", str(program)],
        env=env,
        text=True,
        capture_output=True,
        timeout=time_limit(60),
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert _lines(trace) == {source.name: set()}

    result = _run(*_CHECK, "--each", trace)

    assert result.returncode == 1 and trace.name in result.stderr


_PLATFORM_TRACES = (
    "windows",
    "studio-bundle",
    "gpu-software-adapter.1",
    "lean-proofs.1",
    "meep.1",
    "storage-identity.1",
    "nir-snntorch.1",
    "nir-sinabs.1",
    "studio-window.1",
)


@pytest.mark.parametrize("lost", _PLATFORM_TRACES)
def test_the_platform_gate_requires_every_producer(
    tmp_path: Path, traces: tuple[Path, Path], lost: str
) -> None:
    """Let one platform leave only an idle child's trace, then the measurement as well.

    Parameters
    ----------
    tmp_path : Path
        Stands for the folder that receives the traces of the platform jobs.
    traces : tuple[Path, Path]
        Measurements of a run and of its idle child.
    lost : str
        Name of the trace whose producer executed no measured line.
    """
    active, idle = traces
    gate = _step(ci_job("coverage-union"), "Coverage union gate")
    check, _, _ = gate["run"].partition("bash tools/run_full_cov.sh")
    for name in _PLATFORM_TRACES:
        shutil.copyfile(idle if name == lost else active, tmp_path / f".coverage.{name}")
    producer = f".coverage.{lost.removesuffix('.1')}"
    result = _run("bash", "-ec", check, SCN_EXTRA_COVERAGE_DIR=str(tmp_path))
    assert result.returncode == 1 and producer in result.stderr

    second = producer + ".2" if lost.endswith(".1") else producer
    shutil.copyfile(active, tmp_path / second)
    result = _run("bash", "-ec", check, SCN_EXTRA_COVERAGE_DIR=str(tmp_path))
    assert result.returncode == 0, result.stderr


def _desktop_job(workflow: str, name: str) -> dict[str, Any]:
    """Read one job of a desktop workflow, which the CI inventory does not list."""
    text = (_ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
    return cast(dict[str, Any], yaml.safe_load(text)["jobs"][name])


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    """Find a step by the name shown in the job's log."""
    found = next(step for step in job["steps"] if step.get("name") == name)
    return cast(dict[str, Any], found)


def _coverage_paths(
    job: dict[str, Any], step: dict[str, Any], temp: Path, shard: int = 0
) -> dict[str, str]:
    """Resolve the data file and the settings that a step names, on this host."""
    declared = {**job.get("env", {}), **step["env"]}
    known = {"runner.temp": temp, "github.workspace": _ROOT, "matrix.shard": shard}
    return {
        name: re.sub(r"\$\{\{ (\S+) \}\}", lambda found: str(known[found[1]]), declared[name])
        for name in ("COVERAGE_FILE", "COVERAGE_RCFILE")
    }


def _lay_traces(prefix: Path, traces: tuple[Path, Path], loss: str) -> dict[Path, bytes]:
    """Leave what one run wrote, a parent and its idle child, after the named loss."""
    content: dict[Path, bytes] = {}
    for trace, lost in zip(traces, (("missing", "idle"), ("missing",)), strict=True):
        if loss not in lost:
            name = prefix.name + trace.name.removeprefix(".coverage")
            content[prefix.with_name(name)] = trace.read_bytes()
    if loss == "cut":
        child = list(content)[-1]
        content[child] = content[child][:32]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for path, data in content.items():
        path.write_bytes(data)
    return content


def _merge(
    job: dict[str, Any], step: dict[str, Any], temp: Path
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run a step's own commands from the end of its test run up to its report."""
    before_report = step["run"].partition("coverage report")[0].rpartition("\n")[0]
    tests, _, merge = before_report.rpartition('--basetemp="$namespace/pytest"\n')
    folder = "".join(re.findall(r"^namespace=.*\n", tests, re.MULTILINE))
    assert "coverage combine" in merge
    paths = _coverage_paths(job, step, temp)
    result = _run("bash", "-ec", folder + merge, RUNNER_TEMP=str(temp), **paths)
    return result, Path(paths["COVERAGE_FILE"])


def _lines(path: Path) -> dict[str, set[int]]:
    """Read a trace's executed lines by file name, since a merge shortens the paths."""
    data = CoverageData(basename=str(path), read_only=True)
    data.read()
    return {Path(source).name: set(data.lines(source) or ()) for source in data.measured_files()}


@pytest.mark.parametrize("loss", ["missing", "idle", "cut"])
def test_desktop_bundle_merge_needs_every_shard(
    tmp_path: Path, traces: tuple[Path, Path], loss: str
) -> None:
    """Lose each matrix shard in turn although the others measured the same lines.

    Parameters
    ----------
    tmp_path : Path
        Stands for the runner's temporary folder, one per lost shard.
    traces : tuple[Path, Path]
        Measurements of a run and of its idle child.
    loss : str
        No file of the shard, only its idle child's, or a child's file cut short.
    """
    acceptance = _desktop_job("studio-desktop-bundle.yml", "bundle-acceptance")
    measured = _step(acceptance, "Install, update, roll back and remove the real bundles")
    union = _desktop_job("studio-desktop-bundle.yml", "bundle-coverage")
    gate = _step(union, "Require every statement and branch of the bundle and its installer")
    shards = acceptance["strategy"]["matrix"]["shard"]
    for lost in (None, *shards):
        temp = tmp_path / f"lost-{lost}"
        files: dict[Path, bytes] = {}
        for shard in shards:
            prefix = Path(_coverage_paths(acceptance, measured, temp, shard)["COVERAGE_FILE"])
            files |= _lay_traces(prefix, traces, loss if shard == lost else "")
        result, merged = _merge(union, gate, temp)
        if lost is None:
            assert result.returncode == 0, result.stdout + result.stderr
            assert _lines(merged) == _lines(traces[0])
            continue
        lost_prefix = Path(_coverage_paths(acceptance, measured, temp, lost)["COVERAGE_FILE"])
        assert result.returncode == 1 and lost_prefix.name in result.stderr, result.stderr
        assert not merged.exists()
        assert {path: path.read_bytes() for path in files} == files


@pytest.mark.parametrize(
    "name",
    [
        "Reproduce complete delivery archives and install extracted bytes",
        "Exercise real installation and require complete branch coverage",
    ],
)
def test_desktop_installation_merges_need_every_trace(
    tmp_path: Path, traces: tuple[Path, Path], name: str
) -> None:
    """Refuse a lost or damaged measurement in both parts of the installation lane.

    Parameters
    ----------
    tmp_path : Path
        Stands for the runner's temporary folder, one per loss.
    traces : tuple[Path, Path]
        Measurements of a run and of its idle child.
    name : str
        Step that runs its tests and merges what they measured.
    """
    job = _desktop_job("studio-desktop-installation.yml", "installation")
    step = _step(job, name)
    for loss in ("", "missing", "idle", "cut"):
        temp = tmp_path / f"loss-{loss}"
        prefix = Path(_coverage_paths(job, step, temp)["COVERAGE_FILE"])
        files = _lay_traces(prefix, traces, loss)
        result, merged = _merge(job, step, temp)
        if not loss:
            assert result.returncode == 0, result.stdout + result.stderr
            assert _lines(merged) == _lines(traces[0])
            continue
        assert result.returncode == 1 and prefix.name in result.stderr, result.stderr
        assert not merged.exists()
        assert {path: path.read_bytes() for path in files} == files


def test_desktop_runtime_merge_needs_every_trace(tmp_path: Path, traces: tuple[Path, Path]) -> None:
    """Run the check between the cohort and its merge on complete, lost and damaged traces.

    Parameters
    ----------
    tmp_path : Path
        Stands for the runner's temporary folder, one per loss.
    traces : tuple[Path, Path]
        Measurements of a run and of its idle child.
    """
    job = _desktop_job("studio-desktop-runtime.yml", "assembly")
    script = _step(job, "Qualify the complete six-module cohort and exact coverage")["run"]
    imports, _, body = script.partition("python - <<'PY'\n")[2].partition("root = Path.cwd()\n")
    before_merge, _, merge = body.partition("for name, arguments in [\n")
    check = before_merge.rpartition("environment=environment\n)\n")[2]
    assert check and '("combine", ["combine"' in merge
    for loss in ("", "missing", "idle", "cut"):
        diagnostics = tmp_path / f"loss-{loss}"
        prefix = diagnostics / ".coverage"
        files = _lay_traces(prefix, traces, loss)
        names = (
            f"diagnostics, deadline = Path({str(diagnostics)!r}), time.time() + {time_limit(60)}\n"
        )
        result = _run(
            sys.executable, "-c", imports + names + check, COVERAGE_FILE=str(prefix), PYTHONPATH="."
        )
        assert (result.returncode == 0) == (not loss), result.stderr
        said = (diagnostics / "coverage-inputs" / "stderr").read_text(encoding="utf-8")
        assert (prefix.name in said) == bool(loss), said
        assert {path: path.read_bytes() for path in files} == files
