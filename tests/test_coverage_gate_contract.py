# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python coverage threshold cross-surface contract

"""Keep local, preflight, and hosted Python coverage gates at exact closure."""

from __future__ import annotations

import ast
import configparser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, cast

import tomllib

import pytest
import yaml
from coverage import Coverage
from tools.ci_workflow_inventory import (
    ci_job,
    ci_job_text,
    ci_job_workflow_env,
    ci_jobs,
    ci_workflow_files,
)
from tools.host_limits import time_limit


_ROOT = Path(__file__).resolve().parents[1]


def _cov_thresholds(path: Path) -> tuple[int, ...]:
    """Return explicit pytest-cov thresholds from one owned command surface."""
    text = path.read_text(encoding="utf-8")
    return tuple(int(value) for value in re.findall(r"--cov-fail-under(?:=|\s+)(\d+)", text))


def test_python_coverage_threshold_is_exact_closure() -> None:
    """The canonical config drives preflight and must reject any missing statement."""
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["coverage"]["report"]["fail_under"] == 100


def test_python_coverage_reports_repository_source_only() -> None:
    """Extracted wheel copies measured in child interpreters are not part of the gate.

    The copies are recorded under temporary paths by package name. Reporting them
    fails once their directory is gone, and their lines are not repository source.
    """
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["coverage"]["run"]["source"] == ["sc_neurocore"]
    assert data["tool"]["coverage"]["report"]["include"] == ["src/sc_neurocore/*"]
    # No report-side list here: the configuration is handed to every child in one environment
    # entry, which Windows limits to 32,767 characters. The union step derives the report's
    # omissions from the run's one-file rules instead (tools/run_full_cov.sh).
    assert "omit" not in data["tool"]["coverage"]["report"]
    # A report-side pattern list would exclude lines outside the recorded ``exclude_lines``.
    assert "exclude_also" not in data["tool"]["coverage"]["report"]
    assert "ignore_errors" not in data["tool"]["coverage"]["report"]


def test_python_coverage_keeps_isolated_workers_and_watchdog_exits() -> None:
    """Native Python workers and immediate watchdog exits retain process-specific data."""
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(data["tool"]["coverage"]["run"]["patch"]) >= {"subprocess", "_exit"}
    assert data["tool"]["coverage"]["run"]["parallel"] is True
    assert "src/sc_neurocore" in data["tool"]["coverage"]["run"]["source_dirs"]
    assert data["tool"]["coverage"]["run"]["relative_files"] is True


def test_primary_coverage_requires_native_windows_refusal_evidence() -> None:
    """The aggregate cannot pass without the actual Windows test job and its data."""
    native = ci_job("shd-non-linux-refusal")
    assert native["runs-on"] == "windows-2025-vs2026"
    assert any(
        "tests/test_accel_shd_platform.py" in step.get("run", "") for step in native["steps"]
    )
    upload = next(
        step
        for step in native["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["include-hidden-files"] is True
    assert "shd-non-linux-refusal" in ci_job("test")["needs"]
    union = ci_job("coverage-union")
    assert "shd-non-linux-refusal" in union["needs"]
    download = next(
        step
        for step in union["steps"]
        if step.get("name") == "Retrieve actual Windows refusal coverage"
    )
    assert download["if"] == "${{ !cancelled() }}"
    assert download["with"]["name"] == upload["with"]["name"]
    aggregate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert aggregate["env"]["SCN_EXTRA_COVERAGE_DIR"] == download["with"]["path"]
    runner = (_ROOT / "tools/run_full_cov.sh").read_text()
    assert 'coverage combine --append --keep "$SCN_EXTRA_COVERAGE_DIR"' in runner
    assert runner.index("coverage combine --append") < runner.index(
        'coverage report "${omit_arguments[@]}" --skip-empty'
    )


def test_the_union_is_shown_on_every_run_and_excepts_only_registered_gpu_lines() -> None:
    """The union runs after failed legs, reads the GPU refusal leg, and gates through the register.

    Its verdict was skipped on every main run from 2026-11-17 while a shard failed first, so
    every step it needs runs unless the run is cancelled. The 100 % gate becomes the exception
    gate, and the software-adapter job that feeds it builds the engine with its gpu feature.
    """
    union = ci_job("coverage-union")
    assert "gpu-software-adapter-refusal" in union["needs"]
    steps = union["steps"]
    # Step 0 hardens the runner before anything can fail; the window starts at the first action after it.
    assert steps[0]["uses"].startswith("step-security/harden-runner@")
    first_needed = next(index for index, step in enumerate(steps) if index > 0 and "uses" in step)
    gate_index = next(
        i for i, step in enumerate(steps) if step.get("name") == "Coverage union gate"
    )
    for step in steps[first_needed : gate_index + 1]:
        assert step["if"] == "${{ !cancelled() }}", step.get("name", step.get("uses"))
    gate = steps[gate_index]
    assert gate["env"]["SCN_COVERAGE_EXCEPTION_GATE"] == "1"
    assert "python tools/studio_coverage_scope.py" in gate["run"].splitlines()
    retrieve = next(
        step
        for step in steps
        if step.get("with", {}).get("name") == "gpu-software-adapter-coverage"
    )
    assert retrieve["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]
    job = ci_job("gpu-software-adapter-refusal")
    runs = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "maturin build --release --locked --features gpu" in runs
    assert "mesa-vulkan-drivers=25.2.8-0ubuntu0.24.04.5" in runs
    assert "tests/test_waveform_gpu_software_adapter_refusal.py" in runs
    refusal = next(
        step for step in job["steps"] if "test_waveform_gpu_software" in step.get("run", "")
    )
    assert refusal["env"]["SC_NEUROCORE_REQUIRE_SOFTWARE_GPU_REFUSAL"] == "1"
    # The leg records data only and the union gates it: `coverage run` writes the data and applies
    # no threshold, where pytest-cov would apply the repository threshold to these two files alone.
    assert "python -m coverage run -m pytest -q -p no:cacheprovider" in refusal["run"]
    assert "--cov" not in refusal["run"]
    upload = next(
        step
        for step in job["steps"]
        if step.get("name") == "Preserve the software-adapter coverage"
    )
    assert upload["if"] == "always()" and upload["with"]["name"] == "gpu-software-adapter-coverage"
    runner = (_ROOT / "tools/run_full_cov.sh").read_text(encoding="utf-8")
    assert "python tools/coverage_exception_gate.py --coverage-json coverage.json" in runner


def test_the_union_counts_what_only_a_second_identity_reaches() -> None:
    """The two-identity job hands over its statements, and the union fails without them.

    Its branch measurement has a configuration of its own; the union's data are recorded under
    the repository's configuration, which alone they can be combined with.
    """
    job = ci_job("storage-identity-acceptance")
    record = next(
        step
        for step in job["steps"]
        if step.get("name") == "Record the acceptance's statements for the coverage union"
    )
    assert "SC_NEUROCORE_STORAGE_IDENTITY_ACCEPTANCE=1" in record["run"]
    assert "python -m coverage run -m pytest" in record["run"]
    assert "tests/test_studio_storage_identity_acceptance.py" in record["run"]
    assert "--rcfile" not in record["run"]
    upload = job["steps"][-1]
    assert upload["with"]["name"] == "storage-identity-coverage"
    assert f"COVERAGE_FILE={upload['with']['path']}.coverage.storage-identity" in record["run"]
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["include-hidden-files"] is True
    union = ci_job("coverage-union")
    assert "storage-identity-acceptance" in union["needs"]
    download = next(
        step
        for step in union["steps"]
        if step.get("with", {}).get("name") == "storage-identity-coverage"
    )
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]


def test_the_union_counts_what_only_an_installed_lean_reaches() -> None:
    """The proof job asks the package's check on its own Lean and hands over the statements."""
    job = ci_job("lean-proofs")
    record = next(
        step for step in job["steps"] if step.get("name") == "Ask the proof check of the package"
    )
    assert (
        "python -m coverage run -m pytest -q -p no:cacheprovider formal/lean/tests"
        in (record["run"])
    )
    assert 'ELAN_TOOLCHAIN="$(cat formal/lean/lean-toolchain)"' in record["run"]
    upload = job["steps"][-1]
    assert upload["with"]["name"] == "lean-proofs-coverage"
    assert upload["with"]["include-hidden-files"] is True
    assert upload["with"]["if-no-files-found"] == "error"
    assert record["env"]["COVERAGE_FILE"] == upload["with"]["path"] + ".coverage.lean-proofs"
    union = ci_job("coverage-union")
    assert "lean-proofs" in union["needs"]
    download = next(
        step
        for step in union["steps"]
        if step.get("with", {}).get("name") == "lean-proofs-coverage"
    )
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]
    assert '"$platform/.coverage.lean-proofs"' in gate["run"]


def test_the_union_counts_what_only_an_installed_meep_reaches() -> None:
    """The adapter runs against the locked Meep, in a job of its own, and its statements count."""
    workflow = yaml.safe_load((_ROOT / ".github/workflows/meep-reference.yml").read_text())
    (job,) = workflow["jobs"].values()
    record = next(step for step in job["steps"] if "coverage run" in step.get("run", ""))
    assert "pixi run --locked --manifest-path tools/meep/pixi.toml" in record["run"]
    assert "tests/test_optics/test_photonic_meep_simulation.py" in record["run"]
    upload = job["steps"][-1]
    assert upload["with"]["name"] == "meep-coverage"
    assert upload["with"]["include-hidden-files"] is True
    assert upload["with"]["if-no-files-found"] == "error"
    assert record["env"]["COVERAGE_FILE"] == upload["with"]["path"] + ".coverage.meep"
    union = ci_job("coverage-union")
    assert ci_job("test-meep-reference")["uses"] == "./.github/workflows/meep-reference.yml"
    assert "test-meep-reference" in union["needs"]
    download = next(
        step for step in union["steps"] if step.get("with", {}).get("name") == "meep-coverage"
    )
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]
    assert '"$platform/.coverage.meep"' in gate["run"]


def test_the_union_counts_the_statements_of_the_native_window() -> None:
    """The leg that opens real windows hands over its statements, and the union fails without them.

    The same files run twice there: once for the window's own branch gate, and once under the
    repository's configuration, which alone the union's data can be combined with.
    """
    steps = ci_job("test")["steps"]
    names = [step.get("name") for step in steps]
    run = steps[names.index("Native Studio application and exact coverage")]["run"]
    gate, _, union_run = run.partition("unset COVERAGE_RCFILE\n")
    tests = '-m pytest -q "${tests[@]}"'
    assert tests in gate and tests in union_run
    assert "python -m coverage report --show-missing" in gate
    upload = steps[names.index("Preserve the native window's coverage for the union")]
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["include-hidden-files"] is True
    folder = upload["with"]["path"].replace("${{ runner.temp }}", "$RUNNER_TEMP")
    assert f'COVERAGE_FILE="{folder}.coverage.studio-window"' in union_run
    union = ci_job("coverage-union")
    assert "test" in union["needs"]
    download = next(
        step
        for step in union["steps"]
        if step.get("with", {}).get("name") == upload["with"]["name"]
    )
    combined = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == combined["env"]["SCN_EXTRA_COVERAGE_DIR"]


def _desktop_bundle_jobs() -> dict[str, Any]:
    """Return the jobs of the bundle workflow that the main workflow reaches."""
    runtime = yaml.safe_load((_ROOT / ci_job("studio-desktop-runtime")["uses"]).read_text("utf-8"))
    bundle = yaml.safe_load((_ROOT / runtime["jobs"]["bundle"]["uses"]).read_text("utf-8"))
    return cast(dict[str, Any], bundle["jobs"])


def test_every_test_of_the_desktop_bundle_runs_in_one_shard(tmp_path: Path) -> None:
    """The workflow's own planning step gives each test on real bundles to one matrix shard."""
    jobs = _desktop_bundle_jobs()
    steps = {step.get("name"): step for step in jobs["bundle-runtime"]["steps"]}
    planned = subprocess.run(
        ["bash", "-c", steps["Plan every test of the bundle once, longest first"]["run"]],
        cwd=_ROOT,
        env={
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
            "PYTHONPATH": str(_ROOT),
            "RUNNER_TEMP": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert planned.returncode == 0, planned.stderr
    plan = json.loads((tmp_path / "studio-bundle/plan/plan.json").read_text(encoding="utf-8"))
    (shards,) = plan["lanes"].values()
    ran = [module for shard in shards for module in shard]
    folder = _ROOT / "studio/desktop/tests"
    expected = {
        path.relative_to(_ROOT).as_posix()
        for path in folder.glob("test_*.py")
        if "desktop_bundles" in (text := path.read_text(encoding="utf-8"))
        or "assembled_runtime" in text
    }
    assert expected and len(ran) == len(set(ran)) and set(ran) == expected
    matrix = jobs["bundle-acceptance"]["strategy"]["matrix"]["shard"]
    assert matrix == list(range(1, len(shards) + 1))


def test_the_union_counts_the_statements_of_the_desktop_installer() -> None:
    """The union takes what the tests on real bundles executed in the installer's modules.

    The shards of the bundle run beside those of the suite and record branches. Their own gate
    requires every branch; the union counts statements, so the workflow writes those out for
    exactly the installer's modules.
    """
    jobs = _desktop_bundle_jobs()
    settings = configparser.ConfigParser()
    settings.read(_ROOT / "studio/desktop/bundle-coverage.ini", encoding="utf-8")
    assert settings["report"]["fail_under"] == "100"
    assert settings["report"]["exclude_lines"] == ""
    steps = {step.get("name"): step for step in jobs["bundle-coverage"]["steps"]}
    record = steps["Record the installer's statements for the coverage union"]["run"]
    listed = re.search(r"for module in \(([^)]+)\):", record)
    assert listed is not None
    handed = {
        f"src/sc_neurocore/studio/desktop/{name}.py" for name in re.findall(r'"(\w+)"', listed[1])
    }
    assert handed | {"tools/compose_studio_bundle.py"} == set(settings["report"]["include"].split())
    upload = steps["Preserve the installer's statements"]["with"]
    assert upload["if-no-files-found"] == "error" and upload["include-hidden-files"] is True
    assert upload["path"].replace("${{ runner.temp }}", "$RUNNER_TEMP") + ".coverage." in record
    union = ci_job("coverage-union")
    download = next(
        step for step in union["steps"] if step.get("with", {}).get("name") == upload["name"]
    )
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]


def test_the_union_requires_the_success_of_every_job_it_needs() -> None:
    """Each job in the union's ``needs`` has its result required to be ``success``.

    The union runs after failed legs, and some legs upload their coverage even when they fail,
    so a needed job whose result nobody checks could fail while the required check passes.
    """
    union = ci_job("coverage-union")
    required: set[str] = set()
    for step in union["steps"]:
        run = str(step.get("run", ""))
        for variable, value in step.get("env", {}).items():
            needed = re.fullmatch(r"\$\{\{ needs\.([\w-]+)\.result \}\}", str(value))
            if needed and f'test "${variable}" = success' in run:
                required.add(needed.group(1))
    assert required == set(union["needs"])


def test_explicit_local_and_hosted_thresholds_match_canonical_gate() -> None:
    """Makefile and primary hosted CI must not weaken the canonical threshold."""
    assert _cov_thresholds(_ROOT / "Makefile") == (100,)
    hosted = tuple(value for path in ci_workflow_files() for value in _cov_thresholds(path))
    assert hosted == (100, 100, 100)


def test_qualified_nir_inference_closes_all_new_interoperability_modules() -> None:
    """Measure installed framework code without inheriting the global NIR omission."""
    job = ci_job("test-nir-interoperability")
    step = next(
        item
        for item in job["steps"]
        if item.get("name") == "Installed snnTorch graph identity and both inference directions"
    )
    assert step["if"] == "matrix.profile == 'snntorch'"
    commands = step["run"]
    assert "coverage run --rcfile=/dev/null --branch --omit=" in commands
    assert "coverage report --rcfile=/dev/null --omit= --fail-under=100" in commands
    for module in ("snntorch_bridge", "graph_identity", "execution_metadata"):
        assert f"*/nir_bridge/{module}.py" in commands


def test_the_union_counts_the_statements_of_both_nir_profiles() -> None:
    """The legs with snnTorch and with NIR 1.0.4 hand over what no shard can run.

    The installed package is measured there against a gate of its own; the union's data come
    from the checkout under the repository's configuration, which alone they combine with.
    """
    steps = ci_job("test-nir-interoperability")["steps"]
    record = next(
        step
        for step in steps
        if step.get("name") == "Record this profile's statements for the coverage union"
    )
    assert "if" not in record
    assert record["env"]["PYTHONPATH"] == "src:."
    assert record["env"]["SC_NEUROCORE_SOURCE_ROOT"] == "${{ github.workspace }}"
    assert "python -m coverage run -m pytest" in record["run"]
    assert "--rcfile" not in record["run"]
    for name in ("nir_versions", "snntorch_bridge", "snntorch_bridge_refusals"):
        assert f"tests/test_nir_bridge/test_{name}.py" in record["run"]
    upload = steps[steps.index(record) + 1]["with"]
    assert upload["if-no-files-found"] == "error"
    assert upload["include-hidden-files"] is True
    folder = upload["path"].replace("${{ runner.temp }}", "$RUNNER_TEMP")
    assert f'COVERAGE_FILE="{folder}.coverage.nir-${{{{ matrix.profile }}}}"' in record["run"]
    union = ci_job("coverage-union")
    assert "test-nir-interoperability" in union["needs"]
    pattern = upload["name"].replace("${{ matrix.profile }}", "*")
    download = next(
        step for step in union["steps"] if step.get("with", {}).get("pattern") == pattern
    )
    assert download["with"]["merge-multiple"] is True
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]


def test_the_union_counts_the_statements_of_the_optional_extras() -> None:
    """Each leg with an extra of its own hands over the statements that only it can run."""
    steps = ci_job("test-optional-extras")["steps"]
    record = next(step for step in steps if step.get("name") == "Run optional selector")
    assert "if" not in record
    assert record["env"]["SC_NEUROCORE_SOURCE_ROOT"] == "${{ github.workspace }}"
    assert "python -m coverage run -m pytest" in record["run"]
    assert "--rcfile" not in record["run"]
    upload = steps[steps.index(record) + 1]["with"]
    assert upload["if-no-files-found"] == "error"
    assert upload["include-hidden-files"] is True
    folder = upload["path"].replace("${{ runner.temp }}", "$RUNNER_TEMP")
    assert f'COVERAGE_FILE="{folder}.coverage.${{{{ matrix.name }}}}"' in record["run"]
    union = ci_job("coverage-union")
    assert "test-optional-extras" in union["needs"]
    pattern = upload["name"].replace("${{ matrix.name }}", "*")
    download = next(
        step for step in union["steps"] if step.get("with", {}).get("pattern") == pattern
    )
    assert download["with"]["merge-multiple"] is True
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert download["with"]["path"] == gate["env"]["SCN_EXTRA_COVERAGE_DIR"]


def test_the_mpi_leg_runs_with_the_engine_of_this_run() -> None:
    """The statements that step a rank through the engine are reached in this leg alone."""
    job = ci_job("test-optional-extras")
    assert job["needs"] == ["test-engine-wheels"]
    steps = [step for step in job["steps"] if step.get("if") == "matrix.name == 'mpi'"]
    retrieve, install = steps
    producer = ci_job("test-engine-wheels")["steps"][-1]
    python = next(
        step["with"]["python-version"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    expected = producer["with"]["name"].replace("${{ matrix.python-version }}", python)
    assert retrieve["with"]["name"] == expected
    assert retrieve["with"]["path"] == f"{install['working-directory']}/engine-wheel"
    assert "pip install --no-deps engine-wheel/sc_neurocore_engine-*.whl" in install["run"]
    names = [step.get("name") for step in job["steps"]]
    assert names.index(install["name"]) < names.index("Run optional selector")


def test_hosted_full_suite_uses_memory_reclaiming_batches() -> None:
    """Run every matrix leg in bounded batches without weakening coverage."""
    workflow_text = ci_job_text("test")
    start = workflow_text.index("- name: Test + coverage")
    end = workflow_text.index("\n      - name:", start + 1)
    step = workflow_text[start:end]

    assert step.count("bash tools/run_full_cov.sh --batch-size=384") == 2
    assert step.count('--shard="${{ matrix.shard-index }}/$SCN_CI_SHARD_COUNT"') == 2
    assert step.count('--shard-plan="$RUNNER_TEMP/pytest-plan/plan.json"') == 2
    assert step.count('--lane="${{ matrix.python-minor }}"') == 2
    assert "--batch-size=384 --no-cov" in step
    assert "--cov-fail-under" not in step
    assert "pytest -n auto" not in step

    # Every leg stays below the hosted runner's six-hour limit; coverage shards have five.
    assert ci_job("test")["timeout-minutes"] == "${{ matrix.coverage && 300 || 240 }}"


def test_sharded_coverage_is_gated_once_on_the_complete_union() -> None:
    """Coverage shards cover the suite once; the required check gates their union.

    A skipped union job would report success to branch protection, so it must run
    after any outcome and refuse unless every shard published its data.
    """
    test = ci_job("test")
    matrix = test["strategy"]["matrix"]
    include = matrix["include"]
    assert matrix["python-minor"] == ["3.14", "3.15"]
    assert (
        matrix["shard-index"] == "${{ fromJSON(needs.test-timing-baseline.outputs.shard-indices) }}"
    )
    assert int(ci_job_workflow_env("test")["SCN_CI_SHARD_COUNT"]) == 8
    coverage = [leg for leg in include if leg.get("coverage") is True]
    assert coverage == [{"python-minor": "3.14", "python-version": "3.14.11", "coverage": True}]
    assert {"python-minor": "3.15", "python-version": "3.15.3"} in include
    assert "matrix.shard-index" in test["name"]
    assert "matrix.coverage" in test["name"]

    stage, preserve = test["steps"][-2:]
    assert stage["if"] == preserve["if"] == "always() && matrix.coverage"
    assert ".coverage.shard-${{ matrix.shard-index }}" in stage["run"]
    assert preserve["with"]["name"] == "coverage-data-shard-${{ matrix.shard-index }}"
    assert preserve["with"]["include-hidden-files"] is True
    assert preserve["with"]["if-no-files-found"] == "error"

    union = ci_job("coverage-union")
    assert union["name"] == "test (3.14)"
    assert union["if"] == "${{ !cancelled() }}"
    assert {"test", "test-timings"} <= set(union["needs"])
    retrieve = next(
        step for step in union["steps"] if step.get("name") == "Retrieve every coverage shard"
    )
    assert retrieve["with"]["pattern"] == "coverage-data-shard-*"
    assert retrieve["with"]["merge-multiple"] is True
    gate = next(step for step in union["steps"] if step.get("name") == "Coverage union gate")
    assert '--combine-from="$RUNNER_TEMP/coverage-shards"' in gate["run"]
    assert '--expect-shards="$SCN_CI_SHARD_COUNT"' in gate["run"]
    assert "--cov-fail-under=100" in gate["run"]
    assert "coverage-union" in ci_job("build")["needs"]
    assert union["steps"][0]["uses"].startswith("step-security/harden-runner@")
    readiness = union["steps"][1]
    assert readiness["env"] == {
        "TEST_RESULT": "${{ needs.test.result }}",
        "SHARD_PLAN_RESULT": "${{ needs.test-timings.result }}",
        "WINDOWS_RESULT": "${{ needs.shd-non-linux-refusal.result }}",
        "RECORDER_RESULT": "${{ needs.recorder-coverage.result }}",
        "GPU_REFUSAL_RESULT": "${{ needs.gpu-software-adapter-refusal.result }}",
        "STORAGE_IDENTITY_RESULT": "${{ needs.storage-identity-acceptance.result }}",
        "NIR_INTEROPERABILITY_RESULT": "${{ needs.test-nir-interoperability.result }}",
        "OPTIONAL_EXTRAS_RESULT": "${{ needs.test-optional-extras.result }}",
        "MEEP_RESULT": "${{ needs.test-meep-reference.result }}",
        "DESKTOP_BUNDLE_RESULT": "${{ needs.studio-desktop-runtime.result }}",
        "FRONTEND_COVERAGE_RESULT": "${{ needs.frontend-coverage-ratchet.result }}",
        "LEAN_PROOFS_RESULT": "${{ needs.lean-proofs.result }}",
    }
    assert readiness["run"] == (
        'test "$TEST_RESULT" = success && test "$SHARD_PLAN_RESULT" = success '
        '&& test "$WINDOWS_RESULT" = success '
        '&& test "$RECORDER_RESULT" = success && test "$GPU_REFUSAL_RESULT" = success '
        '&& test "$STORAGE_IDENTITY_RESULT" = success '
        '&& test "$NIR_INTEROPERABILITY_RESULT" = success '
        '&& test "$OPTIONAL_EXTRAS_RESULT" = success && test "$MEEP_RESULT" = success '
        '&& test "$DESKTOP_BUNDLE_RESULT" = success '
        '&& test "$FRONTEND_COVERAGE_RESULT" = success '
        '&& test "$LEAN_PROOFS_RESULT" = success'
    )
    compatibility = ci_job("compatibility-union")
    assert compatibility["name"] == "test (3.15)"
    assert compatibility["needs"] == ["test"]
    assert compatibility["if"] == "${{ !cancelled() }}"
    assert compatibility["steps"][0]["uses"].startswith("step-security/harden-runner@")
    assert compatibility["steps"][1]["env"] == {"TEST_RESULT": "${{ needs.test.result }}"}
    assert compatibility["steps"][1]["run"] == 'test "$TEST_RESULT" = success'


def test_hosted_shards_share_current_abi_wheels_and_one_execution_plan() -> None:
    """Every shard consumes its ABI's current artefact and the same run's module plan."""
    jobs = {name: job.body for name, job in ci_jobs().items()}
    test = jobs["test"]
    builders = jobs["test-engine-wheels"]
    assert builders["strategy"]["matrix"]["python-version"] == [
        row["python-version"]
        for row in test["strategy"]["matrix"]["include"]
        if "python-version" in row
    ]
    assert builders["runs-on"] == test["runs-on"] == "ubuntu-24.04"
    assert {"test-engine-wheels", "test-timing-baseline"} <= set(test["needs"])
    build = next(
        step
        for step in builders["steps"]
        if step.get("name") == "Build the current engine once per Python ABI"
    )
    assert 'maturin build --release --locked --out "$RUNNER_TEMP/engine-wheel"' in build["run"]
    producer = builders["steps"][-1]
    consumer = next(
        step
        for step in test["steps"]
        if step.get("name") == "Retrieve this run's ABI-matching engine"
    )
    assert consumer["with"]["name"] == producer["with"]["name"]
    install = next(step for step in test["steps"] if step.get("name") == "Install package")
    assert install["env"]["SC_NEUROCORE_CI_ENGINE_WHEEL_DIR"] == consumer["with"]["path"]
    cache = next(step for step in builders["steps"] if step.get("id") == "engine-wheel")
    assert "restore-keys" not in cache["with"]
    for source in ("engine/src/**", "bridge/vendor/**", "Cargo.lock", "requirements/maturin.txt"):
        assert source in cache["with"]["key"]
    timing_consumer = next(
        step
        for step in test["steps"]
        if step.get("name") == "Retrieve this run's pytest shard plan"
    )
    assert (
        timing_consumer["with"]["name"] == jobs["test-timing-baseline"]["steps"][-1]["with"]["name"]
    )
    assert jobs["test-timings"]["if"] == "${{ !cancelled() && needs.test.result == 'success' }}"
    assert jobs["test-timings"]["needs"] == ["test"]
    timing_steps = jobs["test-timings"]["steps"]
    install = next(
        index
        for index, step in enumerate(timing_steps)
        if step.get("run") == "python -m pip install --require-hashes -r requirements/runtime.txt"
    )
    record = next(
        index
        for index, step in enumerate(timing_steps)
        if "tools/pytest_shards.py record" in step.get("run", "")
    )
    assert install < record, "the report parser needs the hash-locked defusedxml first"
    verify = next(
        index
        for index, step in enumerate(timing_steps)
        if "tools.pytest_shard_plan verify" in step.get("run", "")
    )
    assert install < verify < record
    planner = next(
        step["run"] for step in jobs["test-timing-baseline"]["steps"] if step.get("id") == "plan"
    )
    assert "--lanes=3.14,3.15 --coverage-lane=3.14 " in planner
    assert '--shard-count="$SCN_CI_SHARD_COUNT"' in planner
    assert "--coverage-lane=3.14" in timing_steps[verify]["run"]
    assert "for lane in 3.14 3.15; do" in timing_steps[record]["run"]
    assert '--artifact-prefix="test-results-py${lane}-shard"' in timing_steps[record]["run"]
    assert (
        '--previous="$RUNNER_TEMP/pytest-plan/history/${lane}.json"' in timing_steps[record]["run"]
    )
    assert '--output="$directory/${lane}.json"' in timing_steps[record]["run"]
    patterns = [step.get("with", {}).get("pattern") for step in timing_steps]
    assert "test-results-py*-shard*" in patterns, "the plan is verified against every lane"
    commands = timing_steps[verify]["run"]
    assert '--coverage-discovery="$RUNNER_TEMP/coverage-modules.nul"' in commands
    assert '--compatibility-discovery="$RUNNER_TEMP/compatibility-modules.nul"' in commands
    assert timing_steps[-1]["with"]["name"] == "pytest-verified-timing-history"
    assert "github.event_name == 'push'" in timing_steps[-1]["if"]


def test_test_timing_cache_is_written_after_every_successful_main_ci_gate() -> None:
    """The last main-push job advances the cache only after every earlier CI job passes."""
    jobs = {name: job.body for name, job in ci_jobs().items()}
    publisher = jobs["publish-test-timings"]
    assert set(publisher["needs"]) == set(jobs) - {"publish-test-timings"}
    assert (
        publisher["if"]
        == "${{ success() && github.event_name == 'push' && github.ref == 'refs/heads/main' }}"
    )
    harden, retrieve, save = publisher["steps"]
    assert harden["uses"].startswith("step-security/harden-runner@")
    assert retrieve["with"]["name"] == jobs["test-timings"]["steps"][-1]["with"]["name"]
    restore = next(
        step
        for step in jobs["test-timing-baseline"]["steps"]
        if step.get("uses", "").startswith("actions/cache/restore@")
    )
    assert save["uses"].startswith("actions/cache/save@")
    assert retrieve["with"]["path"] == save["with"]["path"] == restore["with"]["path"]
    assert save["with"]["key"] == restore["with"]["key"]
    assert save["with"]["key"].startswith(restore["with"]["restore-keys"])


def test_batched_runner_collects_every_pytest_module_and_unions_coverage() -> None:
    """The OOM repair must retain complete discovery and the exact coverage gate."""
    runner = (_ROOT / "tools/run_full_cov.sh").read_text(encoding="utf-8")
    assert "find tests -type f" in runner
    assert "-name 'test_*.py'" in runner
    assert "-name '*_test.py'" in runner
    assert "--cov=sc_neurocore --cov-append --cov-report=" in runner
    assert "--cov-fail-under=0" in runner
    assert "DEFAULT_COV_FAIL_UNDER=100" in runner
    assert '--fail-under="$cov_fail_under"' in runner
    assert 'python -m coverage xml "${omit_arguments[@]}" -o coverage.xml' in runner
    assert "test-results-batch-%03d.xml" in runner
    assert '! $coverage && [[ "$path" == "tests/test_catalogue_formal_smoke.py" ]]' in runner
    assert "index = shard_index - 1; index < ${#test_files[@]}; index += shard_count" in runner
    assert "((${#shard_files[@]} != expect_shards))" in runner


def test_nagumo_sato_and_sc_map_exact_coverage_and_parity_is_hosted() -> None:
    """Both preserved map identities need branch and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index(
        "- name: Nagumo-Sato and SC adaptive-map exact coverage and backend parity"
    )
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "src/sc_neurocore/neurons/models/nagumo_sato_map_neuron.py" in step
    assert "src/sc_neurocore/neurons/models/sc_adaptive_threshold_map_neuron.py" in step
    assert "tests/test_model_nagumo_sato_map_neuron.py" in step
    assert "tests/test_nagumo_sato_map_backends.py" in step
    assert "tests/test_model_sc_adaptive_threshold_map_neuron.py" in step
    assert "tests/test_sc_adaptive_threshold_map_backends.py" in step
    assert "tests/test_model_kilinc_bhatt_map_neuron.py" in step
    assert "tests/test_kilinc_bhatt_map_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_ih_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted channel model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: Ih exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 3 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/ih_neuron.py'" in step
    assert "tests/test_model_ih_neuron.py" in step
    assert "tests/test_ih_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_persistent_na_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted INaP model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: PersistentNa exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 3 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/persistent_na_neuron.py'" in step
    assert "tests/test_model_persistent_na_neuron.py" in step
    assert "tests/test_persistent_na_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_nmda_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted NMDA channel model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: NMDA exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 3 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/nmda_neuron.py'" in step
    assert "tests/test_model_nmda_neuron.py" in step
    assert "tests/test_nmda_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_sk_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted SK channel model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: SK exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 3 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/sk_neuron.py'" in step
    assert "tests/test_model_sk_neuron.py" in step
    assert "tests/test_sk_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_ttype_ca_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted T-type model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: TTypeCa exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 3 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/ttype_ca_neuron.py'" in step
    assert "tests/test_model_ttype_ca_neuron.py" in step
    assert "tests/test_ttype_ca_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_glm_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted GLM model needs an explicit branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: GLM exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/glm_neuron.py'" in step
    assert "tests/test_model_glm_neuron_glm_atomicity.py" in step
    assert "tests/test_glm_neuron_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_mainen_sejnowski_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The omitted two-compartment model needs a branch gate and backend custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: MainenSejnowski exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "--include='src/sc_neurocore/neurons/models/mainen_sejnowski.py'" in step
    assert "tests/test_model_mainen_sejnowski_ms_atomicity.py" in step
    assert "tests/test_mainen_sejnowski_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_tc_lif_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The TC-LIF family (canonical + both SC identities) needs branch custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: TwoCompartmentLIF exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "src/sc_neurocore/neurons/models/tc_lif.py" in step
    assert "src/sc_neurocore/neurons/models/sc_leaky_tc_lif.py" in step
    assert "src/sc_neurocore/neurons/models/sc_exponential_tc_lif.py" in step
    assert "tests/test_model_tc_lif_atomicity.py" in step
    assert "tests/test_tc_lif_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_psn_exact_coverage_and_backend_parity_is_hosted() -> None:
    """The sliding PSN family (canonical + SC identity) needs branch custody."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: ParallelSpiking exact coverage and backend parity")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "src/sc_neurocore/neurons/models/psn.py" in step
    assert "src/sc_neurocore/neurons/models/sc_resetting_psn.py" in step
    assert "tests/test_model_psn_atomicity.py" in step
    assert "tests/test_psn_backends.py" in step
    assert "--fail-under=100 --show-missing" in step


def test_hdc_exact_coverage_is_hosted() -> None:
    """The rebuilt HDC surface needs an explicit branch gate."""
    workflow = ci_job_text("test")
    start = workflow.index("- name: HDC exact coverage")
    end = workflow.index("\n      - name:", start + 1)
    step = workflow[start:end]

    assert "&& matrix.coverage && matrix.shard-index == 4 }}" in step
    assert "--rcfile=/dev/null --branch" in step
    assert "src/sc_neurocore/hdc/base.py" in step
    assert "src/sc_neurocore/hdc/classifier.py" in step
    assert "tests/test_hdc/" in step
    assert "--fail-under=100 --show-missing" in step


def test_exactly_one_primary_matrix_leg_carries_native_desktop_admission() -> None:
    """Require exactly one primary interpreter in the test matrix.

    Native desktop and browser admission run once. Other focused gates are
    distributed among the four coverage shards, without changing their commands.
    """
    include = ci_job("test")["strategy"]["matrix"]["include"]
    primary_legs = [leg for leg in include if leg.get("primary") is True]
    assert len(primary_legs) == 1, (
        "the test matrix must declare exactly one primary leg; "
        f"found {len(primary_legs)} of {len(include)}"
    )
    assert primary_legs[0] == {"python-minor": "3.14", "shard-index": 1, "primary": True}


def test_recorder_branch_floor_is_a_required_primary_dependency() -> None:
    """Keep native recorder inputs and the unchanged production floor mandatory."""
    import yaml

    recorder = ci_job("recorder-coverage")
    assert recorder["needs"] == ["test", "shd-non-linux-refusal"]
    assert recorder["if"] == "${{ !cancelled() }}"
    assert recorder["uses"] == "./.github/workflows/recorder-coverage.yml"
    assert "recorder-coverage" in ci_job("coverage-union")["needs"]
    reusable = yaml.safe_load((_ROOT / recorder["uses"]).read_text())
    job = reusable["jobs"]["recorder-coverage"]
    assert job["env"]["RECORDER_COVERAGE_FLOOR"] == "98.417721518987"
    downloads = [
        step["with"]["name"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert downloads == ["facet-recorder-linux-coverage", "facet-recorder-windows-coverage"]
    floor = next(
        step
        for step in job["steps"]
        if step.get("name") == "Enforce the production recorder branch floor"
    )
    assert floor["run"].count('--fail-under="$RECORDER_COVERAGE_FLOOR"') == 2
    assert "continue-on-error" not in recorder
    assert "continue-on-error" not in floor


_RECORDER_SOURCES = (
    "tools/facet_receipt.py",
    "tools/facet_receipt_evidence.py",
    "tools/facet_receipt_runtime.py",
)
_RECORDER_MODULES = frozenset(
    path.removesuffix(".py").replace("/", ".") for path in _RECORDER_SOURCES
)


def _windows_side(test: ast.expr) -> str | None:
    """Name the side of an ``if`` that only Windows takes, from its platform test.

    Parameters
    ----------
    test : ast.expr
        The ``if`` statement's condition.

    Returns
    -------
    str | None
        ``"body"`` for ``sys.platform == "win32"``; ``"orelse"`` for
        ``sys.platform != "win32"``, alone or as an ``and`` operand; ``None``
        when the condition does not read ``sys.platform``.
    """
    operands = (
        test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
    )
    for operand in operands:
        if (
            isinstance(operand, ast.Compare)
            and ast.unparse(operand.left) == "sys.platform"
            and len(operand.ops) == 1
            and ast.unparse(operand.comparators[0]) == "'win32'"
        ):
            if isinstance(operand.ops[0], ast.NotEq):
                return "orelse"
            if isinstance(operand.ops[0], ast.Eq) and operand is test:
                return "body"
    assert "sys.platform" not in ast.unparse(test), (
        f"unsupported platform test at line {test.lineno}: {ast.unparse(test)}"
    )
    return None


def _windows_only_code(source: str) -> tuple[set[int], set[tuple[int, int]]]:
    """Derive the statements and branch arcs that only a Windows run executes.

    The Windows side of a platform test (see `_windows_side`) runs on Windows
    alone. Every statement inside it is Windows-only, and so is every arc out of
    an ``if`` inside it. The arc from the platform test into that side is
    Windows-only too; a test without an ``else`` hands Windows to the statement
    after it. A construct whose arcs this does not model is refused by name.

    Parameters
    ----------
    source : str
        One recorder module's text.

    Returns
    -------
    tuple[set[int], set[tuple[int, int]]]
        The Windows-only statement lines and branch arcs, numbered as coverage
        numbers them.
    """
    lines: set[int] = set()
    arcs: set[tuple[int, int]] = set()

    def false_side(statement: ast.If, after: int | None) -> int:
        if statement.orelse:
            return statement.orelse[0].lineno
        assert after is not None, f"no statement follows line {statement.lineno} in its block"
        return after

    def windows_only(block: list[ast.stmt], follower: int | None) -> None:
        for index, statement in enumerate(block):
            after = block[index + 1].lineno if index + 1 < len(block) else follower
            lines.add(statement.lineno)
            if isinstance(statement, ast.If):
                arcs.add((statement.lineno, statement.body[0].lineno))
                arcs.add((statement.lineno, false_side(statement, after)))
                windows_only(statement.body, after)
                windows_only(statement.orelse, after)
            elif isinstance(statement, ast.With):
                windows_only(statement.body, None)
            else:
                assert not any(
                    isinstance(child, ast.stmt) for child in ast.iter_child_nodes(statement)
                ), f"unmodelled Windows-only construct at line {statement.lineno}"

    def visit(block: list[ast.stmt], follower: int | None) -> None:
        for index, statement in enumerate(block):
            after = block[index + 1].lineno if index + 1 < len(block) else follower
            if isinstance(statement, ast.If):
                side = _windows_side(statement.test)
                if side == "body":
                    arcs.add((statement.lineno, statement.body[0].lineno))
                    windows_only(statement.body, after)
                    visit(statement.orelse, after)
                elif side == "orelse":
                    arcs.add((statement.lineno, false_side(statement, after)))
                    windows_only(statement.orelse, after)
                    visit(statement.body, after)
                else:
                    visit(statement.body, after)
                    visit(statement.orelse, after)
                continue
            for field in ("body", "orelse", "finalbody"):
                children = getattr(statement, field, None)
                if isinstance(children, list):
                    visit(children, None)
            for handler in getattr(statement, "handlers", []):
                visit(handler.body, None)

    visit(ast.parse(source).body, None)
    return lines, arcs


def _heredoc_program(run: str) -> ast.Module:
    """Parse the Python heredoc of one workflow step.

    Parameters
    ----------
    run : str
        The step's shell text.

    Returns
    -------
    ast.Module
        The program between ``python - <<'PY'`` and its closing ``PY`` line.
    """
    match = re.search(r"^python - <<'PY'\n(.*?)\nPY$", run, re.DOTALL | re.MULTILINE)
    assert match is not None, "the step must run one Python heredoc"
    return ast.parse(match.group(1))


def _recorder_allowances(
    job: dict[str, Any],
) -> tuple[set[int], dict[str, tuple[set[int], set[tuple[int, int]]]]]:
    """Read the Windows-only lines that the recorder job's two Python steps pin.

    Parameters
    ----------
    job : dict[str, Any]
        The reusable workflow's ``recorder-coverage`` job.

    Returns
    -------
    tuple[set[int], dict[str, tuple[set[int], set[tuple[int, int]]]]]
        The lines the proof step requires Windows to have run, and the floor
        step's allowed missing lines and branch arcs per recorder source.
    """
    steps = {step.get("name"): step for step in job["steps"]}
    proof = _heredoc_program(steps["Prove canonical paths and actual Windows contribution"]["run"])
    native = [
        node.value.right
        for node in ast.walk(proof)
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["native_lines"]
        and isinstance(node.value, ast.BinOp)
    ]
    assert len(native) == 1, "the proof step must pin its Windows-only lines once"
    floor = _heredoc_program(steps["Enforce the production recorder branch floor"]["run"])
    allowed = [
        node.value
        for node in ast.walk(floor)
        if isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == "allowed"
    ]
    assert len(allowed) == 1 and isinstance(allowed[0], ast.Dict), (
        "the floor must pin one allowance table"
    )
    table: dict[str, tuple[set[int], set[tuple[int, int]]]] = {}
    for key, value in zip(allowed[0].keys, allowed[0].values, strict=True):
        assert key is not None and isinstance(value, ast.Tuple) and len(value.elts) == 2
        lines: set[int]
        arcs: set[tuple[int, int]]
        lines, arcs = (
            set() if ast.unparse(part) == "set()" else ast.literal_eval(part) for part in value.elts
        )
        table[ast.literal_eval(key)] = (lines, arcs)
    return ast.literal_eval(native[0]), table


def test_windows_only_derivation_reproduces_the_reviewed_allowances() -> None:
    """The derivation gives the pinned sets that were reviewed against the original layout.

    The recorder at ``de9cc74c7`` placed its Windows-only code at lines 75-76
    and 170-171; those numbers and six branches were the reviewed allowance.
    """
    source = """\
import sys
def read(descriptor, size):
    if size == 0:
        return b""
    if sys.platform == "win32":
        with open(descriptor) as captured:
            return captured
    return b""
if sys.platform != "win32":
    def wait():
        return None
def run(process, timed_out):
    try:
        code = process.wait()
        if sys.platform != "win32" and os.name == "posix":
            wait()
        captured = read(1, 2)
    except OSError:
        pass
    if timed_out:
        if sys.platform != "win32" and os.name == "posix":
            os.killpg(process.pid, 9)
        elif process.poll() is None:
            process.kill()
        code = process.wait()
    return code
"""
    lines, arcs = _windows_only_code(source)
    assert lines == {6, 7, 23, 24}
    assert arcs == {(5, 6), (9, 12), (15, 17), (21, 23), (23, 24), (23, 25)}


def test_windows_only_derivation_follows_both_sides_of_a_nested_if() -> None:
    """Both arcs out of an ``if`` inside a Windows-only block are Windows-only."""
    source = """\
import sys
if sys.platform == "win32":
    if flag:
        value = 1
    else:
        value = 2
else:
    value = 3
done = value
"""
    lines, arcs = _windows_only_code(source)
    assert lines == {3, 4, 6}
    assert arcs == {(2, 3), (3, 4), (3, 6)}


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            'import sys\nif sys.platform == "win32" and flag:\n    pass\n',
            "unsupported platform test at line 2",
        ),
        (
            'import sys\nif sys.platform == "win32":\n    for item in items:\n        pass\n',
            "unmodelled",
        ),
        ('import sys\nif sys.platform != "win32":\n    pass\n', "no statement follows line 2"),
    ],
)
def test_windows_only_derivation_refuses_what_it_does_not_model(source: str, message: str) -> None:
    """An unmodelled platform shape fails by name instead of yielding a wrong set.

    Parameters
    ----------
    source : str
        A module with one unmodelled shape.
    message : str
        The text the refusal must carry.
    """
    with pytest.raises(AssertionError, match=message):
        _windows_only_code(source)


def test_recorder_windows_allowances_follow_the_recorder_source() -> None:
    """The recorder job's pinned Windows-only numbers move with the source.

    Both Python steps of ``recorder-coverage.yml`` pin coverage numbers: the
    proof requires Windows to have run one of the Windows-only lines, and the
    floor allows exactly those lines and branches to stay uncovered. A source
    edit above them shifts the numbers, which the job only notices after the
    push. Each pinned set must equal the one derived from the current source.
    """
    import yaml

    reusable = yaml.safe_load(
        (_ROOT / ".github/workflows/recorder-coverage.yml").read_text(encoding="utf-8")
    )
    native, table = _recorder_allowances(reusable["jobs"]["recorder-coverage"])
    derived = {
        path: _windows_only_code((_ROOT / path).read_text(encoding="utf-8"))
        for path in _RECORDER_SOURCES
    }
    assert set(table) == set(_RECORDER_SOURCES)
    for path in _RECORDER_SOURCES:
        assert table[path] == derived[path], (
            f"{path}: the floor pins {table[path]}, the source derives {derived[path]}"
        )
    assert native == derived["tools/facet_receipt_evidence.py"][0], (
        f"the proof pins {native}, the source derives {derived['tools/facet_receipt_evidence.py'][0]}"
    )


def _imports_a_recorder_tool(path: Path) -> bool:
    """Report whether a test module imports one of the recorder tools.

    Parameters
    ----------
    path : Path
        A test module.

    Returns
    -------
    bool
        True when an ``import`` anywhere in the module names a recorder module.
    """
    text = path.read_text(encoding="utf-8")
    if "facet_receipt" not in text:
        return False
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import) and any(
            alias.name in _RECORDER_MODULES for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module in _RECORDER_MODULES:
                return True
            if any(f"{node.module}.{alias.name}" in _RECORDER_MODULES for alias in node.names):
                return True
    return False


@pytest.mark.parametrize(
    ("text", "imports"),
    [
        ("import tools.facet_receipt_evidence\n", True),
        ("from tools.facet_receipt import run_command\n", True),
        ("from tools import facet_receipt_runtime\n", True),
        ("def check():\n    from tools.facet_receipt_evidence import capture_execution\n", True),
        ("from tools import helper\nfrom . import facet_receipt\n", False),
        ("NAME = 'tools/facet_receipt.py'\n", False),
        ("import json\n", False),
    ],
)
def test_recorder_import_reader_names_each_import_form(
    tmp_path: Path, text: str, imports: bool
) -> None:
    """Every import form counts; a path in data or a relative import does not.

    Parameters
    ----------
    tmp_path : Path
        Folder for the probed module.
    text : str
        The module's text.
    imports : bool
        Whether the module imports a recorder tool.
    """
    module = tmp_path / "test_probe.py"
    module.write_text(text, encoding="utf-8")
    assert _imports_a_recorder_tool(module) is imports


def test_every_recorder_importing_test_feeds_the_linux_recorder_data() -> None:
    """A recorder test outside the primary producer leaves its lines to the floor.

    The recorder floor reads the primary leg's listed tests and the Windows
    reaping test only. A test module that imports a recorder tool but is not
    listed covers its lines in the ordinary shards alone; the floor then
    refuses those lines as uncovered portable statements after the push.
    """
    producer = [
        step
        for step in ci_job("test")["steps"]
        if step.get("name") == "Recorder execution and publication branch coverage"
    ]
    assert len(producer) == 1
    listed = set(re.findall(r"\btests/\S+\.py\b", producer[0]["run"]))
    importing = {
        path.relative_to(_ROOT).as_posix()
        for path in (_ROOT / "tests").rglob("test_*.py")
        if _imports_a_recorder_tool(path)
    }
    assert "tests/test_facet_receipt_process.py" in importing
    assert importing <= listed, (
        f"recorder tests the producer does not run: {sorted(importing - listed)}"
    )


@pytest.mark.parametrize(
    "variable",
    [
        "RECORDER_RESULT",
        "GPU_REFUSAL_RESULT",
        "STORAGE_IDENTITY_RESULT",
        "NIR_INTEROPERABILITY_RESULT",
        "OPTIONAL_EXTRAS_RESULT",
        "MEEP_RESULT",
        "DESKTOP_BUNDLE_RESULT",
        "FRONTEND_COVERAGE_RESULT",
        "LEAN_PROOFS_RESULT",
        "SHARD_PLAN_RESULT",
    ],
)
@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", None])
def test_evidence_result_controls_the_actual_primary_union_shell(
    variable: str, result: str | None
) -> None:
    """Execute the real union guard with every terminal result and with missing evidence.

    Parameters
    ----------
    variable : str
        The guard's variable that carries the job result under test.
    result : str | None
        The job result, or None when its evidence is missing. Only success admits the union.
    """
    import os
    import subprocess

    guard = ci_job("coverage-union")["steps"][1]
    environment = dict(os.environ)
    environment.update(
        TEST_RESULT="success",
        SHARD_PLAN_RESULT="success",
        WINDOWS_RESULT="success",
        RECORDER_RESULT="success",
        GPU_REFUSAL_RESULT="success",
        STORAGE_IDENTITY_RESULT="success",
        NIR_INTEROPERABILITY_RESULT="success",
        OPTIONAL_EXTRAS_RESULT="success",
        MEEP_RESULT="success",
        DESKTOP_BUNDLE_RESULT="success",
        FRONTEND_COVERAGE_RESULT="success",
        LEAN_PROOFS_RESULT="success",
    )
    if result is None:
        del environment[variable]
    else:
        environment[variable] = result
    completed = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", guard["run"]],
        env=environment,
        capture_output=True,
        text=True,
        timeout=time_limit(10),
        check=False,
    )
    assert (completed.returncode == 0) == (result == "success")


def test_the_coverage_configuration_fits_one_windows_environment_entry() -> None:
    """Coverage hands its configuration to each child in one entry; Windows allows 32,767 characters."""
    previous = os.environ.pop("SC_NEUROCORE_SOURCE_ROOT", None)
    try:
        serialized = Coverage(config_file=str(_ROOT / "pyproject.toml")).config.serialize()
    finally:
        if previous is not None:
            os.environ["SC_NEUROCORE_SOURCE_ROOT"] = previous
    assert len(serialized) < 30_000, len(serialized)


def test_the_union_report_omits_the_one_file_rules_of_the_run() -> None:
    """The union derives the report's omissions from the run's list and passes them to every report."""
    runner = (_ROOT / "tools/run_full_cov.sh").read_text(encoding="utf-8")
    assert 'prefix = "${SC_NEUROCORE_SOURCE_ROOT-*}/"' in runner
    for command in ("report", "json", "xml", "html"):
        assert re.search(rf'python -m coverage {command} "\$\{{omit_arguments\[@\]\}}"', runner), (
            command
        )
    assert "python -m coverage report --skip-empty" not in runner.replace(
        'python -m coverage report "${omit_arguments[@]}" --skip-empty', ""
    )
