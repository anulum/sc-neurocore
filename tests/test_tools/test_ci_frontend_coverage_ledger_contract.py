# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CI contract of the frontend coverage ledger

"""Guard the frontend coverage ledger in the hosted frontend job and in the frontend package.

The ledger only protects anything while the job runs its checker after the
Vitest suite, against the committed ledger, with the measurement the checker
reads. These cases fail when any of those links is removed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import yaml

from tools.ci_workflow_inventory import ci_job

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "studio" / "frontend"
UPLOAD_ARTIFACT = "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
LEDGER_SCHEMA = "sc-neurocore.studio-frontend-coverage-ledger.v2"


def _frontend_steps() -> list[dict[str, Any]]:
    """Return the parsed steps of the hosted frontend job."""
    return cast(list[dict[str, Any]], ci_job("frontend")["steps"])


def _step_index(steps: list[dict[str, Any]], name: str) -> int:
    """Return the index of the one step called ``name``."""
    matches = [index for index, step in enumerate(steps) if step.get("name") == name]
    assert len(matches) == 1, f"expected one step named {name!r}, found {len(matches)}"
    return matches[0]


def test_real_clock_checks_have_their_compiler_and_simulator() -> None:
    """Run model clock checks only after the engine and RTL runtime are present."""
    frontend = _frontend_steps()
    vitest = _step_index(frontend, "Vitest")
    assert _step_index(frontend, "Install live Studio backend dependencies") < vitest
    assert _step_index(frontend, "Install the matching engine for live compiler evidence") < vitest
    checks = [(frontend, vitest)]
    for filename, job in (("release-build", "build-and-verify"), ("publish", "build-python-dist")):
        path = ROOT / ".github" / "workflows" / f"{filename}.yml"
        steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["steps"]
        checks.append(
            (steps, _step_index(steps, "Replay through the installed Studio in a real browser"))
        )
    for steps, run in checks:
        install = _step_index(steps, "Install Icarus Verilog for Studio co-simulation")
        assert install < run
        assert "if" not in steps[install] and "continue-on-error" not in steps[install]
        assert steps[install]["run"].splitlines() == [
            "sudo apt-get update -qq",
            "sudo apt-get install -y -qq iverilog=12.0-2build2",
        ]


def test_the_frontend_job_checks_the_ledger_after_installing_and_testing() -> None:
    """Measure frontend coverage after the normal suite and locked backend setup."""
    steps = _frontend_steps()
    ledger = _step_index(steps, "Frontend coverage ledger")
    assert _step_index(steps, "Install frontend dependencies") < ledger
    assert _step_index(steps, "Vitest") < ledger
    install = _step_index(steps, "Install live Studio backend dependencies")
    assert install < ledger
    assert steps[install]["run"].splitlines() == [
        "python -m pip install --require-hashes -r requirements/runtime.txt -r requirements/hub.txt",
        "python -m pip install --require-hashes --only-binary :all: -r requirements/ci-torch-cpu.txt",
        "python tools/ci_install_editable_only.py",
    ]
    assert steps[ledger]["working-directory"] == "studio/frontend"
    assert steps[ledger]["shell"] == "bash"
    commands = steps[ledger]["run"].splitlines()
    assert commands == [
        'namespace="$RUNNER_TEMP/studio-frontend-graph-runtime"',
        'mkdir -p "$namespace"/{tmp,config,data,state,cache}',
        'export TMPDIR="$namespace/tmp"',
        'export XDG_CONFIG_HOME="$namespace/config" XDG_DATA_HOME="$namespace/data"',
        'export XDG_STATE_HOME="$namespace/state" XDG_CACHE_HOME="$namespace/cache"',
        'SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON="$(command -v python)"',
        "export SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON",
        "npm run test:coverage-ledger",
    ]
    assert "if" not in steps[ledger] and "continue-on-error" not in steps[ledger]


def test_the_frontend_job_keeps_the_measured_summary() -> None:
    """Every run keeps the summary it was judged on, so a first or disputed ledger can be read from it."""
    steps = _frontend_steps()
    upload = _step_index(steps, "Preserve the frontend coverage summary")
    assert upload == _step_index(steps, "Frontend coverage ledger") + 1
    step = steps[upload]
    assert step["if"] == "always()"
    assert step["uses"] == UPLOAD_ARTIFACT
    assert step["with"]["path"] == "studio/frontend/coverage/ledger/coverage-summary.json"
    assert step["with"]["if-no-files-found"] == "error"


def test_the_package_script_tests_the_checker_then_measures_then_checks() -> None:
    """The script runs the checker's tests at 100 %, the suite with coverage, then the check."""
    scripts = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))["scripts"]
    parts = [part.strip() for part in scripts["test:coverage-ledger"].split("&&")]
    assert parts[0].startswith("node --test --experimental-test-coverage")
    for threshold in ("lines", "branches", "functions"):
        assert f"--test-coverage-{threshold}=100" in parts[0]
    assert parts[0].endswith("scripts/coverage-ledger.node-test.ts")
    assert parts[1:] == [
        "npm run test:coverage-ratchet",
        "vitest run --config scripts/vitest.coverage.config.ts --coverage",
        "node scripts/coverage-ledger.ts check coverage/ledger/coverage-summary.json "
        "coverage-ledger.json",
    ]


def test_vitest_writes_the_summary_the_checker_reads() -> None:
    """Check the V8 report location and the serial runner for worker-backed job tests."""
    config = (FRONTEND / "vitest.config.ts").read_text(encoding="utf-8")
    for fragment in (
        'provider: "v8"',
        'import { frontendCoverageScope } from "./scripts/coverage-scope.ts"',
        "...frontendCoverageScope,",
        'reporter: ["text", "json-summary", "json"]',
        'reportsDirectory: "coverage/ledger"',
    ):
        assert fragment in config, fragment
    graph = (FRONTEND / "scripts" / "vitest.coverage.config.ts").read_text(encoding="utf-8")
    assert "coverage: { ...base.test?.coverage }" in graph
    assert 'extends: "./vitest.config.ts", test: { name: "frontend" }' in graph
    assert "include: nativeGraphTests" in graph
    assert "include: nativeCandidateTests" in graph
    native = (FRONTEND / "vitest.candidates.config.ts").read_text(encoding="utf-8")
    for case in (
        "src/candidateCatalogue.test.ts",
        "src/candidateJobs.test.ts",
        "src/components/CandidateCatalogueStart.test.tsx",
        "src/components/CandidatePanel.test.tsx",
        "e2e/candidate-jobs-live.test.tsx",
        "e2e/graph-jobs-live.test.ts",
        "e2e/graph-workspace-jobs-live.test.tsx",
        "e2e/graph-job-races-live.test.tsx",
        "src/components/GraphJobsPanel.test.tsx",
    ):
        assert f'"{case}"' in native
    # The job parser starts real supervised workers. The serial project must run
    # it once even when the ordinary browser tests have no Python environment.
    cases = native.partition("export const nativeCandidateTests = [")[2].partition("];")[0]
    reader = '"src/candidateJobs.test.ts"'
    assert reader in config
    assert cases.count(reader) == native.count(reader) == 1
    scope = (FRONTEND / "scripts" / "coverage-scope.ts").read_text(encoding="utf-8")
    for fragment in (
        'const executableSource = "**/*.{ts,tsx,mts,cts,js,jsx,mjs,cjs}";',
        "include: [executableSource]",
        '"**/*.{test,spec,node-test}.{ts,tsx,mts,cts,js,jsx,mjs,cjs}"',
        '"**/*.d.{ts,mts,cts}"',
        '"src/candidateTestServer.ts"',
        '"src/equationIrTestSupport.ts"',
    ):
        assert fragment in scope, fragment


def test_the_committed_ledger_is_sorted_and_licensed() -> None:
    """The licensed ledger records sorted measurements and descriptions of unfinished coverage."""
    path = FRONTEND / "coverage-ledger.json"
    ledger = json.loads(path.read_text(encoding="utf-8"))
    assert ledger["schema"] == LEDGER_SCHEMA
    files = ledger["files"]
    assert list(files) == sorted(files)
    assert files, "the ledger names no file"
    for name, entry in files.items():
        assert name.startswith("src/"), name
        measures = ("statements", "branches")
        percentages = [entry[measure] for measure in measures]
        assert all(type(value) in (int, float) and 0 <= value <= 100 for value in percentages), name
        if any(value < 100 for value in percentages):
            assert list(entry) == [*measures, "reason", "todo"], name
            for field in ("reason", "todo"):
                assert isinstance(entry[field], str) and entry[field].strip(), (name, field)
        else:
            assert list(entry) == list(measures), name
    assert (FRONTEND / "coverage-ledger.json.license").is_file()


def test_the_coverage_output_is_ignored() -> None:
    """The measurement is written to an ignored folder and never committed."""
    assert "studio/frontend/coverage/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
