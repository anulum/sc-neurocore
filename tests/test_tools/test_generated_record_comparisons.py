# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every script that compares a committed record is started on the hosted runners

"""A committed record that a script writes is compared with its inputs on every push.

A script under ``tools/`` or ``scripts/`` that takes ``--check`` tells whether what is
committed is still what it would write. That helps only while something starts it. So
every such script is started by a hook, which the hosted run repeats over all files, by a
step of a workflow, by the test that :data:`COMPARED_BY_TESTS` names, or by this module. A
new script that none of them starts fails here.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

#: The test that compares the committed record of a script, as file and function.
COMPARED_BY_TESTS = {
    "tools/accel_stub_triage.py": (
        "tests/test_accel_stub_triage.py",
        "test_the_committed_triage_is_current",
    ),
    "tools/asic_flow_record.py": (
        "tests/test_tools/test_asic_flow_record.py",
        "test_the_check_reads_every_record",
    ),
    "tools/emit_studio_manifest.py": (
        "tests/test_federation/test_studio_manifest_artifact.py",
        "test_committed_artifact_matches_the_producer",
    ),
    "tools/generate_backend_speed_table.py": (
        "tests/test_backend_speed_table.py",
        "test_the_committed_table_equals_a_fresh_generation",
    ),
    "tools/generate_evidence_seal_vectors.py": (
        "tests/test_tools_generate_evidence_seal_vectors.py",
        "test_check_passes_on_the_corpus_the_repository_stores",
    ),
    "tools/generate_model_descriptors.py": (
        "tests/test_tools/test_generate_model_descriptors.py",
        "test_committed_descriptor_corpus_is_in_sync",
    ),
    "tools/generate_studio_openapi.py": (
        "tests/test_tools/test_generate_studio_openapi.py",
        "test_committed_reference_is_current",
    ),
    "tools/hardware_path_support.py": (
        "tests/test_hardware_path_support_doc.py",
        "test_the_tracked_document_is_the_derivation_now",
    ),
    "tools/ice40_up5k_calibration.py": (
        "tests/test_tools/test_ice40_up5k_calibration.py",
        "test_the_committed_record_holds_and_the_constants_are_current",
    ),
    "tools/julia_lane_inventory.py": (
        "tests/test_julia_lane_inventory.py",
        "test_the_committed_inventory_is_current",
    ),
    "tools/lut_accuracy_report.py": (
        "tests/test_lut_accuracy_report.py",
        "test_committed_report_is_current",
    ),
    "tools/mnist_reproducibility_manifest.py": (
        "tests/test_tools/test_mnist_reproducibility_manifest.py",
        "test_mnist_reproducibility_manifest_check_mode_matches_committed_file",
    ),
    "tools/model_behaviour_report.py": (
        "tests/test_tools/test_model_behaviour_report.py",
        "test_the_committed_report_is_what_the_tool_computes",
    ),
    "tools/model_behaviour_variants.py": (
        "tests/test_tools/test_model_behaviour_variants.py",
        "test_the_committed_report_is_what_the_tool_computes",
    ),
    "tools/model_identity_ledger.py": (
        "tests/test_model_identity_ledger.py",
        "test_tracked_ledger_is_current",
    ),
    "tools/model_profile_ledger.py": (
        "tests/test_model_profile_ledger.py",
        "test_tracked_ledger_is_current",
    ),
    "tools/mojo_lane_inventory.py": (
        "tests/test_mojo_lane_inventory.py",
        "test_the_committed_inventory_is_current",
    ),
    "tools/readiness_evidence_ledger.py": (
        "tests/test_readiness_evidence_ledger.py",
        "test_tracked_ledger_is_current",
    ),
    "tools/reference_trace_evidence.py": (
        "tests/test_tools_reference_trace_evidence.py",
        "test_check_succeeds_while_every_trace_is_controlled",
    ),
    "tools/runtime_lock.py": (
        "tests/test_tools/test_runtime_lock.py",
        "test_check_and_inventory_agree",
    ),
    "tools/runtime_state_conformance.py": (
        "tests/test_tools_runtime_state_conformance.py",
        "test_the_committed_file_matches_the_live_contract",
    ),
    "tools/studio_readiness_seal.py": (
        "tests/test_studio_readiness_seal.py",
        "test_the_tool_checks_the_tracked_seal",
    ),
}
#: Scripts whose ``--check`` asks something else than whether a committed record is current.
OTHER_QUESTIONS = {
    "scripts/cosim_gen_and_check.py": "compares the trace of a simulation that was run before it",
    "tools/audit_model_docs.py": "tells which model pages still lack evidence; it is a work queue",
}
#: Quick comparisons that nothing else starts.
COMPARED_HERE = ("tools/readiness_evidence_index.py", "tools/rust_model_field_docs.py")


def _comparing_scripts() -> set[str]:
    """Return every tracked script that declares a ``--check`` option.

    Returns
    -------
    set[str]
        Repository-relative paths.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "tools/*.py", "scripts/*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    found = set()
    for path in filter(None, listed.stdout.split("\0")):
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                and any(isinstance(a, ast.Constant) and a.value == "--check" for a in node.args)
            ):
                found.add(path)
    return found


def _checked_script(command: str) -> str | None:
    """Return the script that a command line starts with ``--check``.

    Parameters
    ----------
    command : str
        One command line.

    Returns
    -------
    str | None
        The repository-relative path, or None for any other command.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if "--check" not in words or "python" not in words[:-1]:
        return None
    target = words[words.index("python") + 1]
    if target == "-m":
        target = words[words.index("-m") + 1].replace(".", "/") + ".py"
    return target


def _started_on_the_runners() -> set[str]:
    """Return the scripts that a hook, or a step of a workflow for pushes to main, starts.

    Returns
    -------
    set[str]
        Repository-relative paths of the scripts started with ``--check``.
    """
    hooks = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    commands = [str(hook.get("entry", "")) for repo in hooks["repos"] for hook in repo["hooks"]]
    for file in (ROOT / ".github/workflows").glob("*.yml"):
        workflow: dict[Any, Any] = yaml.safe_load(file.read_text(encoding="utf-8"))
        triggers = workflow.get("on", workflow.get(True))
        push = triggers.get("push") if isinstance(triggers, dict) else None
        # a filter on paths leaves out changes that make a record stale
        if not isinstance(push, dict) or push.keys() & {"tags", "paths"}:
            continue
        ignored = push.get("branches-ignore", [])
        if "main" in ignored or "main" not in push.get("branches", ["main"]):
            continue
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                commands += str(step.get("run", "")).replace("\\\n", " ").splitlines()
    return {script for command in commands if (script := _checked_script(command))}


def test_every_comparing_script_is_started() -> None:
    """A script with ``--check`` stands in one table, or a hook or a workflow starts it."""
    scripts, started = _comparing_scripts(), _started_on_the_runners()
    tables = [*COMPARED_BY_TESTS, *OTHER_QUESTIONS, *COMPARED_HERE]
    assert "tools/capability_manifest.py" in started
    assert sorted(scripts - started - set(tables)) == []
    assert sorted(set(tables) - scripts) == []
    assert sorted(started & set(tables)) == []
    assert len(tables) == len(set(tables))


@pytest.mark.parametrize("script", sorted(COMPARED_BY_TESTS))
def test_the_named_test_stands(script: str) -> None:
    """The file that compares the record holds the named test and names the script.

    Parameters
    ----------
    script : str
        A script whose record a test of its own compares.
    """
    file, function = COMPARED_BY_TESTS[script]
    source = (ROOT / file).read_text(encoding="utf-8")
    defined = {n.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}
    assert function in defined
    assert Path(script).stem in source


@pytest.mark.parametrize("script", COMPARED_HERE)
def test_the_committed_record_is_current(script: str) -> None:
    """The script finds nothing that it would write otherwise.

    Parameters
    ----------
    script : str
        A script that no hook, workflow or other test starts.
    """
    compared = subprocess.run(
        [sys.executable, script, "--check"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT)))},
        capture_output=True,
        text=True,
        check=False,
    )
    assert compared.returncode == 0, compared.stdout + compared.stderr
