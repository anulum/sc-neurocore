# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security workflow and scanner hardening contract tests

"""Verify CI workflow hardening, multi-language CodeQL, image-tag validation and Bandit rules."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_workflow(name: str) -> dict[str, Any]:
    """Load and parse one GitHub Actions workflow YAML file.

    Parameters
    ----------
    name : str
        Workflow filename relative to ``.github/workflows``.

    Returns
    -------
    dict[str, Any]
        Parsed YAML workflow mapping.
    """
    workflow_path = WORKFLOWS_DIR / name
    assert workflow_path.is_file(), f"Missing workflow: {workflow_path}"
    return cast(dict[str, Any], yaml.safe_load(workflow_path.read_text(encoding="utf-8")))


def _workflow_events(workflow: dict[str, Any]) -> dict[str, Any]:
    """Return the parsed ``on`` trigger mapping from a workflow document."""
    events = workflow.get("on")
    if events is None:
        events = cast(dict[Any, Any], workflow).get(True, {})
    return cast(dict[str, Any], events)


def _checkout_steps(workflow: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return every ``actions/checkout`` step paired with its job name."""
    found: list[tuple[str, dict[str, Any]]] = []
    for job_name, job in cast(dict[str, Any], workflow.get("jobs", {})).items():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps", []):
            if isinstance(step, dict) and str(step.get("uses", "")).startswith("actions/checkout@"):
                found.append((job_name, step))
    return found


def _started_by_path(script: str) -> set[str]:
    """Return the first word of every command of a shell script that is a path.

    Parameters
    ----------
    script : str
        Text of a ``run`` step.

    Returns
    -------
    set[str]
        Paths as written, without a leading ``./``.
    """
    without_lists = re.sub(r"\w+\+?=\([^)]*\)", "", script)  # A list of an array starts nothing.
    lines = re.sub(r"\\\n", " ", without_lists).splitlines()
    commands = (part.split() for line in lines for part in re.split(r"&&|\|\||[;|]", line))
    return {words[0].removeprefix("./") for words in commands if words and "/" in words[0]}


def test_a_script_that_a_step_starts_by_its_path_may_be_executed() -> None:
    """Git records the right to execute a file; without it the shell ends the step with 126."""
    listed = subprocess.run(
        ["git", "ls-files", "--stage"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    modes = {line.split("\t")[1]: line[:6] for line in listed.stdout.splitlines()}
    script = "cd a && ./b/c.sh \\\n  d/e.py\nlist=(\n  j/k.py\n)\nbash f/g.sh | h/i"
    assert _started_by_path(script) == {"b/c.sh", "h/i"}
    refused = [
        f"{path.name}: {command}"
        for path in sorted(WORKFLOWS_DIR.glob("*.yml"))
        for job in _load_workflow(path.name)["jobs"].values()
        for step in job.get("steps", [])
        for command in sorted(_started_by_path(step.get("run", "")))
        if modes.get(command, "100755") != "100755"
    ]
    assert not refused


def test_security_scanners_trigger_on_application_and_native_sources() -> None:
    """PR and push security scans must cover Python, Studio, Rust, tools and packaging paths."""
    workflow = _load_workflow("security-scanners.yml")
    events = _workflow_events(workflow)

    required_paths = {
        "src/**",
        "studio/**",
        "engine/**",
        "crates/**",
        "bridge/**",
        "tools/**",
        "deploy/**",
        "pyproject.toml",
        "Cargo.toml",
        "Cargo.lock",
    }
    push_paths = set(events["push"].get("paths", []))
    pr_paths = set(events["pull_request"].get("paths", []))

    assert required_paths <= push_paths
    assert required_paths <= pr_paths


def test_codeql_covers_python_typescript_actions_and_go_modules() -> None:
    """CodeQL must scan Python, Studio TypeScript, GitHub Actions and every tracked Go module."""
    workflow = _load_workflow("codeql.yml")
    jobs = cast(dict[str, Any], workflow["jobs"])

    analyze = cast(dict[str, Any], jobs["analyze"])
    assert analyze["permissions"]["security-events"] == "write"
    assert analyze["permissions"]["contents"] == "read"
    assert analyze["permissions"]["actions"] == "read"
    init_step = next(
        step
        for step in analyze["steps"]
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("github/codeql-action/init@")
    )
    languages = {
        item.strip()
        for item in str(init_step.get("with", {}).get("languages", "")).split(",")
        if item.strip()
    }
    assert {"python", "javascript-typescript", "actions"} <= languages
    assert init_step.get("with", {}).get("build-mode") == "none"

    assert "analyze-go" in jobs
    go_job = cast(dict[str, Any], jobs["analyze-go"])
    assert go_job["permissions"]["security-events"] == "write"
    assert go_job["permissions"]["contents"] == "read"
    go_steps = go_job["steps"]
    go_init = next(
        step
        for step in go_steps
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("github/codeql-action/init@")
    )
    assert go_init.get("with", {}).get("languages") == "go"
    assert go_init.get("with", {}).get("build-mode") == "manual"

    go_run_text = "\n".join(
        step["run"]
        for step in go_steps
        if isinstance(step, dict) and isinstance(step.get("run"), str)
    )
    assert "go build ./..." in go_run_text
    for go_mod in (
        "src/sc_neurocore/accel/go",
        "src/sc_neurocore/accel/go/services/aer_router",
        "src/sc_neurocore/accel/go/services/hil_debugger",
        "src/sc_neurocore/accel/go/services/services",
        "src/sc_neurocore/accel/go/services/services_ext",
    ):
        assert go_mod in go_run_text

    assert any(
        isinstance(step, dict)
        and str(step.get("uses", "")).startswith("github/codeql-action/analyze@")
        and step.get("with", {}).get("output") == "security/codeql-go-results"
        for step in go_steps
    )
    assert any(
        isinstance(step, dict)
        and str(step.get("uses", "")).startswith("actions/upload-artifact@")
        and step.get("with", {}).get("name") == "codeql-go-results"
        and step.get("with", {}).get("path") == "security/codeql-go-results"
        for step in go_steps
    )


def test_docker_workflow_validates_dispatched_image_tag_before_metadata() -> None:
    """Dispatched ``image_tag`` must be validated against strict OCI rules before metadata parsing."""
    workflow = _load_workflow("docker.yml")
    steps = cast(list[dict[str, Any]], workflow["jobs"]["build-push"]["steps"])

    validate_idx = next(
        (idx for idx, step in enumerate(steps) if step.get("name") == "Validate image tag"),
        None,
    )
    meta_idx = next(idx for idx, step in enumerate(steps) if step.get("name") == "Extract metadata")
    assert validate_idx is not None
    assert validate_idx < meta_idx

    validate_step = steps[validate_idx]
    assert validate_step.get("env", {}).get("IMAGE_TAG") == "${{ inputs.image_tag }}"
    script = cast(str, validate_step["run"])
    assert "${{" not in script

    for valid_tag in ("4.3.0", "v4.3.0-rc1", "release_2026.11"):
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            env={"IMAGE_TAG": valid_tag, "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Expected valid tag {valid_tag!r} to pass: {proc.stderr}"

    for bad_tag in (
        "foo\ntype=raw,value=latest",
        "foo\rtype=raw,value=latest",
        "latest",
        "LATEST",
        "-leading-dash",
        ".leading-dot",
        "tag with spaces",
        "a" * 129,
        "4.3.0,enable=true",
    ):
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            env={"IMAGE_TAG": bad_tag, "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected invalid tag {bad_tag!r} to be rejected"


def test_nir_canary_uses_hash_locked_base_and_isolated_nir_upgrade() -> None:
    """NIR canary must install hash-locked base deps before isolating the latest ``nir`` upgrade."""
    workflow = _load_workflow("nir-canary.yml")
    steps = cast(list[dict[str, Any]], workflow["jobs"]["nir-latest-canary"]["steps"])
    run_text = "\n".join(
        step["run"] for step in steps if isinstance(step, dict) and isinstance(step.get("run"), str)
    )

    assert "pip install --upgrade pip" not in run_text
    assert "pip install -e '.[dev]'" not in run_text
    assert "--require-hashes" in run_text
    assert "-r requirements/build.txt" in run_text
    assert "-r requirements/runtime.txt" in run_text
    assert "-r requirements/hub.txt" in run_text
    assert "-r requirements/ci-dev.txt" in run_text
    assert "--no-build-isolation --no-deps -e ." in run_text
    assert "pip install --no-deps --upgrade nir" in run_text


@pytest.mark.parametrize(
    "workflow_name",
    [
        "security-scanners.yml",
        "codeql.yml",
        "docker.yml",
        "nir-canary.yml",
        "v3-engine.yml",
    ],
)
def test_hardened_workflows_disable_checkout_credential_persistence(workflow_name: str) -> None:
    """Every checkout in the hardened workflows must set ``persist-credentials: false``."""
    workflow = _load_workflow(workflow_name)
    checkouts = _checkout_steps(workflow)
    assert checkouts, f"No actions/checkout steps found in {workflow_name}"
    for job_name, step in checkouts:
        assert step.get("with", {}).get("persist-credentials") is False, (
            f"{workflow_name} job {job_name!r} checkout omits persist-credentials: false"
        )


def test_v3_engine_workflow_triggers_on_and_tests_all_standalone_crates() -> None:
    """Require v3-engine workflow to trigger on ``crates/**`` and test all standalone crates."""
    workflow = _load_workflow("v3-engine.yml")
    events = _workflow_events(workflow)

    assert "crates/**" in set(events["push"].get("paths", []))
    assert "crates/**" in set(events["pull_request"].get("paths", []))

    rust_lint_steps = cast(list[dict[str, Any]], workflow["jobs"]["rust-lint"]["steps"])
    run_text = "\n".join(
        step["run"]
        for step in rust_lint_steps
        if isinstance(step, dict) and isinstance(step.get("run"), str)
    )
    crate_manifests = sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "crates").glob("*/Cargo.toml")
    )
    assert crate_manifests
    for manifest in crate_manifests:
        assert manifest in run_text, f"v3-engine.yml rust-lint omits standalone crate {manifest}"
    assert "cargo test --locked --manifest-path" in run_text


def test_bandit_policy_enforces_b307_eval_check() -> None:
    """Bandit must not globally skip B307 (``eval``) in ``pyproject.toml``."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    skips = set(pyproject["tool"]["bandit"]["skips"])
    assert "B307" not in skips


def test_gpu_waveform_encoder_evidence_refuses_xml_dtd_payloads() -> None:
    """JUnit evidence parsing must use defusedxml and reject DOCTYPE entity payloads."""
    from tools import gpu_waveform_encoder_evidence as evidence

    dtd_payload = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE testsuites [<!ENTITY bomb "aaaa">]>'
        "<testsuites><testsuite><testcase name='&bomb;'/></testsuite></testsuites>"
    )
    with pytest.raises(evidence.EvidenceError, match="cannot be parsed"):
        evidence._test_outcome(dtd_payload)
