# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Release and publish workflow supply-chain hardening tests

"""Verify least-privilege job isolation, security gating, locked builds, and frontend SBOMs."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, cast

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_workflow(name: str) -> dict[str, Any]:
    """Load one workflow YAML mapping from ``.github/workflows``."""
    path = REPO_ROOT / ".github" / "workflows" / name
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return cast(dict[str, Any], loaded)


def _run_text(job: dict[str, Any]) -> str:
    """Concatenate all shell ``run`` scripts in ``job``."""
    return "\n".join(
        step["run"] for step in job.get("steps", []) if isinstance(step, dict) and "run" in step
    )


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the unique step named ``name`` inside ``job``."""
    found = [
        step for step in job.get("steps", []) if isinstance(step, dict) and step.get("name") == name
    ]
    assert len(found) == 1, f"expected single step {name!r}, found {len(found)}"
    return cast(dict[str, Any], found[0])


def test_publish_jobs_are_gated_on_read_only_security_sweep() -> None:
    """No PyPI or crates.io upload may run unless the read-only security sweep passes."""
    workflow = _load_workflow("publish.yml")
    assert workflow["permissions"] == {}
    jobs = workflow["jobs"]
    assert "security-sweep" in jobs
    sweep = jobs["security-sweep"]
    assert sweep["permissions"] == {"contents": "read"}
    sweep_run = _run_text(sweep)
    assert "tools/security_scan/release_security_sweep.py" in sweep_run
    assert "--include-fuzz" in sweep_run

    for publish_job in ("publish-python-pypi", "publish-engine-pypi", "publish-crate"):
        needs = jobs[publish_job]["needs"]
        needs_list = [needs] if isinstance(needs, str) else list(needs)
        assert "security-sweep" in needs_list, f"{publish_job} must depend on security-sweep"


def test_publish_workflow_enforces_least_privilege_and_locked_builds() -> None:
    """Build/verify jobs stay contents:read, Python builds follow the recipe, cargo uses --locked."""
    jobs = _load_workflow("publish.yml")["jobs"]
    for job_name in (
        "security-sweep",
        "build-python-dist",
        "build-engine-wheels",
        "build-engine-linux-arm",
        "smoke-engine-wheels",
        "dry-run-crate",
        "publish-crate",
    ):
        assert jobs[job_name].get("permissions") == {"contents": "read"}, job_name

    assert jobs["publish-python-pypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-engine-pypi"]["permissions"] == {"id-token": "write"}

    build_python_run = _run_text(jobs["build-python-dist"])
    assert "python tools/build_release_payload.py --output dist" in build_python_run
    assert "cargo publish --manifest-path engine/Cargo.toml --locked" in _run_text(
        jobs["publish-crate"]
    )


def test_release_workflow_splits_read_only_build_from_privileged_publish() -> None:
    """Build, install, test, and scan run with contents:read; only attest/publish hold write tokens.

    The build and the attestation run in the reusable ``release-build.yml``, which
    ``release.yml`` calls; the attest job, like the release job, only handles the built bundle.
    """
    workflow = _load_workflow("release.yml")
    assert workflow["permissions"] == {}
    jobs = workflow["jobs"]
    assert set(jobs) == {"build-and-verify", "release", "archive-documentation"}
    assert jobs["archive-documentation"]["permissions"] == {"actions": "write"}
    assert jobs["build-and-verify"]["uses"] == "./.github/workflows/release-build.yml"

    build_workflow = _load_workflow("release-build.yml")
    assert build_workflow["permissions"] == {}
    build_jobs = build_workflow["jobs"]
    assert set(build_jobs) == {"build-and-verify", "reproduce", "attest"}
    assert build_jobs["reproduce"]["permissions"] == {"contents": "read"}
    builder = build_jobs["build-and-verify"]
    assert builder["permissions"] == {"contents": "read"}
    builder_run = _run_text(builder)
    assert "-r requirements/build.txt -r requirements/release.txt" in builder_run
    assert "python tools/build_release_payload.py --output dist" in builder_run

    publisher = jobs["release"]
    needs = publisher["needs"]
    needs_list = [needs] if isinstance(needs, str) else list(needs)
    assert needs_list == ["build-and-verify"]
    assert publisher["permissions"] == {"contents": "write"}
    attester = build_jobs["attest"]
    assert attester["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
    }
    for privileged in (publisher, attester):
        privileged_run = _run_text(privileged)
        for forbidden in (
            "pip install",
            "npm ci",
            "npm run",
            "go install",
            "cargo install",
            "python -m build",
            "build_release_payload.py",
            "playwright",
            "apt-get",
        ):
            assert forbidden not in privileged_run, (
                f"privileged release job must not run {forbidden!r}"
            )


def test_release_workflow_emits_frontend_sbom_uses_runner_temp_and_verifies_bundle(
    tmp_path: Path,
) -> None:
    """Release emits a CycloneDX SBOM for studio/frontend, avoids /tmp, and verifies bundle digests."""
    for workflow_name in ("release.yml", "release-build.yml"):
        raw_text = (REPO_ROOT / ".github" / "workflows" / workflow_name).read_text(encoding="utf-8")
        assert "/tmp/release_notes.md" not in raw_text

    jobs = _load_workflow("release.yml")["jobs"]
    builder = _load_workflow("release-build.yml")["jobs"]["build-and-verify"]
    sbom_run = _step(builder, "Generate SBOM")["run"]
    assert (
        "syft scan file:studio/frontend/package-lock.json -o cyclonedx-json=sbom-studio-frontend.json"
        in sbom_run
    )
    notes_run = _step(builder, "Release notes for this tag")["run"]
    assert "sbom-studio-frontend.json" in notes_run
    assert "$RUNNER_TEMP/release_notes.md" in notes_run

    # Execute the privileged release job's real bundle verification step against valid & tampered bundles
    verify_script = _step(jobs["release"], "Verify staged release bundle")["run"]
    bundle = tmp_path / "release-bundle"
    bundle.mkdir()
    sample = bundle / "sbom-studio-frontend.json"
    sample.write_bytes(b'{"bomFormat":"CycloneDX"}\n')
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    (bundle / "release_notes.md").write_text("# Release\n", encoding="utf-8")
    (bundle / "SHA256SUMS").write_text(f"{digest}  sbom-studio-frontend.json\n", encoding="utf-8")

    ok = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", verify_script],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(tmp_path / "out_ok")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert "release-bundle/sbom-studio-frontend.json" in (tmp_path / "out_ok").read_text("utf-8")

    # Tamper 1 byte -> verification must fail closed
    sample.write_bytes(b'{"bomFormat":"TAMPERED!"}\n')
    bad = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", verify_script],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(tmp_path / "out_bad")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0


def test_python_distributions_require_current_studio_readiness() -> None:
    """Both release paths must stop before packaging a stale model catalogue."""
    for workflow, job_name in (
        ("publish.yml", "build-python-dist"),
        ("release-build.yml", "build-and-verify"),
    ):
        job = _load_workflow(workflow)["jobs"][job_name]
        steps = job["steps"]
        check = _step(job, "Verify Studio model readiness")
        assert check["run"] == "python tools/studio_readiness_seal.py --check"
        assert "if" not in check and not check.get("continue-on-error")
        build = next(
            i for i, step in enumerate(steps) if "build_release_payload.py" in step.get("run", "")
        )
        assert steps.index(check) < build
        assert "requirements/runtime.txt" in _run_text({"steps": steps[: steps.index(check)]})


def test_release_jobs_keep_the_python_that_they_set_up() -> None:
    """Semgrep has its own environment, whose python must not come first on the path of the job."""
    for workflow, job_name in (
        ("publish.yml", "security-sweep"),
        ("release-build.yml", "build-and-verify"),
    ):
        script = _run_text(_load_workflow(workflow)["jobs"][job_name])
        added = re.findall(r'echo "([^"]+)" >> "\$GITHUB_PATH"', script)
        assert added == ["$(go env GOPATH)/bin", "$HOME/.local/bin"]
        assert 'ln -s "$SEMGREP_VENV/bin/semgrep" "$HOME/.local/bin/semgrep"' in script
