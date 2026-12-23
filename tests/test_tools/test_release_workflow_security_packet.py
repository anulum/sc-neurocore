# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Release workflow security packet contracts

"""Bind the release workflow to its security sweep, tools and published CVE status."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_release_workflow() -> dict[str, Any]:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    assert workflow_path.exists()
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    return cast(dict[str, Any], workflow)


def _load_release_build_workflow() -> dict[str, Any]:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "release-build.yml"
    assert workflow_path.exists()
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    return cast(dict[str, Any], workflow)


def _builder_steps() -> list[Any]:
    """Return the steps of the build-and-verify job, which runs in ``release-build.yml``.

    Returns
    -------
    list
        The job's steps.
    """
    return cast(list[Any], _load_release_build_workflow()["jobs"]["build-and-verify"]["steps"])


def _workflow_events(workflow: dict[str, Any]) -> dict[str, Any]:
    workflow_by_yaml_key = cast(dict[object, Any], workflow)
    events = workflow.get("on", workflow_by_yaml_key.get(True))
    assert isinstance(events, dict)
    return cast(dict[str, Any], events)


def test_release_workflow_builds_security_packet_before_release() -> None:
    """The build-and-verify job runs the security sweep, with fuzzing, before the release job."""
    steps = _builder_steps()
    run_steps = [step["run"] for step in steps if isinstance(step, dict) and "run" in step]

    assert any("tools/security_scan/release_security_sweep.py" in step for step in run_steps)
    assert any(
        '"${pythonLocation}/bin/python" tools/security_scan/release_security_sweep.py' in step
        for step in run_steps
    )
    assert any(
        "--output-dir" in step and "security/ci-security-packet" in step for step in run_steps
    )
    assert any("--include-fuzz" in step for step in run_steps)


def test_release_workflow_supports_manual_tag_backfill() -> None:
    """A dispatch with a tag builds that tag and publishes only when asked to."""
    workflow = _load_release_workflow()
    events = _workflow_events(workflow)
    dispatch = events["workflow_dispatch"]
    assert dispatch["inputs"]["tag"]["required"] is True
    assert dispatch["inputs"]["publish"]["required"] is True
    assert dispatch["inputs"]["publish"]["default"] is False

    steps = _builder_steps()
    # Step 0 hardens the runner; the checkout is the job's first own step after it.
    assert steps[0]["uses"].startswith("step-security/harden-runner@")
    checkout = steps[1]
    assert (
        checkout["with"]["ref"]
        == "${{ github.event_name == 'workflow_dispatch' && inputs.publish && inputs.tag || github.ref }}"
    )

    run_text = "\n".join(step["run"] for step in steps if isinstance(step, dict) and "run" in step)
    resolve = next(step for step in steps if step.get("name") == "Resolve release tag")
    assert resolve["env"]["DISPATCH_TAG"] == "${{ inputs.tag }}"
    assert 'RELEASE_TAG="${DISPATCH_TAG}"' in resolve["run"]
    assert 'TAG="$RELEASE_TAG"' in run_text

    release_job = workflow["jobs"]["release"]
    assert release_job["if"] == "${{ github.event_name != 'workflow_dispatch' || inputs.publish }}"
    release_step = [
        step
        for step in release_job["steps"]
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("softprops/action-gh-release@")
    ][0]
    assert release_step["with"]["tag_name"] == "${{ needs.build-and-verify.outputs.release_tag }}"


def test_release_workflow_installs_real_release_sweep_tools() -> None:
    """The sweep's scanners come from hash-locked requirements and pinned tool versions."""
    steps = _builder_steps()
    run_text = "\n".join(step["run"] for step in steps if isinstance(step, dict) and "run" in step)

    assert (
        "python -m pip install --require-hashes -r requirements/security-scanners.txt" in run_text
    )
    assert (
        "python -m pip install --no-deps --require-hashes -r requirements/semgrep.txt" in run_text
    )
    assert "python -m pip install --require-hashes -r requirements/fuzz.txt" in run_text
    assert "go install github.com/rhysd/actionlint/cmd/actionlint@v1.7.12" in run_text
    assert "go install github.com/google/osv-scanner/v2/cmd/osv-scanner@v2.7.0" in run_text
    assert "go install github.com/anchore/syft/cmd/syft@v1.58.0" in run_text
    assert "go install github.com/zricethezav/gitleaks/v8@v8.30.1" in run_text
    assert "go install github.com/aquasecurity/trivy/cmd/trivy@v0.76.2" in run_text
    assert "cargo install cargo-audit --version 0.23.0 --locked" in run_text
    assert "cargo install cargo-deny --version 0.22.3 --locked" in run_text
    assert "cargo install cargo-fuzz --version 0.13.2" in run_text
    assert "cargo-fuzz --version 0.13.1 --locked" not in run_text


def test_release_workflow_uploads_security_packet_even_on_failure() -> None:
    """The security packet is uploaded as an artefact even when a later step fails."""
    steps = _builder_steps()
    upload_steps = [
        step
        for step in steps
        if isinstance(step, dict) and step.get("name") == "Upload release security packet artifact"
    ]

    assert len(upload_steps) == 1
    upload = upload_steps[0]
    assert upload["if"] == "${{ always() }}"
    assert str(upload["uses"]).startswith("actions/upload-artifact@")
    assert upload["with"]["name"] == "release-security-packet"
    assert upload["with"]["path"] == "security/ci-security-packet"


def test_release_workflow_attaches_cve_status_to_github_release() -> None:
    """Both security summaries, the comparison of two builds and the signatures reach the release."""
    workflow = _load_release_workflow()
    builder_steps = _builder_steps()
    release_steps = [
        step
        for step in workflow["jobs"]["release"]["steps"]
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("softprops/action-gh-release@")
    ]

    assert len(release_steps) == 1
    assert release_steps[0]["with"]["files"].split("\n") == [
        "${{ steps.bundle.outputs.files }}",
        "release-evidence/sc_neurocore-reproducibility.json",
        "release-evidence/sc_neurocore-provenance.sigstore.json",
        "",
    ]
    notes = [
        step
        for step in builder_steps
        if isinstance(step, dict) and step.get("name") == "Release notes for this tag"
    ]
    assert len(notes) == 1
    attachments = notes[0]["run"].splitlines()
    for packet_file in (
        "security/ci-security-packet/release_security_artifact_index.json",
        "security/ci-security-packet/security/release_security_sweep_summary.json",
    ):
        assert packet_file in (line.strip() for line in attachments)


def test_release_provenance_is_signed_by_the_reusable_build_workflow() -> None:
    """The build and its attestation run in ``release-build.yml``, called with exact permissions.

    A reusable workflow signs the provenance with its own identity, which the calling workflow
    cannot change; that isolation is what makes the attestations SLSA Build Level 3.
    """
    exact = {"contents": "read", "id-token": "write", "attestations": "write"}
    caller = _load_release_workflow()
    assert caller["permissions"] == {}
    build_call = caller["jobs"]["build-and-verify"]
    assert build_call["uses"] == "./.github/workflows/release-build.yml"
    assert build_call["permissions"] == exact
    assert build_call["with"] == {
        "tag": "${{ inputs.tag }}",
        "publish": "${{ inputs.publish == true }}",
    }
    release_job = caller["jobs"]["release"]
    assert release_job["permissions"] == {"contents": "write"}
    assert not any(
        "attest" in str(step.get("uses", ""))
        for step in release_job["steps"]
        if isinstance(step, dict)
    )

    build = _load_release_build_workflow()
    assert set(_workflow_events(build)) == {"workflow_call"}
    assert build["permissions"] == {}
    assert build["jobs"]["build-and-verify"]["permissions"] == {"contents": "read"}
    attest = build["jobs"]["attest"]
    assert attest["needs"] == ["build-and-verify", "reproduce"]
    assert attest["if"] == release_job["if"]
    assert attest["permissions"] == exact
    attest_steps = [
        step
        for step in attest["steps"]
        if isinstance(step, dict) and "attest" in str(step.get("uses", ""))
    ]
    assert len(attest_steps) == 1
    assert attest_steps[0]["uses"].startswith("actions/attest-build-provenance@")
    assert len(attest_steps[0]["uses"].split("@")[1].split()[0]) == 40
    assert attest_steps[0]["with"]["subject-path"].split("\n") == [
        "${{ steps.bundle.outputs.files }}",
        "release-evidence/sc_neurocore-reproducibility.json",
        "",
    ]
