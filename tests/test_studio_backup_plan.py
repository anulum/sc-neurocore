# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio backup plan tests

"""Tests for Studio backup and restore planning manifests."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from sc_neurocore.cli import main
from sc_neurocore.studio.platform.backup_plan import (
    STUDIO_BACKUP_PLAN_SCHEMA_VERSION,
    build_studio_backup_plan,
)
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from tools.host_limits import time_limit


def _production_settings(tmp_path: Path) -> StudioRuntimeSettings:
    """Return production settings whose identity, audit and job locations exist below ``tmp_path``."""
    identity_path = tmp_path / "identity" / "studio-identities.json"
    audit_path = tmp_path / "audit" / "studio.jsonl"
    job_root = tmp_path / "jobs"
    identity_path.parent.mkdir()
    audit_path.parent.mkdir()
    job_root.mkdir()
    identity_path.write_text('{"schema_version":"test"}\n', encoding="utf-8")
    audit_path.write_text("", encoding="utf-8")
    return StudioRuntimeSettings(
        deployment_profile="production",
        enforce_route_policies=True,
        allow_header_principal=False,
        identity_file_path=str(identity_path),
        audit_log_path=str(audit_path),
        job_root_path=str(job_root),
    )


def test_studio_backup_plan_reports_required_durable_state_without_paths(
    tmp_path: Path,
) -> None:
    """A complete production deployment lists its four durable items without a path or secret."""
    project_root = tmp_path / "projects"
    project_root.mkdir()
    plan = build_studio_backup_plan(
        _production_settings(tmp_path),
        project_root=project_root,
    )
    payload = plan.to_public_dict()
    items = cast(list[dict[str, object]], payload["items"])
    encoded = json.dumps(payload)
    item_ids = {item["item_id"] for item in items}

    assert payload["schema_version"] == STUDIO_BACKUP_PLAN_SCHEMA_VERSION
    assert payload["deployment_profile"] == "production"
    assert payload["missing_required_count"] == 0
    assert payload["missing_existing_count"] == 0
    assert payload["ready_for_restore_drill"] is True
    assert item_ids == {"identity_file", "audit_log", "job_root", "project_workspace"}
    assert all("local_path" not in item for item in items)
    assert str(tmp_path) not in encoded
    assert "/home/" not in encoded
    assert "/media/" not in encoded
    assert "password" not in encoded.lower()
    assert "token_sha256" not in encoded
    assert "bearer_token" not in encoded


def test_studio_backup_plan_can_emit_local_paths_for_internal_handoff(
    tmp_path: Path,
) -> None:
    """Asked for local paths, the plan names each durable item's location for an internal handoff."""
    project_root = tmp_path / "projects"
    project_root.mkdir()
    plan = build_studio_backup_plan(
        _production_settings(tmp_path),
        include_local_paths=True,
        project_root=project_root,
    )
    payload = plan.to_public_dict()
    items_payload = cast(list[dict[str, object]], payload["items"])
    items = {str(item["item_id"]): item for item in items_payload}

    assert payload["include_local_paths"] is True
    assert str(items["identity_file"]["local_path"]).endswith("studio-identities.json")
    assert str(items["audit_log"]["local_path"]).endswith("studio.jsonl")
    assert str(items["job_root"]["local_path"]).endswith("jobs")
    assert str(items["project_workspace"]["local_path"]).endswith("projects")


def test_studio_backup_plan_does_not_claim_isolated_restore_ready(tmp_path: Path) -> None:
    """Isolated storage is never reported ready for a restore drill from the embedded plan alone."""
    project_root = tmp_path / "projects"
    project_root.mkdir()
    settings = replace(_production_settings(tmp_path), storage_mode="isolated")

    payload = build_studio_backup_plan(settings, project_root=project_root).to_public_dict()

    assert payload["storage_mode"] == "isolated"
    assert payload["missing_required_count"] == 0
    assert payload["missing_existing_count"] == 0
    assert payload["ready_for_restore_drill"] is False


def test_studio_backup_plan_marks_missing_production_targets() -> None:
    """Configured but absent production targets are counted as missing, and no drill is ready."""
    settings = StudioRuntimeSettings(
        deployment_profile="production",
        enforce_route_policies=True,
        allow_header_principal=False,
        identity_file_path="/tmp/missing-identity.json",
        audit_log_path="/tmp/missing-audit.jsonl",
        job_root_path="/tmp/missing-jobs",
    )
    plan = build_studio_backup_plan(settings, project_root=Path("/tmp/missing-projects"))
    payload = plan.to_public_dict()

    assert payload["missing_required_count"] == 0
    assert payload["missing_existing_count"] == 4
    assert payload["ready_for_restore_drill"] is False


def test_studio_backup_plan_cli_prints_path_free_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no Studio settings, the CLI prints a development plan as JSON without paths."""
    for name in (
        "SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE",
        "SC_NEUROCORE_STUDIO_IDENTITY_FILE",
        "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH",
        "SC_NEUROCORE_STUDIO_JOB_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)

    exit_code = main(["studio-backup-plan"])
    payload = json.loads(capsys.readouterr().out)
    encoded = json.dumps(payload)

    assert exit_code == 0
    assert payload["schema_version"] == STUDIO_BACKUP_PLAN_SCHEMA_VERSION
    assert payload["deployment_profile"] == "development"
    items = cast(list[dict[str, object]], payload["items"])
    assert all("local_path" not in item for item in items)
    assert "/home/" not in encoded
    assert "/media/" not in encoded


def test_studio_backup_plan_cli_writes_explicit_local_path_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Asked for local paths and an output file, the CLI writes the manifest there and prints nothing."""
    output_path = tmp_path / "studio-backup-plan.json"

    exit_code = main(
        [
            "studio-backup-plan",
            "--include-local-paths",
            "--output",
            str(output_path),
        ]
    )
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert capsys.readouterr().out == ""
    assert payload["include_local_paths"] is True
    assert any("local_path" in item for item in payload["items"])


def test_isolated_backup_captures_the_authority_root_not_the_spool(tmp_path: Path) -> None:
    """With a storage boundary, the authority root replaces the embedded job root."""
    authority = tmp_path / "authority"
    authority.mkdir()
    boundary = StorageBoundaryConfiguration(
        storage_uid=os.getuid() + 3,
        api_uid=os.getuid() + 1,
        worker_uid=os.getuid() + 2,
        authority_root=authority,
        spool_root=tmp_path / "spool",
        socket_path=tmp_path / "endpoint" / "storage.sock",
        workspace="default",
        frame_max_bytes=8192,
        max_metadata_bytes=4096,
        max_seed_bytes=8192,
        max_seed_entries=16,
        max_manifest_bytes=1024,
        max_artifact_bytes=65536,
        max_artifact_entries=16,
        transfer_timeout_seconds=time_limit(300),
        max_connections=2,
    )
    settings = replace(
        _production_settings(tmp_path), storage_mode="isolated", storage_boundary=boundary
    )
    plan = build_studio_backup_plan(settings, include_local_paths=True, project_root=tmp_path)
    items_payload = cast(list[dict[str, object]], plan.to_public_dict()["items"])
    items = {str(item["item_id"]): item for item in items_payload}
    assert "job_root" not in items
    assert items["authority_root"]["local_path"] == str(authority)
    assert items["authority_root"]["exists"] is True
    assert plan.ready_for_restore_drill is False
