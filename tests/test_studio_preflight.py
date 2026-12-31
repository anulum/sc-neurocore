# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio preflight tests

"""Studio release preflight, read through its public report.

Route policy requirements are shown by real installations whose own copy of
the platform route table has drifted, asked in a child interpreter, rather
than by reading or replacing the preflight's private table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from sc_neurocore.studio.platform.bootstrap import bootstrap_studio_admin_identity
from sc_neurocore.studio.platform.identity import (
    add_studio_browser_user_record,
    update_studio_identity_record,
)
from sc_neurocore.studio.platform.preflight import (
    STUDIO_PREFLIGHT_SCHEMA_VERSION,
    StudioPreflightCheck,
    run_studio_preflight,
)
from sc_neurocore.studio.platform.settings import (
    DEFAULT_STUDIO_EDA_PROCESS_CPU_SECONDS,
    DEFAULT_STUDIO_EDA_PROCESS_MEMORY_BYTES,
)
from tests.studio_linked_installation import linked_installation, run_in_installation

#: The preflight module and the platform route table, laid out as real copies in
#: a child installation so that the child's coverage of them counts.
_PREFLIGHT = "studio/platform/preflight.py"
_ROUTE_TABLE = "studio/platform/policy_routes_platform.py"

#: Run the real preflight of an installation and report its route policy check.
_ROUTE_POLICY_CHECK = """
import json
import sys

from sc_neurocore.studio.platform import policy_routes_platform
from sc_neurocore.studio.platform.preflight import run_studio_preflight

report = run_studio_preflight(json.loads(sys.argv[1]))
route = next(check for check in report.checks if check.check_id == "route_policy_inventory")
print(json.dumps({
    "origin": policy_routes_platform.__file__,
    "passed": report.passed,
    "status": route.status,
    "evidence": route.evidence,
    "remediation": list(route.remediation),
}))
"""


def _release_env(tmp_path: Path, identity_path: Path) -> dict[str, str]:
    """Return the release environment of a deployment below ``tmp_path``."""
    return {
        "SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL": "false",
        "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(tmp_path / "audit" / "studio.jsonl"),
        "SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE": "production",
        "SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES": "true",
        "SC_NEUROCORE_STUDIO_IDENTITY_FILE": str(identity_path),
        "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
    }


def _check_by_id(
    checks: tuple[StudioPreflightCheck, ...],
    check_id: str,
) -> StudioPreflightCheck:
    """Return the report's check named ``check_id``."""
    for check in checks:
        if check.check_id == check_id:
            return check
    raise AssertionError(f"Missing preflight check {check_id!r}")


def _drifted_route_check(tmp_path: Path, drifts: dict[str, str]) -> dict[str, Any]:
    """Run the release preflight of an installation whose route table copy carries ``drifts``.

    Parameters
    ----------
    tmp_path : Path
        The test's private temporary directory. The installation, the identity
        file and the audit and job locations are laid out below it.
    drifts : dict of str to str
        Exact texts of the platform route table, each replaced once by its
        value. Every replacement keeps the table's lines, so the copy's coverage
        maps onto the checkout's file line for line.

    Returns
    -------
    dict
        The report's ``passed`` flag and the route policy check's ``status``,
        ``evidence`` and ``remediation``.
    """
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path, token_factory=lambda _: "release-preflight-token"
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    source = linked_installation(tmp_path / "installation", real_files=[_PREFLIGHT, _ROUTE_TABLE])
    table = source / "sc_neurocore" / _ROUTE_TABLE
    original = table.read_text(encoding="utf-8")
    drifted = original
    for text, replacement in drifts.items():
        assert drifted.count(text) == 1, text
        drifted = drifted.replace(text, replacement)
    assert drifted != original
    assert drifted.count("\n") == original.count("\n")
    table.write_text(drifted, encoding="utf-8")
    answer = run_in_installation(
        source, _ROUTE_POLICY_CHECK, json.dumps(_release_env(tmp_path, identity_path))
    )
    assert Path(answer["origin"]) == table
    return answer


def test_studio_preflight_passes_release_posture_without_secret_leaks(tmp_path: Path) -> None:
    """A complete release posture passes, requires 25 route policies and leaks no secret or path."""
    identity_path = tmp_path / "private" / "studio-identities.json"
    bootstrap = bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()

    report = run_studio_preflight(_release_env(tmp_path, identity_path))
    payload = report.to_public_dict()
    encoded_payload = json.dumps(payload)

    assert report.passed is True
    assert payload["schema_version"] == STUDIO_PREFLIGHT_SCHEMA_VERSION
    assert payload["deployment_profile"] == "production"
    assert _check_by_id(report.checks, "identity_store").evidence["active_admin_principals"] == 1
    assert _check_by_id(report.checks, "browser_login_lockout").evidence == {
        "cooldown_seconds": 900.0,
        "failure_window_seconds": 300.0,
        "max_failures": 5,
    }
    assert _check_by_id(report.checks, "route_policy_inventory").evidence == {
        "required_route_count": 27,
        "missing_count": 0,
        "mismatched_count": 0,
    }
    assert all(check.remediation == () for check in report.checks)
    assert bootstrap.bearer_token not in encoded_payload
    assert bootstrap.token_sha256 not in encoded_payload
    assert str(tmp_path) not in encoded_payload


def test_studio_preflight_refuses_unavailable_isolated_storage(tmp_path: Path) -> None:
    """Isolated storage without its authority client fails the storage check, not the job root."""
    identity_path = tmp_path / "private" / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    env = _release_env(tmp_path, identity_path)
    env["SC_NEUROCORE_STUDIO_STORAGE_MODE"] = "isolated"

    report = run_studio_preflight(env)
    storage_check = _check_by_id(report.checks, "storage_mode")

    assert report.passed is False
    assert storage_check.status == "fail"
    assert storage_check.evidence == {"selected_mode": "isolated"}
    assert "storage authority client" in storage_check.remediation[0]
    assert _check_by_id(report.checks, "job_root").status == "pass"


def test_studio_preflight_requires_identity_lifecycle_route_policies(tmp_path: Path) -> None:
    """Every identity lifecycle route is required with the policy the registry declares.

    The installation's route table gives each of the eight identity lifecycle
    routes another audit action, and the preflight counts all eight as drifted.
    """
    actions = (
        "studio.identity.service_accounts.list",
        "studio.identity.service_accounts.detail",
        "studio.identity.service_accounts.update",
        "studio.identity.browser_users.list",
        "studio.identity.browser_users.create",
        "studio.identity.browser_users.detail",
        "studio.identity.browser_users.update",
        "studio.identity.browser_users.password.rotate",
    )
    answer = _drifted_route_check(
        tmp_path, {f'"{action}"': f'"{action}.drifted"' for action in actions}
    )

    assert answer["passed"] is False
    assert answer["status"] == "fail"
    assert answer["evidence"] == {
        "required_route_count": 27,
        "missing_count": 0,
        "mismatched_count": len(actions),
    }


def test_studio_preflight_requires_job_and_evidence_route_policies(tmp_path: Path) -> None:
    """Every job and evidence bundle route is required with the policy the registry declares.

    The installation's route table gives the job list, detail and artefact
    routes and the evidence bundle route another audit action each, and the
    preflight counts all four as drifted.
    """
    actions = (
        "studio.jobs.list",
        "studio.jobs.detail",
        "studio.jobs.artifact.read",
        "studio.evidence.bundle.create",
    )
    answer = _drifted_route_check(
        tmp_path, {f'"{action}"': f'"{action}.drifted"' for action in actions}
    )

    assert answer["passed"] is False
    assert answer["status"] == "fail"
    assert answer["evidence"] == {
        "required_route_count": 27,
        "missing_count": 0,
        "mismatched_count": len(actions),
    }


def test_studio_preflight_fails_closed_for_development_defaults() -> None:
    """An unconfigured environment fails every release check, each with its remediation."""
    report = run_studio_preflight({})
    failed_ids = {check.check_id for check in report.checks if check.status == "fail"}

    assert report.passed is False
    assert {
        "audit_log",
        "header_principal_fallback",
        "identity_store",
        "job_root",
        "route_policy_enforcement",
    }.issubset(failed_ids)
    for check in report.checks:
        if check.status == "fail":
            assert check.remediation
    assert _check_by_id(report.checks, "route_policy_inventory").status == "pass"
    assert _check_by_id(report.checks, "browser_login_lockout").status == "pass"


def test_studio_preflight_reports_browser_login_lockout_limits(tmp_path: Path) -> None:
    """Configured browser login lockout limits are reported as the evidence of their check."""
    identity_path = tmp_path / "private" / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    env = _release_env(tmp_path, identity_path)
    env["SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_FAILURES"] = "3"
    env["SC_NEUROCORE_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS"] = "60"
    env["SC_NEUROCORE_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS"] = "600"

    report = run_studio_preflight(env)
    lockout_check = _check_by_id(report.checks, "browser_login_lockout")

    assert report.passed is True
    assert lockout_check.status == "pass"
    assert lockout_check.message == "Browser login lockout limits are configured."
    assert lockout_check.evidence == {
        "cooldown_seconds": 600.0,
        "failure_window_seconds": 60.0,
        "max_failures": 3,
    }


def test_studio_preflight_fails_on_invalid_runtime_settings() -> None:
    """Invalid runtime settings stop the preflight with one runtime settings check."""
    report = run_studio_preflight({"SC_NEUROCORE_STUDIO_CORS_ORIGINS": "*"})

    assert report.passed is False
    assert report.deployment_profile is None
    assert report.checks == (
        StudioPreflightCheck(
            check_id="runtime_settings",
            status="fail",
            message="Studio runtime settings reject wildcard CORS origins.",
            evidence={},
            remediation=(
                "Fix the invalid SC_NEUROCORE_STUDIO_* environment value.",
                "Regenerate a deployment package with sc-neurocore studio-deployment-profile.",
            ),
        ),
    )


def test_studio_preflight_detects_required_route_policy_drift(tmp_path: Path) -> None:
    """A release whose route policy registry drifted from the required routes fails preflight.

    The installation's route table declares the audit export route under
    another path, so a required route is missing, and makes the operator status
    route public under another audit action, so a required route is mismatched.
    """
    answer = _drifted_route_check(
        tmp_path,
        {
            '"/api/studio/audit/export",': '"/api/studio/audit/export/drifted",',
            (
                '"/api/studio/operator/status",\n'
                "        RouteVisibility.ADMIN,\n"
                '        "studio.operator.status.read",'
            ): (
                '"/api/studio/operator/status",\n'
                "        RouteVisibility.PUBLIC,\n"
                '        "studio.operator.status.changed",'
            ),
        },
    )

    assert answer["passed"] is False
    assert answer["status"] == "fail"
    assert answer["evidence"]["missing_count"] == 1
    assert answer["evidence"]["mismatched_count"] == 1
    assert "route policy registry" in answer["remediation"][0]


def test_studio_preflight_reports_invalid_identity_without_path_leak(tmp_path: Path) -> None:
    """An invalid identity file fails its check without the file's path in the report."""
    identity_path = tmp_path / "studio-identities.json"
    identity_path.write_text('{"schema_version":"wrong"}\n', encoding="utf-8")
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()

    report = run_studio_preflight(_release_env(tmp_path, identity_path))
    identity_check = _check_by_id(report.checks, "identity_store")
    encoded_payload = json.dumps(report.to_public_dict())

    assert report.passed is False
    assert identity_check.status == "fail"
    assert identity_check.evidence["configured"] is True
    assert identity_check.evidence["valid"] is False
    assert "identity file" in identity_check.remediation[0]
    assert str(identity_path) not in encoded_payload


def test_studio_preflight_counts_active_browser_admin(tmp_path: Path) -> None:
    """Only one active admin principal is counted, beside both browser users."""
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    add_studio_browser_user_record(
        identity_path,
        username="viewer",
        principal_id="human-viewer",
        roles=("studio.viewer",),
        password="viewer-secret",
    )
    add_studio_browser_user_record(
        identity_path,
        username="operator",
        principal_id="human-operator",
        roles=("studio.admin",),
        password="operator-secret",
    )
    update_studio_identity_record(
        identity_path,
        principal_id="svc-studio-admin",
        roles=("studio.viewer",),
        active=True,
        expires_at_utc=None,
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()

    report = run_studio_preflight(_release_env(tmp_path, identity_path))
    identity_check = _check_by_id(report.checks, "identity_store")

    assert report.passed is True
    assert identity_check.evidence["active_admin_principals"] == 1
    assert identity_check.evidence["browser_user_count"] == 2


def test_studio_preflight_fails_when_admin_principal_is_expired(tmp_path: Path) -> None:
    """An expired admin principal leaves no active admin, and the identity check fails."""
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "expired-release-token",
        expires_at_utc="2020-01-01T00:00:00+00:00",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()

    report = run_studio_preflight(_release_env(tmp_path, identity_path))
    identity_check = _check_by_id(report.checks, "identity_store")

    assert report.passed is False
    assert identity_check.status == "fail"
    assert identity_check.evidence["active_admin_principals"] == 0
    assert "studio.admin" in identity_check.remediation[0]


def test_studio_preflight_rejects_audit_log_directory(tmp_path: Path) -> None:
    """An audit log path that is a directory fails the audit log check."""
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    audit_target = tmp_path / "audit-as-directory"
    audit_target.mkdir()
    env = _release_env(tmp_path, identity_path)
    env["SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH"] = str(audit_target)

    report = run_studio_preflight(env)
    audit_check = _check_by_id(report.checks, "audit_log")

    assert report.passed is False
    assert audit_check.status == "fail"
    assert audit_check.evidence["target_is_directory"] is True
    assert "audit-log parent" in audit_check.remediation[0]


def test_studio_preflight_surfaces_bounded_resource_limits(tmp_path: Path) -> None:
    """Configured EDA and artefact ceilings pass and are reported as enforceable on this host."""
    identity_path = tmp_path / "private" / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    env = _release_env(tmp_path, identity_path)
    env["SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS"] = "90"
    env["SC_NEUROCORE_STUDIO_EDA_PROCESS_MEMORY_BYTES"] = "1073741824"
    env["SC_NEUROCORE_STUDIO_JOB_MAX_ARTIFACT_BYTES"] = "16777216"
    env["SC_NEUROCORE_STUDIO_JOB_END_SECONDS"] = "45"

    report = run_studio_preflight(env)
    resource_check = _check_by_id(report.checks, "resource_limits")

    assert report.passed is True
    assert report.warned is False
    assert resource_check.status == "pass"
    assert resource_check.remediation == ()
    assert resource_check.evidence["eda_process_cpu_seconds"] == 90.0
    assert resource_check.evidence["eda_process_memory_bytes"] == 1073741824
    assert resource_check.evidence["job_max_artifact_bytes"] == 16777216
    assert resource_check.evidence["job_end_seconds"] == 45.0
    assert resource_check.evidence["eda_process_limits_enforceable"] is True


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_a_missing_eda_ceiling_is_replaced_by_the_default(blank: str | None) -> None:
    """The check never sees a release without ceilings: the settings have put the defaults in."""
    names = ("EDA_PROCESS_CPU_SECONDS", "EDA_PROCESS_MEMORY_BYTES")
    env = {} if blank is None else {f"SC_NEUROCORE_STUDIO_{name}": blank for name in names}

    check = _check_by_id(run_studio_preflight(env).checks, "resource_limits")

    assert check.status == "pass"
    assert check.evidence["eda_process_cpu_seconds"] == DEFAULT_STUDIO_EDA_PROCESS_CPU_SECONDS
    assert check.evidence["eda_process_memory_bytes"] == DEFAULT_STUDIO_EDA_PROCESS_MEMORY_BYTES


def test_studio_preflight_warns_when_eda_ceilings_not_enforceable(tmp_path: Path) -> None:
    """A system that cannot enforce EDA ceilings warns, and the release still passes."""
    identity_path = tmp_path / "private" / "studio-identities.json"
    bootstrap_studio_admin_identity(
        identity_path,
        token_factory=lambda _: "release-preflight-token",
    )
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()

    report = run_studio_preflight(_release_env(tmp_path, identity_path), os_name="nt")
    resource_check = _check_by_id(report.checks, "resource_limits")
    payload = report.to_public_dict()

    assert report.passed is True
    assert report.warned is True
    assert payload["warned"] is True
    assert resource_check.status == "warn"
    assert resource_check.evidence["eda_process_limits_enforceable"] is False
    assert "POSIX host" in resource_check.remediation[0]


def test_studio_preflight_public_remediation_is_path_and_secret_free() -> None:
    """Public remediation names the variables to set and carries no path or secret."""
    report = run_studio_preflight({})
    payload = report.to_public_dict()
    checks_payload = cast(list[dict[str, object]], payload["checks"])
    encoded_payload = json.dumps(payload).lower()
    identity_check = _check_by_id(report.checks, "identity_store")
    audit_check = _check_by_id(report.checks, "audit_log")
    job_check = _check_by_id(report.checks, "job_root")

    assert "remediation" in checks_payload[0]
    assert "sc_neurocore_studio_identity_file" in encoded_payload
    assert "password" not in encoded_payload
    assert "token_sha256" not in encoded_payload
    assert "bearer_token" not in encoded_payload
    assert "/home/" not in encoded_payload
    assert "/media/" not in encoded_payload
    assert identity_check.remediation[0].startswith("Create the first admin identity")
    assert audit_check.remediation[0].startswith("Set SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH")
    assert job_check.remediation[0].startswith("Set SC_NEUROCORE_STUDIO_JOB_ROOT")
    durable = [c.check_id for c in report.checks if "durable deployment path" in str(c.remediation)]
    assert durable == ["audit_log", "job_root"]
