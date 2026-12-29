# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (cli) from former test_studio_identity_bootstrap.py

"""The Studio bootstrap, preflight and browser-user command-line tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from sc_neurocore.cli import (
    main,
)
from sc_neurocore.studio.platform.bootstrap import (
    bootstrap_studio_admin_identity,
)
from sc_neurocore.studio.platform.identity import (
    load_studio_identity_store,
    StudioIdentityAuthenticator,
)
from tests.studio_identity_bootstrap_support import (
    _configure_release_preflight_env,
    _fixed_token,
)
from tests.studio_linked_installation import REPOSITORY
from tools.host_limits import time_limit


def test_studio_bootstrap_admin_cli_writes_identity_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The bootstrap CLI writes an authenticating identity file without the bearer token."""
    identity_path = tmp_path / "studio-identities.json"

    exit_code = main(
        [
            "studio-bootstrap-admin",
            "--identity-file",
            str(identity_path),
            "--principal-id",
            "svc-cli-admin",
            "--role",
            "studio.admin",
        ]
    )
    output = json.loads(capsys.readouterr().out)
    authenticator = StudioIdentityAuthenticator(load_studio_identity_store(identity_path))
    auth_result = authenticator.authenticate_authorization_header(
        f"Bearer {output['bearer_token']}"
    )

    assert exit_code == 0
    assert output["principal_id"] == "svc-cli-admin"
    assert output["environment"] == f"SC_NEUROCORE_STUDIO_IDENTITY_FILE={identity_path}"
    assert auth_result.principal is not None
    assert auth_result.principal.principal_id == "svc-cli-admin"
    assert output["bearer_token"] not in identity_path.read_text(encoding="utf-8")


def test_studio_bootstrap_admin_cli_requires_identity_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The bootstrap CLI exits with 1 without an identity file."""
    exit_code = main(["studio-bootstrap-admin"])

    assert exit_code == 1
    assert "--identity-file" in capsys.readouterr().out


def test_studio_preflight_cli_prints_release_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preflight CLI prints a passing release report without local paths."""
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(identity_path, token_factory=_fixed_token)
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    _configure_release_preflight_env(monkeypatch, tmp_path, identity_path)

    exit_code = main(["studio-preflight"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["passed"] is True
    assert output["schema_version"] == "studio.preflight.v1"
    assert str(tmp_path) not in json.dumps(output)


def test_studio_preflight_cli_writes_report_to_explicit_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preflight CLI writes its report to the given output and prints nothing."""
    identity_path = tmp_path / "studio-identities.json"
    output_path = tmp_path / "reports" / "studio-preflight.json"
    bootstrap_studio_admin_identity(identity_path, token_factory=_fixed_token)
    (tmp_path / "audit").mkdir()
    (tmp_path / "jobs").mkdir()
    _configure_release_preflight_env(monkeypatch, tmp_path, identity_path)

    exit_code = main(["studio-preflight", "--output", str(output_path)])
    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert capsys.readouterr().out == ""
    assert output["passed"] is True


def test_studio_add_browser_user_cli_writes_password_verifier(tmp_path: Path) -> None:
    """The add-browser-user CLI stores a password verifier and never the password.

    The command runs as its own process and reads the password from a real
    standard-input pipe.
    """
    identity_path = tmp_path / "studio-identities.json"
    bootstrap_studio_admin_identity(identity_path, token_factory=_fixed_token)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sc_neurocore.cli",
            "studio-add-browser-user",
            "--identity-file",
            str(identity_path),
            "--username",
            "operator",
            "--principal-id",
            "human-operator",
            "--role",
            "studio.viewer",
            "--password-stdin",
        ],
        input="browser-secret\n",
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
        timeout=time_limit(1800),
        check=False,
    )
    exit_code = completed.returncode
    assert exit_code == 0, completed.stderr
    # The report is the command's last JSON object: a runtime may print before it.
    lines = completed.stdout.splitlines()
    start = max(index for index, line in enumerate(lines) if line == "{")
    output = json.loads("\n".join(lines[start:]))
    authenticator = StudioIdentityAuthenticator(load_studio_identity_store(identity_path))
    auth_result = authenticator.authenticate_browser_user("operator", "browser-secret")

    assert exit_code == 0
    assert output["browser_user"]["username"] == "operator"
    assert output["browser_user"]["principal_id"] == "human-operator"
    assert "password" not in json.dumps(output)
    assert "browser-secret" not in identity_path.read_text(encoding="utf-8")
    assert auth_result.principal is not None
    assert auth_result.principal.roles == frozenset({"studio.viewer"})


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        (["studio-add-browser-user"], "--identity-file"),
        (
            [
                "studio-add-browser-user",
                "--identity-file",
                "identity.json",
            ],
            "--username",
        ),
        (
            [
                "studio-add-browser-user",
                "--identity-file",
                "identity.json",
                "--username",
                "operator",
            ],
            "--role",
        ),
        (
            [
                "studio-add-browser-user",
                "--identity-file",
                "identity.json",
                "--username",
                "operator",
                "--role",
                "studio.viewer",
            ],
            "--password-stdin",
        ),
    ],
)
def test_studio_add_browser_user_cli_requires_operational_inputs(
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    match: str,
) -> None:
    """The add-browser-user CLI exits with 1 without its required inputs."""
    exit_code = main(arguments)

    assert exit_code == 1
    assert match in capsys.readouterr().out
