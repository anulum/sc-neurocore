# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (bootstrap_core) from former test_studio_identity_bootstrap.py

"""Bootstrapping the Studio admin identity store."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
import pytest
import sc_neurocore.studio.platform.bootstrap as bootstrap
from pathlib import (
    Path,
)
from sc_neurocore.studio.platform.bootstrap import (
    bootstrap_studio_admin_identity,
    DEFAULT_STUDIO_ADMIN_PRINCIPAL_ID,
    DEFAULT_STUDIO_ADMIN_ROLES,
    MIN_BOOTSTRAP_TOKEN_BYTES,
)
from sc_neurocore.studio.platform.identity import (
    load_studio_identity_store,
    StudioIdentityAuthenticator,
)
from tests.studio_linked_installation import REPOSITORY
from tests.studio_identity_bootstrap_support import (
    _fixed_token,
)
from typing import (
    Any,
)
from tools.host_limits import time_limit


def test_bootstrap_studio_admin_identity_creates_authenticating_store(tmp_path: Path) -> None:
    """Bootstrapping writes a hardened store whose admin token authenticates and is stored only as a hash."""
    identity_path = tmp_path / "private" / "studio-identities.json"

    result = bootstrap_studio_admin_identity(
        identity_path,
        token_factory=_fixed_token,
        expires_at_utc="2030-01-01T00:00:00+00:00",
    )

    payload = json.loads(identity_path.read_text(encoding="utf-8"))
    account = payload["service_accounts"][0]
    authenticator = StudioIdentityAuthenticator(load_studio_identity_store(identity_path))
    auth_result = authenticator.authenticate_authorization_header(f"Bearer {result.bearer_token}")

    assert result.principal_id == DEFAULT_STUDIO_ADMIN_PRINCIPAL_ID
    assert result.roles == DEFAULT_STUDIO_ADMIN_ROLES
    assert result.parent_directory_created is True
    assert result.token_sha256 == hashlib.sha256(b"generated-admin-token").hexdigest()
    assert result.expires_at_utc == "2030-01-01T00:00:00Z"
    assert account["token_sha256"] == result.token_sha256
    assert "generated-admin-token" not in identity_path.read_text(encoding="utf-8")
    assert auth_result.principal is not None
    assert auth_result.principal.roles == frozenset(DEFAULT_STUDIO_ADMIN_ROLES)
    if os.name == "posix":
        assert result.file_permissions_hardened is True
        assert identity_path.stat().st_mode & 0o777 == 0o600
        assert identity_path.parent.stat().st_mode & 0o777 == 0o700


def test_bootstrap_public_dict_excludes_bearer_token(tmp_path: Path) -> None:
    """The public bootstrap result omits the bearer token."""
    identity_path = tmp_path / "studio-identities.json"

    result = bootstrap_studio_admin_identity(identity_path, token_factory=_fixed_token)
    public_payload = result.to_public_dict()

    assert public_payload["principal_id"] == DEFAULT_STUDIO_ADMIN_PRINCIPAL_ID
    assert public_payload["roles"] == list(DEFAULT_STUDIO_ADMIN_ROLES)
    assert "bearer_token" not in public_payload
    assert "generated-admin-token" not in json.dumps(public_payload)


def test_bootstrap_refuses_existing_identity_without_overwrite(tmp_path: Path) -> None:
    """An existing identity file is kept unless overwrite is requested."""
    identity_path = tmp_path / "studio-identities.json"
    identity_path.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        bootstrap_studio_admin_identity(identity_path, token_factory=_fixed_token)

    assert identity_path.read_text(encoding="utf-8") == "existing"


def test_bootstrap_overwrite_replaces_existing_identity(tmp_path: Path) -> None:
    """Overwrite replaces the identity file with the new principal and roles."""
    identity_path = tmp_path / "studio-identities.json"
    identity_path.write_text("existing", encoding="utf-8")

    result = bootstrap_studio_admin_identity(
        identity_path,
        principal_id="svc-admin-2",
        roles=("studio.viewer", "studio.admin", "studio.admin"),
        overwrite=True,
        token_factory=_fixed_token,
    )
    payload = json.loads(identity_path.read_text(encoding="utf-8"))

    assert result.principal_id == "svc-admin-2"
    assert result.roles == ("studio.viewer", "studio.admin")
    assert payload["service_accounts"][0]["principal_id"] == "svc-admin-2"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"principal_id": " "}, "principal_id"),
        ({"principal_id": "svc admin"}, "whitespace"),
        ({"roles": ()}, "role"),
        ({"roles": ("studio.viewer",)}, "studio.admin"),
        ({"roles": ("studio.admin", "")}, "role"),
        ({"token_bytes": MIN_BOOTSTRAP_TOKEN_BYTES - 1}, "at least"),
        ({"expires_at_utc": ""}, "expiry"),
        ({"expires_at_utc": "not-a-date"}, "ISO-8601"),
        ({"expires_at_utc": "2030-01-01T00:00:00"}, "timezone"),
        ({"token_factory": lambda _: ""}, "invalid token"),
    ],
)
def test_bootstrap_rejects_invalid_inputs(
    tmp_path: Path,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Invalid bootstrap inputs are rejected with ValueError."""
    with pytest.raises(ValueError, match=match):
        bootstrap_studio_admin_identity(
            tmp_path / "studio-identities.json",
            **kwargs,
        )


def test_bootstrap_rejects_parent_path_that_is_file(tmp_path: Path) -> None:
    """A parent path that is a file is rejected with ValueError."""
    parent_path = tmp_path / "not-a-directory"
    parent_path.write_text("file", encoding="utf-8")

    with pytest.raises(ValueError, match="parent path"):
        bootstrap_studio_admin_identity(parent_path / "studio-identities.json")


_WRITE_UNDER_A_FILE_SIZE_LIMIT = """
import json, resource, signal, sys, traceback
from pathlib import Path
from sc_neurocore.studio.platform.bootstrap import bootstrap_studio_admin_identity

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (640, hard))
try:
    bootstrap_studio_admin_identity(
        Path(sys.argv[1]), overwrite=sys.argv[2] == "overwrite", principal_id="svc-" + "a" * 600
    )
except OSError as error:
    outcome = {"errno": error.errno, "where": traceback.extract_tb(error.__traceback__)[-1].name}
else:
    outcome = {"errno": None, "where": None}
finally:
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
print(json.dumps(outcome))
"""


def _bootstrap_under_a_file_size_limit(
    identity_path: Path, *, overwrite: bool
) -> tuple[int | None, str | None]:
    """Bootstrap in a child whose files may not grow past 640 bytes.

    The identity store's writer lock needs 512 bytes for its SQLite journal, so
    it is taken as usual; the record carries a 604-character principal id, so
    its write of over 900 bytes is the one the kernel refuses with ``EFBIG``, a
    real failure the writer must clean up after. Only the child's soft limit is
    lowered, and it is raised again before the child exits.

    Parameters
    ----------
    identity_path : Path
        The identity file to bootstrap.
    overwrite : bool
        Replace an existing identity file instead of creating a new one.

    Returns
    -------
    tuple of (int or None, str or None)
        The refused call's error number and the innermost function its
        traceback names, or ``(None, None)`` when the bootstrap succeeded.
    """
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            _WRITE_UNDER_A_FILE_SIZE_LIMIT,
            str(identity_path),
            "overwrite" if overwrite else "create",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
        cwd=REPOSITORY,
        timeout=time_limit(1800),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    outcome = json.loads(child.stdout.strip().splitlines()[-1])
    return outcome["errno"], outcome["where"]


def test_bootstrap_create_failure_removes_partial_file(tmp_path: Path) -> None:
    """A write the kernel refuses leaves no partial identity file."""
    identity_path = tmp_path / "studio-identities.json"

    refused = _bootstrap_under_a_file_size_limit(identity_path, overwrite=False)

    assert refused == (errno.EFBIG, "_create_identity_payload")
    assert not identity_path.exists()


def test_bootstrap_failed_replacement_keeps_the_old_file_and_no_temporary_file(
    tmp_path: Path,
) -> None:
    """A replacement that fails keeps the old file and leaves no temporary file.

    The replacement is written to a temporary file and moved over the old one
    in one guarded step. Here the kernel refuses its write (``EFBIG``), so the
    step fails, and its cleanup must remove the temporary file and leave the
    old identity file as it was.
    """
    identity_path = tmp_path / "studio-identities.json"
    identity_path.write_text("existing", encoding="utf-8")

    refused = _bootstrap_under_a_file_size_limit(identity_path, overwrite=True)

    assert refused == (errno.EFBIG, "_replace_identity_payload")
    assert identity_path.read_text(encoding="utf-8") == "existing"
    assert list(tmp_path.glob(".studio-identities.json.*")) == []


def test_bootstrap_permission_hardening_reports_false_without_posix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Permission hardening reports False without POSIX permissions."""
    identity_path = tmp_path / "studio-identities.json"
    identity_path.write_text("existing", encoding="utf-8")
    monkeypatch.setattr("sc_neurocore.studio.platform.bootstrap.os.name", "nt")

    hardened = bootstrap._chmod_owner_only(identity_path, directory=False)

    assert hardened is False
