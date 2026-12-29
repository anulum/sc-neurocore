# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One API process per identity store, and a private identity file

"""The single-user lab deployment's boundary, held against real processes and files.

Sessions and login throttles live in the API process, so a second process on the
same identity store is refused. The identity file holds credential hashes, so it
is owner-only: a file another account owns is refused, one left readable by
others is narrowed, and every write is owner-only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.api_process_lock import (
    StudioApiLockUnavailable,
    StudioApiProcessConflict,
    api_lock_path,
    hold_identity_store,
)
from sc_neurocore.studio.platform.identity import (
    add_studio_browser_user_record,
    load_studio_identity_store,
)
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from tools.host_limits import time_limit

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes and owners")


def _identity(path: Path, mode: int = 0o600) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [
                    {
                        "active": True,
                        "principal_id": "svc-admin",
                        "roles": ["studio.admin"],
                        "token_sha256": hashlib.sha256(b"service-token").hexdigest(),
                    }
                ],
                "browser_users": [],
            }
        ),
        encoding="utf-8",
    )
    path.chmod(mode)
    return path


def _settings(identity: Path, tmp_path: Path) -> StudioRuntimeSettings:
    return StudioRuntimeSettings(
        allow_header_principal=False,
        audit_log_path=str(tmp_path / "audit.jsonl"),
        enforce_route_policies=True,
        identity_file_path=str(identity),
    )


_HOLDER = """
import sys
from pathlib import Path
from sc_neurocore.studio.platform.api_process_lock import hold_identity_store
hold_identity_store(Path(sys.argv[1]))
print("held", flush=True)
sys.stdin.read()
"""


def _holder(identity: Path) -> subprocess.Popen[str]:
    process = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(identity)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "held"
    return process


def _release(process: subprocess.Popen[str]) -> None:
    assert process.stdin is not None
    process.stdin.close()
    assert process.wait(timeout=time_limit(300)) == 0


class TestOneApiProcess:
    """Real process exclusion and lock-file failure reporting for identity stores."""

    def test_a_symlink_alias_reaches_the_same_process_lock(self, tmp_path: Path) -> None:
        """The lock API resolves a store alias before selecting its lifetime hold."""
        identity = _identity(tmp_path / "identity.json")
        alias = tmp_path / "alias.json"
        alias.symlink_to(identity)
        holder = _holder(identity)
        try:
            with pytest.raises(StudioApiProcessConflict):
                hold_identity_store(alias)
        finally:
            _release(holder)

    def test_atomic_identity_replacement_keeps_the_process_hold(self, tmp_path: Path) -> None:
        """A normal credential-store mutation cannot release the stable path hold."""
        identity = _identity(tmp_path / "identity.json")
        holder = _holder(identity)
        try:
            add_studio_browser_user_record(
                identity,
                username="operator",
                principal_id="human-operator",
                roles=["studio.viewer"],
                password="operator-password",
            )
            with pytest.raises(StudioApiProcessConflict):
                create_app(_settings(identity, tmp_path))
        finally:
            _release(holder)

    def test_the_holding_process_may_open_its_store_again(self, tmp_path: Path) -> None:
        """Reuse the identity-store hold within the same API process."""
        identity = _identity(tmp_path / "identity.json")
        assert hold_identity_store(identity) == api_lock_path(identity)
        assert hold_identity_store(identity) == api_lock_path(identity)
        assert api_lock_path(identity).is_file()
        info = identity.stat()
        assert (tmp_path / f".studio-api-{info.st_dev:x}-{info.st_ino:x}.lock").is_file()
        create_app(_settings(identity, tmp_path))
        create_app(_settings(identity, tmp_path))

    def test_a_second_process_on_the_same_store_is_refused(self, tmp_path: Path) -> None:
        """Refuse a second real process while the first serves the identity store."""
        identity = _identity(tmp_path / "identity.json")
        holder = _holder(identity)
        try:
            with pytest.raises(
                StudioApiProcessConflict, match="another Studio API process serves identity.json"
            ):
                create_app(_settings(identity, tmp_path))
        finally:
            _release(holder)

    def test_the_store_is_free_once_its_process_has_ended(self, tmp_path: Path) -> None:
        """Release the identity-store exclusion when its holding process exits."""
        identity = _identity(tmp_path / "identity.json")
        _release(_holder(identity))
        create_app(_settings(identity, tmp_path))

    def test_separate_stores_are_served_by_separate_processes(self, tmp_path: Path) -> None:
        """Allow independent API processes to serve different identity stores."""
        holder = _holder(_identity(tmp_path / "other.json"))
        try:
            create_app(_settings(_identity(tmp_path / "identity.json"), tmp_path))
        finally:
            _release(holder)

    def test_an_app_without_an_identity_store_holds_nothing(self, tmp_path: Path) -> None:
        """Avoid creating identity lifetime locks for an unconfigured application."""
        create_app(StudioRuntimeSettings())
        assert not list(tmp_path.glob("*.api-lock"))

    def test_a_lock_path_that_is_not_a_file_is_named_not_mistaken_for_a_conflict(
        self, tmp_path: Path
    ) -> None:
        """Report an unusable lock destination distinctly from a competing process."""
        identity = _identity(tmp_path / "identity.json")
        api_lock_path(identity).mkdir()
        with pytest.raises(StudioApiLockUnavailable, match="cannot open its API lock"):
            create_app(_settings(identity, tmp_path))

    def test_a_lock_file_holding_something_else_is_named_not_mistaken_for_a_conflict(
        self, tmp_path: Path
    ) -> None:
        """Report an invalid lock database distinctly from a competing process."""
        identity = _identity(tmp_path / "identity.json")
        api_lock_path(identity).write_bytes(b"not a Studio lock " * 64)
        with pytest.raises(StudioApiLockUnavailable, match="file is not a database"):
            hold_identity_store(identity)

    @posix_only
    @pytest.mark.skipif(os.name == "posix" and os.geteuid() == 0, reason="root writes anywhere")
    def test_a_store_in_a_directory_studio_cannot_write_is_named(self, tmp_path: Path) -> None:
        """Report the actual lock failure when the identity directory is unwritable."""
        store = tmp_path / "store"
        store.mkdir()
        identity = _identity(store / "identity.json")
        store.chmod(0o555)
        try:
            with pytest.raises(StudioApiLockUnavailable, match="identity.json.api-lock"):
                hold_identity_store(identity)
        finally:
            store.chmod(0o755)


@posix_only
class TestPrivateIdentityFile:
    """Owner and permission custody for real identity files and mutations."""

    def test_a_named_pipe_is_not_read_as_a_credential_store(self, tmp_path: Path) -> None:
        """Refuse a real non-regular descriptor without waiting for a pipe writer."""
        identity = tmp_path / "identity.json"
        os.mkfifo(identity, mode=0o600)
        with pytest.raises(ValueError, match="must be a regular file"):
            load_studio_identity_store(identity)

    def test_a_store_readable_by_others_is_narrowed_before_it_is_read(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Narrow an owned permissive identity file before loading its credentials."""
        identity = _identity(tmp_path / "identity.json", mode=0o644)
        with caplog.at_level(logging.WARNING, logger="sc_neurocore.studio.identity"):
            store = load_studio_identity_store(identity)
        assert store.service_accounts[0].principal_id == "svc-admin"
        assert identity.stat().st_mode & 0o777 == 0o600
        assert "readable beyond its owner (mode 644); narrowed to 600" in caplog.text

    def test_an_owner_only_store_is_left_as_it_is(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Preserve an already private identity file without a migration warning."""
        identity = _identity(tmp_path / "identity.json", mode=0o400)
        with caplog.at_level(logging.WARNING, logger="sc_neurocore.studio.identity"):
            load_studio_identity_store(identity)
        assert identity.stat().st_mode & 0o777 == 0o400
        assert caplog.text == ""

    @pytest.mark.skipif(
        not Path("/etc/passwd").exists() or os.geteuid() == 0,
        reason="needs a file another account owns",
    )
    def test_a_store_another_account_owns_is_refused(self) -> None:
        """``/etc/passwd`` is a real file root owns; its content never matters here."""
        with pytest.raises(ValueError, match="must be owned by"):
            load_studio_identity_store(Path("/etc/passwd"))

    def test_every_write_is_owner_only_whatever_the_file_was(self, tmp_path: Path) -> None:
        """Write private identity credentials regardless of the previous file mode."""
        identity = _identity(tmp_path / "identity.json", mode=0o644)
        add_studio_browser_user_record(
            identity,
            principal_id="user-operator",
            username="operator",
            password="browser-password-long-enough",
            roles=["studio.viewer"],
        )
        assert identity.stat().st_mode & 0o777 == 0o600
