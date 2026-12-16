# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Storage boundary acceptance with two real OS identities

"""Prove the API-to-storage boundary with a storage and an API identity that differ.

The test process prepares a disposable namespace as root and then runs each side
as its own identity: the storage listener as the storage user, the client as the
API user, both with the shared endpoint group. One real record read crosses the
boundary: ``connect_storage_authority`` verifies the endpoint and the storage
peer, ``serve_once`` verifies the API peer and its process generation, and the
record the API receives is the one the storage ledger holds. The client's
refusals of a namespace that the storage identity does not control are made
from real ownership and mode changes.

Running it needs root and two existing users. The hosted acceptance job creates
them and sets the flag, under which a missing prerequisite fails collection;
without the flag the module is skipped with the reason.
"""

from __future__ import annotations

import grp
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration

REPOSITORY = Path(__file__).resolve().parents[1]
FLAG = "SC_NEUROCORE_STORAGE_IDENTITY_ACCEPTANCE"
STORAGE_USER = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_STORAGE_USER", "scn-storage")
API_USER = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_API_USER", "scn-api")
SHARED_GROUP = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_GROUP", "scn-storage-api")
JOB = "sj_" + "6" * 16
CHILD_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class Identity:
    """One OS account the boundary runs a side as."""

    name: str
    uid: int
    gid: int


def _identities() -> tuple[Identity, Identity, int] | str:
    """Return the storage and API identities and the shared group, or why they are unavailable."""
    if os.environ.get(FLAG) != "1":
        return f"{FLAG}=1 is set only by the hosted two-identity acceptance job"
    if not sys.platform.startswith("linux") or os.geteuid() != 0:
        return "the acceptance prepares its namespace as root on Linux"
    try:
        storage, api = pwd.getpwnam(STORAGE_USER), pwd.getpwnam(API_USER)
        shared = grp.getgrnam(SHARED_GROUP).gr_gid
    except KeyError as missing:
        return f"the acceptance identities do not exist on this host: {missing}"
    return (
        Identity(STORAGE_USER, storage.pw_uid, storage.pw_gid),
        Identity(API_USER, api.pw_uid, api.pw_gid),
        shared,
    )


READY = _identities()
if isinstance(READY, str) and os.environ.get(FLAG) == "1":
    # The acceptance job asked for the proof: a missing prerequisite is a failure, never a skip.
    raise RuntimeError(f"storage identity acceptance cannot run: {READY}")
pytestmark = pytest.mark.skipif(isinstance(READY, str), reason=str(READY))


@dataclass(frozen=True)
class Namespace:
    """A disposable boundary namespace and the identities that use it."""

    base: Path
    config: StorageBoundaryConfiguration
    storage: Identity
    api: Identity
    shared_gid: int


@pytest.fixture
def namespace() -> Iterator[Namespace]:
    """Create root-owned ancestors, a storage-owned authority and a group-traversable endpoint."""
    assert not isinstance(READY, str)
    storage, api, shared = READY
    base = Path(tempfile.mkdtemp(prefix="scn-identity-", dir="/run"))
    try:
        base.chmod(0o755)
        authority = base / "authority"
        authority.mkdir(mode=0o700)
        os.chown(authority, storage.uid, storage.gid)
        endpoint = base / "endpoint"
        endpoint.mkdir()
        os.chown(endpoint, storage.uid, shared)
        endpoint.chmod(0o2750)
        config = StorageBoundaryConfiguration(
            storage_uid=storage.uid,
            api_uid=api.uid,
            worker_uid=max(storage.uid, api.uid) + 1,
            authority_root=authority,
            spool_root=base / "spool",
            socket_path=endpoint / "storage.sock",
            workspace="default",
            frame_max_bytes=65536,
            max_metadata_bytes=4096,
            max_seed_bytes=8192,
            max_seed_entries=16,
            max_manifest_bytes=1024,
            max_artifact_bytes=65536,
            max_artifact_entries=16,
            transfer_timeout_seconds=10.0,
            max_connections=2,
        )
        yield Namespace(base, config, storage, api, shared)
    finally:
        shutil.rmtree(base)


def _environment() -> dict[str, str]:
    """Pass only what a child needs: the interpreter path, the sources and coverage settings."""
    keep = {key: value for key, value in os.environ.items() if key.startswith("COVERAGE_")}
    return {
        **keep,
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": os.pathsep.join((str(REPOSITORY / "src"), str(REPOSITORY))),
        "LANG": "C.UTF-8",
    }


def _start_as(
    identity: Identity, shared_gid: int, source: str, *arguments: str
) -> subprocess.Popen[str]:
    """Start ``source`` in a fresh interpreter running as ``identity`` with the shared group."""
    return subprocess.Popen(
        [sys.executable, "-c", source, *arguments],
        user=identity.uid,
        group=identity.gid,
        extra_groups=[shared_gid],
        env=_environment(),
        cwd="/",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _last_json(process: subprocess.Popen[str]) -> dict[str, object]:
    """Wait for ``process`` and return the JSON object on its last output line."""
    out, err = process.communicate(timeout=CHILD_TIMEOUT_SECONDS)
    assert process.returncode == 0, err
    return dict(json.loads(out.strip().splitlines()[-1]))


_LISTENER = """
import json, sys
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import InMemoryAuditSink
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_listener import StorageRecordListener

config = StorageBoundaryConfiguration.model_validate_json(sys.argv[1])
ledger = StudioJobLedger(root=config.authority_root)
SharedJobAdmission(ledger, max_concurrent=2, max_queued=0).admit(
    job_id=sys.argv[2], kind="analysis", actor="operator", workspace="default",
    request_id=None, idempotency_key=None, experiment_sha256=None, admission=None,
    execution_model="process", supervisor=supervisor_identity(),
)
held = ledger.record(sys.argv[2], workspace="default")
listener = StorageRecordListener(config, ledger=ledger, gateway=PolicyGateway(InMemoryAuditSink()))
with listener:
    print(json.dumps({"listening": True}), flush=True)
    listener.serve_once()
ledger.close()
print(json.dumps({"served": True, "job_id": held.job_id, "status": str(held.status),
                  "owner": held.owner, "workspace": held.workspace}), flush=True)
"""

_CLIENT = """
import json, sys
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_record_client import read_storage_record_at_endpoint
from sc_neurocore.studio.platform.storage_record_protocol import StorageRecordRequest
from sc_neurocore.studio.platform.storage_requester import StorageRequester

config = StorageBoundaryConfiguration.model_validate_json(sys.argv[1])
request = StorageRecordRequest(
    schema_version="studio.storage.record.v3", operation="record", request_id="identity",
    job_id=sys.argv[2], workspace="default",
    requester=StorageRequester(principal_id="operator", roles=("studio.admin",)),
)
try:
    record = read_storage_record_at_endpoint(config, request=request)
except (PermissionError, ValueError) as refused:
    print(json.dumps({"refused": type(refused).__name__, "reason": str(refused)}), flush=True)
else:
    print(json.dumps({"job_id": record.job_id, "status": str(record.status),
                      "owner": record.owner, "workspace": record.workspace}), flush=True)
"""


def test_one_record_read_crosses_the_boundary_between_two_identities(namespace: Namespace) -> None:
    """The API identity reads exactly the record the storage identity holds, over the real endpoint."""
    config = namespace.config.model_dump_json()
    listener = _start_as(namespace.storage, namespace.shared_gid, _LISTENER, config, JOB)
    try:
        assert listener.stdout is not None
        assert json.loads(listener.stdout.readline()) == {"listening": True}
        client = _start_as(namespace.api, namespace.shared_gid, _CLIENT, config, JOB)
        received = _last_json(client)
    finally:
        served = _last_json(listener)
    assert served.pop("served") is True
    assert received == served
    assert received["job_id"] == JOB and received["owner"] == "operator"
    socket_path = namespace.config.socket_path
    assert not socket_path.exists()
    authority = namespace.config.authority_root.stat()
    assert (authority.st_uid, authority.st_mode & 0o777) == (namespace.storage.uid, 0o700)


def _client_refusal(namespace: Namespace) -> dict[str, object]:
    """Run only the API side against the prepared namespace and return its refusal."""
    config = namespace.config.model_dump_json()
    return _last_json(_start_as(namespace.api, namespace.shared_gid, _CLIENT, config, JOB))


def test_the_client_refuses_an_endpoint_parent_the_api_identity_owns(namespace: Namespace) -> None:
    """A parent directory owned by the API identity is not the storage identity's endpoint."""
    parent = namespace.config.socket_path.parent
    os.chown(parent, namespace.api.uid, namespace.shared_gid)
    parent.chmod(0o2750)
    assert _client_refusal(namespace) == {
        "refused": "PermissionError",
        "reason": "storage endpoint parent permissions refuse",
    }


def test_the_client_refuses_a_group_writable_endpoint_parent(namespace: Namespace) -> None:
    """A parent the shared group may write to lets another identity replace the endpoint."""
    namespace.config.socket_path.parent.chmod(0o2770)
    assert _client_refusal(namespace) == {
        "refused": "PermissionError",
        "reason": "storage endpoint parent permissions refuse",
    }


def test_the_client_refuses_an_endpoint_that_is_not_a_storage_socket(namespace: Namespace) -> None:
    """A regular file under the storage name, even owned by storage, is no endpoint."""
    socket_path = namespace.config.socket_path
    socket_path.write_bytes(b"not a socket")
    os.chown(socket_path, namespace.storage.uid, namespace.shared_gid)
    socket_path.chmod(0o660)
    assert _client_refusal(namespace) == {
        "refused": "PermissionError",
        "reason": "storage endpoint identity refuses",
    }


def test_the_client_refuses_an_ancestor_others_may_write(namespace: Namespace) -> None:
    """A root-owned ancestor that any user may write, without the sticky bit, is refused."""
    namespace.base.chmod(0o777)
    assert _client_refusal(namespace) == {
        "refused": "PermissionError",
        "reason": "storage endpoint ancestor permits namespace writes",
    }
