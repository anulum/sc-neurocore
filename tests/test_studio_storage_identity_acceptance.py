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
from real ownership and mode changes, also in the middle of a connection. Two
more checks need a second identity or root: a privileged worker launcher keeps
the compute identity apart from the API and from every other process, and an
identity file of another account is not read. The storage side holds no folder
below one that the API identity owns, and the API publishes nothing for a worker
in a control folder that is not its own.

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

from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_CONTROL_COMMAND_FILE,
    STUDIO_CONTROL_DIR,
)
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_launcher_configuration import LauncherConfiguration
from sc_neurocore.studio.platform.storage_worker_launcher import WorkerLauncher

from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]
FLAG = "SC_NEUROCORE_STORAGE_IDENTITY_ACCEPTANCE"
STORAGE_USER = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_STORAGE_USER", "scn-storage")
API_USER = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_API_USER", "scn-api")
SHARED_GROUP = os.environ.get("SC_NEUROCORE_STORAGE_IDENTITY_GROUP", "scn-storage-api")
JOB = "sj_" + "6" * 16
CHILD_TIMEOUT_SECONDS = time_limit(120)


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


def _endpoint_parent(base: Path, storage: Identity, shared_gid: int) -> Path:
    """Create the storage-owned folder of the endpoint, open to the shared group."""
    endpoint = base / "endpoint"
    endpoint.mkdir()
    os.chown(endpoint, storage.uid, shared_gid)
    endpoint.chmod(0o2750)
    return endpoint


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
        endpoint = _endpoint_parent(base, storage, shared)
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
            transfer_timeout_seconds=time_limit(10.0, ceiling=60),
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
        cwd=REPOSITORY,  # coverage names each file relative to the folder a process starts in
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _last_json(process: subprocess.Popen[str], line: str | None = None) -> dict[str, object]:
    """Send ``line``, wait for ``process`` and return the JSON object on its last output line."""
    out, err = process.communicate(line, timeout=CHILD_TIMEOUT_SECONDS)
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
except (EOFError, KeyError, PermissionError, ValueError) as refused:
    print(json.dumps({"refused": type(refused).__name__, "reason": str(refused)}), flush=True)
else:
    print(json.dumps({"job_id": record.job_id, "status": str(record.status),
                      "owner": record.owner, "workspace": record.workspace}), flush=True)
"""


#: The storage service as its operator starts it.
_SERVICE = """
import sys
from sc_neurocore.studio.platform.storage_service import main

raise SystemExit(main(["--configuration", sys.argv[1]]))
"""

#: Before the client: stop it once, right before it opens or connects to a path with this ending.
#: The audit hook only observes the interpreter's own events; root changes the files meanwhile.
_PAUSE = """
import sys

reached = []


def pause(event, arguments):
    if not reached and event == sys.argv[3]:
        if any(str(each).endswith(sys.argv[4]) for each in arguments):
            reached.append(event)
            print("paused", flush=True)
            sys.stdin.readline()


sys.addaudithook(pause)
"""

#: A socket of the storage identity at the endpoint; reports what its one client sent.
_ENDPOINT = """
import json, os, socket, sys

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
    listener.bind(sys.argv[1])
    os.chmod(sys.argv[1], 0o660)
    listener.listen(1)
    print("listening", flush=True)
    channel, _ = listener.accept()
    with channel:
        print(json.dumps({"received": len(channel.recv(1))}), flush=True)
"""

#: Load the identity file as the API does when it starts.
_IDENTITIES = """
import sys
from pathlib import Path
from sc_neurocore.studio.platform.identity import load_studio_identity_store
from sc_neurocore.studio.platform.identity_refusals import StudioIdentityRefused

try:
    load_studio_identity_store(Path(sys.argv[1]))
except StudioIdentityRefused as refused:
    print(refused)
"""


#: Hold the storage folders as the storage service does before it binds its endpoint.
_FOLDERS = """
import json, os, sys
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_namespace import open_storage_directories

config = StorageBoundaryConfiguration.model_validate_json(sys.argv[1])
try:
    with open_storage_directories(config) as held:
        print(json.dumps({"held": os.fstat(held.authority).st_uid}))
except PermissionError as refused:
    print(json.dumps({"refused": str(refused)}))
"""

#: Deliver one command to a live worker's folder as the API does.
_DELIVERY = """
import json, os, sys
from sc_neurocore.studio.platform.storage_live_spool import LiveSpools

spools = LiveSpools(retain=1, max_seed_bytes=1024)
work = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY)
spools.attach(sys.argv[2], work)
os.close(work)
try:
    spools.deliver(sys.argv[2], b"{}", {})
    print(json.dumps({"delivered": True}))
except PermissionError as refused:
    print(json.dumps({"refused": str(refused)}))
finally:
    spools.close()
"""


def _first_line(process: subprocess.Popen[str]) -> str:
    """Return the first line of ``process``, which it prints when it has reached its place."""
    assert process.stdout is not None
    return process.stdout.readline().strip()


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


def test_the_service_outlives_an_event_that_its_audit_log_refuses(namespace: Namespace) -> None:
    """Such a request ends without an answer; the service goes on, and stops when it is told to."""
    log = namespace.base / "audit" / "storage.jsonl"
    log.parent.mkdir(mode=0o700)
    log.write_text('{"event_hash":"torn', encoding="utf-8")
    for owned in (log.parent, log):
        os.chown(owned, namespace.storage.uid, namespace.storage.gid)
    settings = {
        "boundary": namespace.config.model_dump(mode="json"),
        "max_concurrent": 2,
        "max_queued": 0,
        "audit_log_path": str(log),
        "reconcile_seconds": 60.0,
    }
    configuration = namespace.base / "service.json"
    configuration.write_text(json.dumps(settings), encoding="utf-8")
    service = _start_as(namespace.storage, namespace.shared_gid, _SERVICE, str(configuration))
    try:
        assert _first_line(service) == "ready"
        unanswered = [_client_refusal(namespace)["refused"] for _ in range(2)]
        log.unlink()
        answered = _client_refusal(namespace)
    finally:
        service.terminate()
        _, errors = service.communicate(timeout=CHILD_TIMEOUT_SECONDS)
    assert unanswered == ["EOFError", "EOFError"]
    assert answered == {"refused": "KeyError", "reason": repr(JOB)}, "no such job is an answer"
    assert errors.count("Studio audit log refuses events: AuditLastRowUnreadable") == 2
    assert service.returncode == 0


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


def _paused_client(namespace: Namespace, event: str, ending: str) -> subprocess.Popen[str]:
    """Start the API side and return it stopped right before ``event`` on the path."""
    config = namespace.config.model_dump_json()
    client = _start_as(
        namespace.api, namespace.shared_gid, _PAUSE + _CLIENT, config, JOB, event, ending
    )
    assert _first_line(client) == "paused"
    return client


def test_the_client_refuses_an_endpoint_parent_exchanged_while_it_walks_there(
    namespace: Namespace,
) -> None:
    """The folder the client holds open must still be the one the configured path names."""
    client = _paused_client(namespace, "open", "endpoint")
    moved = namespace.base.with_name(f"{namespace.base.name}-moved")
    namespace.base.rename(moved)
    try:
        namespace.base.mkdir(mode=0o755)
        _endpoint_parent(namespace.base, namespace.storage, namespace.shared_gid)
        assert _last_json(client, "go\n") == {
            "refused": "PermissionError",
            "reason": "storage endpoint parent changed",
        }
    finally:
        shutil.rmtree(namespace.base)
        moved.rename(namespace.base)


def test_the_client_sends_nothing_to_an_endpoint_exchanged_while_it_connects(
    namespace: Namespace,
) -> None:
    """Even another socket of the storage identity is not the endpoint the client has checked."""
    path = namespace.config.socket_path
    checked = _start_as(namespace.storage, namespace.shared_gid, _ENDPOINT, str(path))
    try:
        assert _first_line(checked) == "listening"
        client = _paused_client(namespace, "socket.connect", path.name)
        path.rename(path.with_name("checked.sock"))
        other = _start_as(namespace.storage, namespace.shared_gid, _ENDPOINT, str(path))
        assert _first_line(other) == "listening"
        assert _last_json(client, "go\n") == {
            "refused": "PermissionError",
            "reason": "storage endpoint changed during connection",
        }
        assert _last_json(other) == {"received": 0}
    finally:
        checked.kill()
        checked.communicate(timeout=CHILD_TIMEOUT_SECONDS)


def test_the_storage_side_holds_no_folder_below_one_the_api_identity_owns(
    namespace: Namespace,
) -> None:
    """Whoever owns an ancestor can exchange what is below it, so the service does not start."""
    config = namespace.config.model_dump_json()
    trusted = _start_as(namespace.storage, namespace.shared_gid, _FOLDERS, config)
    assert _last_json(trusted) == {"held": namespace.storage.uid}
    os.chown(namespace.base, namespace.api.uid, namespace.api.gid)
    refused = _start_as(namespace.storage, namespace.shared_gid, _FOLDERS, config)
    assert _last_json(refused) == {"refused": "storage ancestor is not owned by a trusted identity"}


def test_the_api_publishes_nothing_in_a_control_folder_of_another_account(
    namespace: Namespace,
) -> None:
    """Another account could exchange a command before the worker reads it, so none is written."""
    work = namespace.base / "work"
    control = work / STUDIO_CONTROL_DIR
    control.mkdir(parents=True)
    for folder in (work, control):
        folder.chmod(0o755)
        os.chown(folder, namespace.api.uid, namespace.api.gid)
    command = control / STUDIO_CONTROL_COMMAND_FILE
    own = _start_as(namespace.api, namespace.shared_gid, _DELIVERY, str(work), JOB)
    assert _last_json(own) == {"delivered": True}
    assert command.read_bytes() == b"{}"
    command.unlink()
    os.chown(control, namespace.storage.uid, namespace.storage.gid)
    control.chmod(0o777)
    other = _start_as(namespace.api, namespace.shared_gid, _DELIVERY, str(work), JOB)
    assert _last_json(other) == {"refused": "spool control directory is not owned by the API"}
    assert list(control.iterdir()) == []


def _privileged_launcher(namespace: Namespace, compute: Identity) -> WorkerLauncher:
    """Return root's launcher that would start the workers as ``compute``."""
    launcher = WorkerLauncher(
        LauncherConfiguration(
            api_uid=namespace.api.uid,
            worker_uid=compute.uid,
            worker_gid=compute.gid,
            spool_root=namespace.base / "spool",
            socket_path=namespace.config.socket_path,
            python_executable=Path(sys.executable),
            python_path=(REPOSITORY / "src",),
            max_workers=1,
            max_records=1,
            max_memory_bytes=1 << 30,
            max_cpu_seconds=10,
            max_open_files=64,
            max_file_bytes=1 << 20,
            max_processes=16,
            stop_rounds=2,
            transfer_timeout_seconds=time_limit(5.0, ceiling=60),
        )
    )
    assert launcher.privileged
    return launcher


def test_a_privileged_launcher_keeps_the_api_and_compute_identities_apart(
    namespace: Namespace,
) -> None:
    """Root could start a worker as the API account; such a configuration never starts."""
    launcher = _privileged_launcher(namespace, namespace.api)
    with pytest.raises(PermissionError, match="requires distinct API and compute identities"):
        launcher.start()
    assert not namespace.config.socket_path.exists()


def test_a_privileged_launcher_never_shares_the_compute_identity_with_other_processes(
    namespace: Namespace,
) -> None:
    """A running process of that identity could reach the workers, so nothing is started."""
    path = namespace.base / "endpoint" / "other.sock"
    other = _start_as(namespace.storage, namespace.shared_gid, _ENDPOINT, str(path))
    try:
        assert _first_line(other) == "listening"
        launcher = _privileged_launcher(namespace, namespace.storage)
        with pytest.raises(PermissionError, match="has processes this launcher does not own"):
            launcher.start()
        assert other.poll() is None
        assert not namespace.config.socket_path.exists()
    finally:
        other.kill()
        other.communicate(timeout=CHILD_TIMEOUT_SECONDS)


def test_an_identity_file_of_another_account_is_not_read(namespace: Namespace) -> None:
    """In the API's own folder too, a readable file of another account defines no identity."""
    folder = namespace.base / "identities"
    folder.mkdir(mode=0o700)
    os.chown(folder, namespace.api.uid, namespace.api.gid)
    store = folder / "identities.json"
    store.write_bytes(b"{}")
    store.chmod(0o644)
    os.chown(store, namespace.storage.uid, namespace.storage.gid)
    reader = _start_as(namespace.api, namespace.shared_gid, _IDENTITIES, str(store))
    out, err = reader.communicate(timeout=CHILD_TIMEOUT_SECONDS)
    assert (reader.returncode, err) == (0, "")
    assert out == "Studio identity file must be owned by the account running Studio.\n"
    kept = store.stat()
    assert (kept.st_uid, kept.st_mode & 0o777) == (namespace.storage.uid, 0o644)
