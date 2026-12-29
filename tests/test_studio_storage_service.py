# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — storage authority service entry

"""The storage service starts, recovers, reconciles, refuses strangers and stops.

The service runs as its own process through its command-line entry over a
real namespace this test prepares. The test process is not the configured
API identity, so its connection is the real refusal of a foreign peer; the
service keeps running. Abandoned work is left by real processes that exit.
It stops on SIGTERM even when the process that started it blocked the signal.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

import pytest
from pydantic import ValidationError

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.storage_service import StorageService, load_service_configuration
from tests.studio_seccomp_support import REPOSITORY
from tests.studio_storage_launcher_support import UNIX_SOCKET_PATH_LIMIT, short_root
from tests.studio_storage_supervision_support import JOB, admit
from tools.host_limits import time_limit

DEAD_JOB = "sj_" + "d" * 16
#: The base folder's name as ``mkdtemp(prefix="scs")`` makes it, and the service's one socket below it.
SERVICE_BASE_NAME = "/scs" + "0" * 8
SERVICE_SOCKET = "/endpoint/storage.sock"

#: Look for the service socket's temporary folder in a run of its own.
_SHORT_ROOT = """
import sys

from tests.studio_storage_launcher_support import short_root

short_root(base_name=sys.argv[1], longest_suffix=sys.argv[2], purpose="the storage service's socket")
"""


@pytest.fixture
def base() -> Iterator[Path]:
    """Short private base so the service socket path fits the Unix limit.

    The base is made under the run's TMPDIR when that is short enough, else under
    ``XDG_RUNTIME_DIR``; when neither is, the run is told how short TMPDIR must be,
    rather than the service failing to start without a word.

    Yields
    ------
    Path
        A new folder with ``authority`` and ``endpoint``; it is removed afterwards.
    """
    root = short_root(
        base_name=SERVICE_BASE_NAME,
        longest_suffix=SERVICE_SOCKET,
        purpose="the storage service's socket",
    )
    path = Path(tempfile.mkdtemp(prefix="scs", dir=root))
    (path / "authority").mkdir(mode=0o700)
    (path / "endpoint").mkdir(mode=0o2750)
    (path / "endpoint").chmod(0o2750)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _configuration(base: Path) -> dict[str, object]:
    """Return a complete service configuration over the test's namespace.

    Parameters
    ----------
    base : Path
        The private namespace from the ``base`` fixture.

    Returns
    -------
    dict[str, object]
        The configuration, with this process's uid as the storage identity and
        other uids for the API and the workers.
    """
    return {
        "boundary": {
            "storage_uid": os.getuid(),
            "api_uid": os.getuid() + 1,
            "worker_uid": os.getuid() + 2,
            "authority_root": str(base / "authority"),
            "spool_root": str(base / "spool"),
            "socket_path": str(base / "endpoint" / "storage.sock"),
            "workspace": "default",
            "frame_max_bytes": 8192,
            "max_metadata_bytes": 4096,
            "max_seed_bytes": 8192,
            "max_seed_entries": 16,
            "max_manifest_bytes": 1024,
            "max_artifact_bytes": 65536,
            "max_artifact_entries": 16,
            "transfer_timeout_seconds": 0.2,
            "max_connections": 2,
        },
        "max_concurrent": 2,
        "max_queued": 0,
        "audit_log_path": str(base / "audit.jsonl"),
        "reconcile_seconds": 0.2,
    }


def _dead_identity() -> str:
    """Return the supervisor identity of a process that has already exited.

    Returns
    -------
    str
        The identity, taken while the process ran and returned after it ended.
    """
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    identity = supervisor_identity(child.pid)
    child.wait(timeout=time_limit(300))
    return identity


def test_the_base_leaves_room_for_the_service_socket(base: Path) -> None:
    """The service's socket path under the test's base fits the Unix limit.

    Parameters
    ----------
    base : Path
        The service's private namespace.
    """
    assert base.name.startswith("scs") and len("/" + base.name) == len(SERVICE_BASE_NAME)
    assert len(os.fsencode(str(base) + SERVICE_SOCKET)) < UNIX_SOCKET_PATH_LIMIT


def test_no_folder_short_enough_for_the_service_socket_is_named(tmp_path: Path) -> None:
    """Under folders too long for the socket, the run is told the length that fits.

    A run of its own has ``TMPDIR`` and ``XDG_RUNTIME_DIR`` both set to a
    folder whose path is too long for the socket, so the real lookup of its
    temporary folder finds none short enough.

    Parameters
    ----------
    tmp_path : Path
        Holds the long folder.
    """
    long_folder = tmp_path / ("x" * 90)
    long_folder.mkdir()
    room = UNIX_SOCKET_PATH_LIMIT - 1 - len(SERVICE_BASE_NAME) - len(SERVICE_SOCKET)
    child = subprocess.run(
        [sys.executable, "-c", _SHORT_ROOT, SERVICE_BASE_NAME, SERVICE_SOCKET],
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
        env={
            **os.environ,
            "TMPDIR": str(long_folder),
            "XDG_RUNTIME_DIR": str(long_folder),
            "PYTHONPATH": os.pathsep.join((str(REPOSITORY), str(REPOSITORY / "src"))),
        },
        timeout=time_limit(1800),
        check=False,
    )
    assert child.returncode == 1, child.stdout + child.stderr
    assert (
        f"AssertionError: no temporary folder of at most {room} bytes "
        "for the storage service's socket"
    ) in child.stderr
    assert repr(str(long_folder)) in child.stderr


def test_configuration_is_exact(base: Path) -> None:
    """Only the complete, unambiguous configuration loads."""
    path = base / "service.json"
    path.write_text(json.dumps(_configuration(base)))
    assert load_service_configuration(path).max_concurrent == 2
    for text in (
        json.dumps({**_configuration(base), "extra": 1}),
        '{"max_queued": 0, "max_queued": 1}',
        "[" * 100000,
    ):
        path.write_text(text)
        with pytest.raises((ValueError, ValidationError)):
            load_service_configuration(path)


def test_the_service_recovers_reconciles_refuses_strangers_and_stops(base: Path) -> None:
    """Startup finishes a left purge; idle reconciliation resolves an abandoned job."""
    ledger = StudioJobLedger(root=base / "authority")
    try:
        # A committed purge of a record already deleted, left by an owner that
        # exited before cleanup; there was no directory to stage.
        with ledger.transaction() as connection:
            connection.execute(
                "INSERT INTO job_purges VALUES(?,?,?,?,?)",
                (DEAD_JOB, _dead_identity(), None, None, "committed"),
            )
        # A running job delegated to an API generation that has exited.
        live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        admit(ledger, supervisor=supervisor_identity(live.pid))
        ledger.transition(JOB, "running")
        live.kill()
        live.wait(timeout=time_limit(300))
    finally:
        ledger.close()
    config = base / "service.json"
    config.write_text(json.dumps(_configuration(base)))
    service = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sc_neurocore.studio.platform.storage_service",
            "--configuration",
            str(config),
        ],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert service.stdout is not None
        assert service.stdout.readline() == b"ready\n"
        for _ in range(2):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stranger:
                stranger.settimeout(time_limit(300))
                stranger.connect(str(base / "endpoint" / "storage.sock"))
                assert stranger.recv(1) == b""
        observer = StudioJobLedger(root=base / "authority")
        try:
            deadline = time.monotonic() + time_limit(300)
            while observer.record(JOB).status == "running":
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert observer.record(JOB).status == "interrupted"
            purges = observer.connection().execute("SELECT COUNT(*) FROM job_purges")
            assert purges.fetchone()[0] == 0
        finally:
            observer.close()
        assert service.poll() is None
    finally:
        service.send_signal(signal.SIGTERM)
        try:
            assert service.wait(timeout=time_limit(300)) == 0, (
                service.stderr.read() if service.stderr else ""
            )
        finally:
            for stream in (service.stdout, service.stderr):
                if stream is not None:
                    stream.close()
    assert not (base / "endpoint" / "storage.sock").exists()


def _blocked_signals(pid: int, *, proc: Path = Path("/proc")) -> int | None:
    """Return the blocked-signal mask of a process, read from ``/proc``, or ``None`` without an entry.

    Parameters
    ----------
    pid : int
        The process.
    proc : Path
        The process file system; a host without one has no entry to read.

    Returns
    -------
    int or None
        The ``SigBlk`` bit mask: bit ``n - 1`` is set when signal ``n`` is blocked;
        ``None`` when ``proc`` holds no status entry for the process.
    """
    status = proc / str(pid) / "status"
    if not status.exists():
        return None
    for line in status.read_text(encoding="ascii").splitlines():
        if line.startswith("SigBlk:"):
            return int(line.split()[1], 16)
    raise AssertionError(f"no SigBlk line for process {pid}")


def test_the_mask_reader_parses_a_status_entry(tmp_path: Path) -> None:
    """A process's ``SigBlk`` line is read as its blocked-signal mask.

    Parameters
    ----------
    tmp_path : Path
        A folder standing in for ``/proc``.
    """
    (tmp_path / "4242").mkdir()
    (tmp_path / "4242" / "status").write_text(
        "Name:\tpython\nSigBlk:\t0000000000004002\nSigIgn:\t0\n", encoding="ascii"
    )
    assert _blocked_signals(4242, proc=tmp_path) == 0x4002


def test_the_mask_reader_answers_none_where_proc_has_no_entry(tmp_path: Path) -> None:
    """Where ``/proc`` holds no entry for the process, as on a host without it, there is no mask to read.

    Parameters
    ----------
    tmp_path : Path
        An empty folder standing in for ``/proc``.
    """
    assert _blocked_signals(4242, proc=tmp_path) is None


@pytest.mark.skipif(
    not hasattr(signal, "pthread_sigmask"), reason="the service needs POSIX signal masks"
)
def test_the_service_stops_on_sigterm_although_its_starter_blocked_it(base: Path) -> None:
    """A mask blocking SIGTERM and SIGINT, handed down at start, does not keep the service running.

    A process inherits the blocked-signal mask of the one that starts it. With
    the two blocked, the service's handlers would never run, and SIGTERM would
    leave it serving. The stop is checked on every POSIX host; the service's own
    mask is read where ``/proc`` has it.

    Parameters
    ----------
    base : Path
        The service's private namespace.
    """
    config = base / "service.json"
    config.write_text(json.dumps(_configuration(base)))
    handled = {signal.SIGTERM, signal.SIGINT}
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, handled)
    try:
        service = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sc_neurocore.studio.platform.storage_service",
                "--configuration",
                str(config),
            ],
            cwd=REPOSITORY,
            env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
    try:
        assert service.stdout is not None
        assert service.stdout.readline() == b"ready\n"
        blocked = _blocked_signals(service.pid)
        service.send_signal(signal.SIGTERM)
        try:
            returncode = service.wait(timeout=time_limit(300))
        except subprocess.TimeoutExpired:
            returncode = None
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(timeout=time_limit(300))
        for stream in (service.stdout, service.stderr):
            if stream is not None:
                stream.close()
    assert returncode == 0, "the service did not stop on SIGTERM within 10 s and was killed"
    if blocked is not None:
        assert blocked & ((1 << (signal.SIGTERM - 1)) | (1 << (signal.SIGINT - 1))) == 0
    assert not (base / "endpoint" / "storage.sock").exists()


def test_idle_reconciliation_waits_for_its_interval(base: Path) -> None:
    """Between intervals an idle service only waits; the next interval resolves."""
    payload = {**_configuration(base), "reconcile_seconds": 0.5}
    path = base / "service.json"
    path.write_text(json.dumps(payload))
    service = StorageService(load_service_configuration(path))
    try:
        with service.listener:
            service.reconcile()
            live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            admit(service.ledger, supervisor=supervisor_identity(live.pid))
            service.ledger.transition(JOB, "running")
            live.kill()
            live.wait(timeout=time_limit(300))
            service.serve_once()
            assert service.ledger.record(JOB).status == "running"
            time.sleep(0.5)
            service.serve_once()
            assert service.ledger.record(JOB).status == "interrupted"
    finally:
        service.ledger.close()


def test_service_limits_nesting_to_the_boundary_object(base: Path) -> None:
    """Allow quoted delimiters and reject nested boundary fields.

    Parameters
    ----------
    base : Path
        Temporary directory for a service configuration.
    """
    path = base / "service.json"
    payload = _configuration(base)
    payload["audit_log_path"] = str(base / "audit[{}].jsonl")
    path.write_text(json.dumps(payload))
    assert load_service_configuration(path).audit_log_path == base / "audit[{}].jsonl"
    for text in ('{"boundary":{"api_uid":[1]}}', "[" * 10000 + "]" * 10000):
        path.write_text(text)
        with pytest.raises(ValueError, match="storage service JSON nesting is invalid"):
            load_service_configuration(path)
