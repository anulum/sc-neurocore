# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The launcher keeps the compute spool free of finished jobs

"""The real launcher service removes the folders that nobody uses any more.

The launcher and the API have one identity here. That root removes what belongs to
two other accounts is part of the acceptance with several identities.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import stat
import threading
import time
from pathlib import Path

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.storage_generation_supervisor import GenerationSupervisor
from sc_neurocore.studio.platform.storage_worker_spawn import generation_spool_ready
from tests.studio_seccomp_support import run_child
from tests.studio_storage_generation_runs import SIMULATE, analysis_job, api_runtime, sealed
from tests.studio_storage_generation_runs import authority as authority
from tests.studio_storage_generation_runs import base as base
from tests.studio_storage_generation_runs import ledger as ledger
from tests.studio_storage_generation_support import Authority
from tests.studio_storage_launcher_support import (
    GEN_A,
    GEN_B,
    JOB_A,
    JOB_B,
    configuration,
    prepare,
    release_claims,
    send,
    shutdown,
    start,
)
from tests.studio_storage_supervision_support import JOB, admit
from tools.host_limits import time_limit


def _await_empty(spool: Path) -> None:
    """Wait until the running launcher has emptied its spool."""
    deadline = time.monotonic() + time_limit(60.0)
    while any(spool.iterdir()):
        assert time.monotonic() < deadline, sorted(str(path) for path in spool.rglob("*"))
        time.sleep(0.05)


def _await_gone(folder: Path) -> None:
    """Wait until the running launcher has removed a folder."""
    deadline = time.monotonic() + time_limit(60.0)
    while folder.exists():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_sealed_job_leaves_nothing_once_its_stream_has_ended(
    base: Path, ledger: StudioJobLedger, authority: Authority
) -> None:
    """The result is in the authority; the spool goes with the API's last hold on it."""
    admit(ledger, supervisor=supervisor_identity())
    runtime = api_runtime(base, authority)
    running = start(base)
    try:
        supervisor = GenerationSupervisor(runtime, analysis_job(SIMULATE), cancel=threading.Event())
        sealed(supervisor.run())
        # The kept folder of the finished job outlives several passes of the launcher.
        for _ in range(4):
            assert send(running, "status", JOB_B, GEN_B).state == "absent"
            time.sleep(0.5)
        assert (base / "spool" / JOB / supervisor.generation / JOB).is_dir()
        runtime.live.close()
        _await_empty(base / "spool")
    finally:
        shutdown(running)
    assert ledger.record(JOB).status == "completed"


def test_a_stopped_worker_leaves_neither_its_files_nor_its_temporary_folder(base: Path) -> None:
    """The worker's temporary folder lies in the generation and is removed with it."""
    running = start(base)
    try:
        directory = prepare(running.spool_root, JOB_A, GEN_A)
        started = send(running, "launch", JOB_A, GEN_A)
        assert started.state == "running"
        variables = Path(f"/proc/{started.pid}/environ").read_bytes().split(b"\0")
        temporary = directory / "tmp"
        assert f"TMPDIR={temporary}".encode() in variables
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o2770
        (temporary / "unfinished").mkdir()
        (temporary / "unfinished" / "netlist.v").write_text("module")
        (directory / JOB_A / "half.bin").write_bytes(b"\0" * 4096)
        release_claims()
        # Without the API the folder stays as long as the worker may run.
        assert send(running, "status", JOB_A, GEN_A).state == "running"
        assert (temporary / "unfinished" / "netlist.v").is_file()
        assert send(running, "stop", JOB_A, GEN_A).state == "stopped"
        _await_empty(running.spool_root)
        assert send(running, "status", JOB_A, GEN_A).state == "stopped"
    finally:
        shutdown(running)


def test_a_running_worker_keeps_its_folder_and_only_this_one(base: Path) -> None:
    """The launcher removes another generation of the job meanwhile, so it did look."""
    running = start(base)
    with socket.socket(socket.AF_UNIX) as endpoint:
        try:
            directory = prepare(running.spool_root, JOB_A, GEN_A)
            unused = prepare(running.spool_root, JOB_A, GEN_B)
            # The worker waits here for its grant.
            endpoint.bind(str(directory / "grant.sock"))
            endpoint.listen(1)
            assert send(running, "launch", JOB_A, GEN_A).state == "running"
            release_claims()
            _await_gone(unused)
            assert send(running, "status", JOB_A, GEN_A).state == "running"
            assert (directory / "input" / "payload.json").is_file()
            assert send(running, "stop", JOB_A, GEN_A).state == "stopped"
            _await_gone(directory)
        finally:
            shutdown(running)


def test_a_new_launcher_removes_what_a_killed_one_left(base: Path) -> None:
    """The kernel ends the worker with its launcher; the next start finds the folder."""
    first = start(base)
    prepare(first.spool_root, JOB_A, GEN_A)
    assert send(first, "launch", JOB_A, GEN_A).state == "running"
    first.process.kill()
    first.process.communicate(timeout=time_limit(30.0))
    release_claims()
    assert (first.spool_root / JOB_A / GEN_A / "input").is_dir()
    first.socket_path.unlink()
    second = start(base)
    try:
        _await_empty(second.spool_root)
    finally:
        shutdown(second)


def test_folders_of_a_version_without_claims_are_removed(base: Path) -> None:
    """Finished jobs of an earlier version kept their folder for good."""
    for job_id, generation in ((JOB_A, GEN_A), (JOB_A, GEN_B), (JOB_B, GEN_B)):
        directory = base / "spool" / job_id / generation
        (directory / "input").mkdir(parents=True)
        (directory / "input" / "payload.json").write_text("{}")
        (directory / job_id / ".studio_control").mkdir(parents=True)
        (directory / job_id / "waveform.vcd").write_bytes(b"\0" * 4096)
    running = start(base)
    try:
        _await_empty(running.spool_root)
    finally:
        shutdown(running)


def test_a_generation_that_the_api_does_not_hold_is_not_started(base: Path) -> None:
    """Its folder may go at any moment, so neither a free nor a dying one is ready."""
    spool = base / "spool"
    directory = prepare(spool, JOB_A, GEN_A)
    assert generation_spool_ready(spool, JOB_A, GEN_A, os.getuid())
    release_claims()
    assert not generation_spool_ready(spool, JOB_A, GEN_A, os.getuid())
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # The check itself leaves no lock behind.
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not generation_spool_ready(spool, JOB_A, GEN_A, os.getuid())
    finally:
        os.close(descriptor)
    running = start(base)
    try:
        refused = send(running, "launch", JOB_A, GEN_A)
        assert (refused.state, refused.reason) == ("refused", "spool")
    finally:
        shutdown(running)


def _large_folder(base: Path) -> tuple[Path, Path]:
    """Return a folder that takes more than one slice, and the launcher's configuration."""
    large = base / "spool" / JOB_A / GEN_A / JOB_A
    large.mkdir(parents=True)
    for number in range(20_000):
        os.close(os.open(large / str(number), os.O_WRONLY | os.O_CREAT, 0o600))
    config = base / "launcher.json"
    config.write_text(json.dumps(configuration(base)))
    return large, config


def test_a_launcher_that_stops_during_a_removal_lets_the_folder_go(base: Path) -> None:
    """The rest of the folder is free for the next launcher at once."""
    large, config = _large_folder(base)
    outcome = run_child(
        """
import fcntl, json, os, sys, time
from pathlib import Path
from sc_neurocore.studio.platform.storage_launcher_configuration import load_launcher_configuration
from sc_neurocore.studio.platform.storage_worker_launcher import WorkerLauncher
from tools.host_limits import time_limit

folder = Path(sys.argv[2])
whole = left = len(os.listdir(folder))
deadline = time.monotonic() + time_limit(60.0)
with WorkerLauncher(load_launcher_configuration(Path(sys.argv[1]))) as service:
    while left == whole:  # a slice on a busy host may end before the first removal
        assert time.monotonic() < deadline
        service.serve_once()
        left = len(os.listdir(folder))
    generation = os.open(folder.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(generation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        during = "free"
    except BlockingIOError:
        during = "locked"
fcntl.flock(generation, fcntl.LOCK_EX | fcntl.LOCK_NB)
print(json.dumps({"left": left, "during": during}))
""",
        arguments=(str(config), str(large)),
    )
    assert 0 < int(str(outcome["left"])) < 20_000
    assert outcome["during"] == "locked"


def test_a_request_goes_before_the_removal(base: Path) -> None:
    """A large folder is removed in slices, none while a request waits; then the service rests."""
    large, config = _large_folder(base)
    outcome = run_child(
        """
import json, os, socket, sys, time
from pathlib import Path
from sc_neurocore.studio.platform.storage_launcher_client import new_launcher_request
from sc_neurocore.studio.platform.storage_launcher_configuration import load_launcher_configuration
from sc_neurocore.studio.platform.storage_launcher_protocol import (
    LAUNCHER_MESSAGE_MAX_BYTES, decode_launcher_response, encode_launcher_request)
from sc_neurocore.studio.platform.storage_transport import read_frame, write_frame
from sc_neurocore.studio.platform.storage_worker_launcher import WorkerLauncher
from tools.host_limits import time_limit

config = load_launcher_configuration(Path(sys.argv[1]))
folder = Path(sys.argv[2])
deadline = time.monotonic() + time_limit(60.0)
whole = before = len(os.listdir(folder))
with WorkerLauncher(config) as service:
    while before == whole:  # a slice on a busy host may end before the first removal
        assert time.monotonic() < deadline
        service.serve_once()
        before = len(os.listdir(folder))
    with socket.socket(socket.AF_UNIX) as channel:
        channel.connect(str(config.socket_path))
        request = new_launcher_request("status", job_id=sys.argv[3], generation="c" * 32)
        write_frame(channel, encode_launcher_request(request),
            max_bytes=LAUNCHER_MESSAGE_MAX_BYTES, deadline=deadline)
        service.serve_once()
        after = len(os.listdir(folder))
        reply = decode_launcher_response(
            read_frame(channel, max_bytes=LAUNCHER_MESSAGE_MAX_BYTES, deadline=deadline),
            request=request)
    slices = 0
    while os.listdir(config.spool_root):
        assert time.monotonic() < deadline
        service.serve_once()
        slices += 1
    idle = 0.0
    while idle < config.transfer_timeout_seconds / 2:
        assert time.monotonic() < deadline
        began = time.monotonic()
        service.serve_once()
        idle = time.monotonic() - began
print(json.dumps({"before": before, "after": after, "state": reply.state, "slices": slices}))
""",
        arguments=(str(config), str(large), JOB_B),
    )
    assert 0 < int(str(outcome["before"])) < 20_000
    assert outcome["after"] == outcome["before"]
    assert outcome["state"] == "absent"
    assert int(str(outcome["slices"])) > 1
