# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — live worker directories of the API generation

"""The API reads a worker's live files and delivers control through its spool.

The spool is staged for real; the worker side is a real child interpreter
using the worker's own ``StudioJobContext`` to append events, consume the
command and read control seeds. Hostile entries are real links and pipes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_models import (
    StudioJobArtifactUnavailable,
    StudioJobRejected,
)
from sc_neurocore.studio.platform.storage_live_spool import LiveSpools
from sc_neurocore.studio.platform.storage_spool_reclaim import generation_is_claimed
from sc_neurocore.studio.platform.storage_spool_staging import StagedGeneration, stage_generation
from sc_neurocore.studio.platform.storage_worker_bootstrap import WorkerDescriptor
from tests.studio_audit_event_support import before_call, before_event
from tests.studio_seccomp_support import REPOSITORY
from tools.host_limits import time_limit

JOB = "sj_" + "4" * 16
OTHER, THIRD = "sj_" + "5" * 16, "sj_" + "7" * 16

WORKER = (
    "import json, sys, threading\n"
    "from pathlib import Path\n"
    "from sc_neurocore.studio.platform.jobs_context import StudioJobContext\n"
    "context = StudioJobContext(job_id=sys.argv[2], work_dir=Path(sys.argv[1]),\n"
    "    cancel_event=threading.Event(), max_artifact_bytes=1 << 20)\n"
    "command = context.poll_control_command()\n"
    "seed = context.read_control_seed('nested/weights.bin')\n"
    "context.append_artifact_event('events.jsonl', {'seen': command, 'seed': seed.hex()})\n"
    "print(json.dumps({'again': context.poll_control_command()}))\n"
)


def _stage(tmp_path: Path, job: str, generation: str) -> AbstractContextManager[StagedGeneration]:
    """Stage one generation of a job in the spool of the test."""
    spool = tmp_path / "spool"
    spool.mkdir(exist_ok=True)
    descriptor = WorkerDescriptor(
        version="studio.worker.descriptor.v1",
        job_id=job,
        generation=generation * 32,
        task_name="analysis.run",
        authorized_route="/api/analysis/jobs",
        supervisor=supervisor_identity(),
        max_artifact_bytes=1024,
    )
    return stage_generation(spool, descriptor, payload=b"{}", seeds={}, group=os.getgid())


@pytest.fixture
def staged(tmp_path: Path) -> Iterator[StagedGeneration]:
    """Hold one generation that the API staged for the job."""
    with _stage(tmp_path, JOB, "c") as held:
        yield held


@pytest.fixture
def finish(tmp_path: Path) -> Callable[[LiveSpools, str, str], Path]:
    """Return a function that runs a generation through the registry and gives its folder."""

    def run(live: LiveSpools, job: str, generation: str) -> Path:
        """Stage, attach and retire; afterwards the registry alone holds the folder."""
        with _stage(tmp_path, job, generation) as held:
            live.attach(job, held.directory)
            (held.path / job / "events.jsonl").write_bytes(b"done\n")
        live.retire(job)
        return held.path

    return run


def _is_open(file: Path) -> bool:
    """Say whether this process has a file open."""
    links = Path("/proc/self/fd").iterdir()
    return any(os.path.samefile(link, file) for link in links if link.exists())


def _is_claimed(generation: Path) -> bool:
    """Ask as the launcher does before it removes the folder."""
    descriptor = os.open(generation, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return generation_is_claimed(descriptor)
    finally:
        os.close(descriptor)


@pytest.fixture
def live() -> Iterator[LiveSpools]:
    """Hold the registry of an API that keeps one finished job."""
    spools = LiveSpools(retain=1, max_seed_bytes=64)
    try:
        yield spools
    finally:
        spools.close()


def test_a_real_worker_consumes_delivered_control_and_its_output_is_read_live(
    staged: StagedGeneration, live: LiveSpools
) -> None:
    """Command and seed arrive whole; appended events are read by offset."""
    live.attach(JOB, staged.directory)
    live.deliver(JOB, b'{"action": "pause"}', {"nested/weights.bin": b"\x01\x02"})
    worker = subprocess.run(
        [sys.executable, "-c", WORKER, str(staged.path / JOB), JOB],
        capture_output=True,
        check=True,
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
        text=True,
        timeout=time_limit(1800),
    )
    assert json.loads(worker.stdout.splitlines()[-1]) == {"again": None}
    # A second delivery reuses the staged control directories it created.
    live.deliver(JOB, b'{"action": "resume"}', {"nested/weights.bin": b"\x03"})
    control = staged.path / JOB
    assert (control / ".studio_control" / "command.json").read_bytes() == b'{"action": "resume"}'
    # Modes are explicit, whatever the API's umask: the compute group reads them.
    nested = control / ".studio_control_seed" / "nested"
    assert stat.S_IMODE(nested.stat().st_mode) == 0o2750
    for published in (nested / "weights.bin", control / ".studio_control" / "command.json"):
        assert stat.S_IMODE(published.stat().st_mode) == 0o640
    assert (control / ".studio_control_seed" / "nested" / "weights.bin").read_bytes() == b"\x03"
    first, offset = live.read(JOB, "events.jsonl", offset=0, max_bytes=8)
    rest, end = live.read(JOB, "events.jsonl", offset=offset, max_bytes=1 << 16)
    event = json.loads(first + rest)
    assert (offset, end) == (8, len(first + rest))
    assert event["seen"] == {"action": "pause"} and event["seed"] == "0102"
    assert live.read(JOB, "events.jsonl", offset=end, max_bytes=8) == (b"", end)
    assert live.read(JOB, "absent.jsonl", offset=3, max_bytes=8) == (b"", 3)


def test_finished_directories_are_kept_within_the_bound(
    staged: StagedGeneration, live: LiveSpools
) -> None:
    """A retired job stays readable, its folders too, until a later one displaces it."""
    (staged.path / JOB / "events.jsonl").write_bytes(b"done\n")
    (staged.path / JOB / "logs").mkdir()
    (staged.path / JOB / "logs" / "run.txt").write_bytes(b"line\n")
    live.attach(JOB, staged.directory)
    live.attach(JOB, staged.directory)
    live.retire(JOB)
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"done\n", 5)
    assert live.read(JOB, "logs/run.txt", offset=2, max_bytes=2) == (b"ne", 4)
    with pytest.raises(StudioJobRejected, match="unavailable"):
        live.deliver(JOB, b"{}", {})
    live.attach(OTHER, staged.directory)
    live.retire(OTHER)
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"", 0)


def test_reads_and_deliveries_leave_no_descriptor_open(
    staged: StagedGeneration, live: LiveSpools
) -> None:
    """The API answers for days, so one descriptor per call would end it."""
    nested = staged.path / JOB / "logs" / "first"
    nested.mkdir(parents=True)
    (nested / "run.txt").write_bytes(b"line\n")
    live.attach(JOB, staged.directory)
    held = os.listdir("/proc/self/fd")
    for _ in range(3):
        assert live.read(JOB, "logs/first/run.txt", offset=0, max_bytes=64) == (b"line\n", 5)
        assert live.read(JOB, "logs/first/absent.txt", offset=0, max_bytes=64) == (b"", 0)
        live.deliver(JOB, b"{}", {"nested/weights.bin": b"1"})
    assert len(os.listdir("/proc/self/fd")) == len(held)


def test_a_running_job_holds_one_folder_until_the_registry_closes(
    tmp_path: Path, live: LiveSpools
) -> None:
    """A new generation takes the place of the former one, and closing lets it go too."""
    folders = []
    for generation in ("a", "b"):
        with _stage(tmp_path, JOB, generation) as held:
            live.attach(JOB, held.directory)
            live.attach(JOB, held.directory)
        folders.append(held.path)
    assert [_is_claimed(folder) for folder in folders] == [False, True]
    live.close()
    assert not _is_claimed(folders[-1])


def test_a_job_that_runs_again_is_read_from_its_new_folder(
    tmp_path: Path, live: LiveSpools, finish: Callable[[LiveSpools, str, str], Path]
) -> None:
    """The stream of a repetition never shows the lines of the run before it."""
    finish(live, JOB, "a")
    with _stage(tmp_path, JOB, "b") as held:
        live.attach(JOB, held.directory)
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"", 0)
    (held.path / JOB / "events.jsonl").write_bytes(b"again\n")
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"again\n", 6)


def test_a_job_that_finishes_again_lets_its_earlier_folder_go(
    live: LiveSpools, finish: Callable[[LiveSpools, str, str], Path]
) -> None:
    """The newer folder takes the place of the older one, and closing lets it go too."""
    first, second = finish(live, JOB, "a"), finish(live, JOB, "b")
    assert (_is_claimed(first), _is_claimed(second)) == (False, True)
    live.close()
    assert not _is_claimed(second)


@pytest.mark.parametrize("retain", [0, 1, 2])
def test_the_folders_of_other_jobs_go_beyond_the_bound(
    finish: Callable[[LiveSpools, str, str], Path], retain: int
) -> None:
    """The jobs that finished last stay, as many as the bound says."""
    live = LiveSpools(retain=retain, max_seed_bytes=64)
    try:
        folders = [finish(live, job, "a") for job in (JOB, OTHER, THIRD)]
        assert [_is_claimed(folder) for folder in folders] == [retain > 2, retain > 1, retain > 0]
    finally:
        live.close()
    assert not any(_is_claimed(folder) for folder in folders)


def test_a_job_that_finishes_again_is_the_newest(
    finish: Callable[[LiveSpools, str, str], Path],
) -> None:
    """A repeated job moves to the end of the order, so an older one is displaced before it."""
    live = LiveSpools(retain=2, max_seed_bytes=64)
    try:
        finish(live, JOB, "a")
        between = finish(live, OTHER, "a")
        repeated = finish(live, JOB, "b")
        last = finish(live, THIRD, "a")
        assert [_is_claimed(folder) for folder in (between, repeated, last)] == [False, True, True]
    finally:
        live.close()


def test_a_read_that_has_begun_keeps_the_folder_until_it_ends(
    live: LiveSpools, finish: Callable[[LiveSpools, str, str], Path]
) -> None:
    """The job is displaced between two calls of one read; only the next read finds nothing."""
    folder = finish(live, JOB, "a")
    claimed: list[bool] = []

    def displace() -> None:
        """Let another job take the only place, then ask whether the launcher could remove."""
        finish(live, OTHER, "a")
        claimed.append(_is_claimed(folder))

    with before_event("open", lambda arguments: arguments[0] == "events.jsonl", displace) as left:
        assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"done\n", 5)
    assert (left, claimed) == ([0], [True])
    assert not _is_claimed(folder)
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"", 0)


@pytest.mark.parametrize("call", [os.fstat, os.pread], ids=["look", "read"])
def test_an_opened_file_is_read_while_the_folder_is_kept(
    live: LiveSpools,
    finish: Callable[[LiveSpools, str, str], Path],
    call: Callable[..., object],
) -> None:
    """The job is displaced after its file was opened; the read still ends in a kept folder."""
    folder = finish(live, JOB, "a")
    claimed: list[bool] = []

    def displace() -> None:
        """Let another job take the only place, then ask whether the launcher could remove."""
        finish(live, OTHER, "a")
        claimed.append(_is_claimed(folder))

    with before_call(call, displace) as left:
        assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"done\n", 5)
    assert (left, claimed) == ([0], [True])
    assert not _is_claimed(folder)


def test_a_file_is_closed_before_its_folder_is_let_go(
    live: LiveSpools, finish: Callable[[LiveSpools, str, str], Path]
) -> None:
    """The launcher never finds a folder free in which the API still has a file open."""
    folder = finish(live, JOB, "a")
    seen: list[tuple[bool, bool]] = []

    def look() -> None:
        """Note at the close of the file, then of the folder, whether the file is open and who holds the folder."""
        if not seen:
            finish(live, OTHER, "a")
        seen.append((_is_open(folder / JOB / "events.jsonl"), _is_claimed(folder)))

    with before_call(os.close, look, after=os.pread, times=2) as left:
        assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"done\n", 5)
    assert (left, seen) == ([0], [(True, True), (False, True)])
    assert not _is_claimed(folder)


def test_a_delivery_that_has_begun_keeps_the_folder_until_it_ends(
    tmp_path: Path, live: LiveSpools, finish: Callable[[LiveSpools, str, str], Path]
) -> None:
    """The job ends and is displaced while its command is being written."""
    with _stage(tmp_path, JOB, "a") as held:
        live.attach(JOB, held.directory)
    claimed: list[bool] = []

    def displace() -> None:
        """End the job, and let another one take the only place."""
        live.retire(JOB)
        finish(live, OTHER, "a")
        claimed.append(_is_claimed(held.path))

    with before_event("open", lambda arguments: arguments[0] == ".studio_control", displace):
        live.deliver(JOB, b'{"action": "stop"}', {})
    command = held.path / JOB / ".studio_control" / "command.json"
    assert (claimed, command.read_bytes()) == ([True], b'{"action": "stop"}')
    assert not _is_claimed(held.path)


@pytest.mark.parametrize("entry", ["link", "pipe", "linked-directory", "escape"])
def test_hostile_live_entries_are_unavailable(
    staged: StagedGeneration, live: LiveSpools, tmp_path: Path, entry: str
) -> None:
    """Links, pipes and escaping paths planted by the worker are never read."""
    work = staged.path / JOB
    secret = tmp_path / "secret"
    secret.write_bytes(b"api secret")
    path = "events.jsonl"
    if entry == "link":
        (work / "events.jsonl").symlink_to(secret)
    elif entry == "pipe":
        os.mkfifo(work / "events.jsonl")
    elif entry == "linked-directory":
        (work / "logs").symlink_to(tmp_path, target_is_directory=True)
        path = "logs/secret"
    else:
        path = "../../secret"
    live.attach(JOB, staged.directory)
    with pytest.raises(StudioJobArtifactUnavailable):
        live.read(JOB, path, offset=0, max_bytes=64)


def test_delivery_bounds_and_ownership_are_enforced(
    staged: StagedGeneration, live: LiveSpools, tmp_path: Path
) -> None:
    """Oversized or escaping deliveries are refused; a replaced control directory too."""
    live.attach(JOB, staged.directory)
    with pytest.raises(StudioJobRejected, match="command"):
        live.deliver(JOB, b"x" * (1024 * 1024 + 1), {})
    with pytest.raises(StudioJobRejected, match="seed input"):
        live.deliver(JOB, b"{}", {"big.bin": b"x" * 65})
    with pytest.raises(StudioJobRejected, match="escapes"):
        live.deliver(JOB, b"{}", {"../x": b""})
    control = staged.path / JOB / ".studio_control"
    control.rmdir()
    control.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        live.deliver(JOB, b"{}", {})
    assert not (tmp_path / "command.json").exists()
    with pytest.raises(ValueError):
        live.read(JOB, "events.jsonl", offset=-1, max_bytes=1)
    with pytest.raises(ValueError):
        live.read(JOB, "events.jsonl", offset=0, max_bytes=0)
    with pytest.raises(ValueError):
        LiveSpools(retain=-1, max_seed_bytes=1)
    with pytest.raises(KeyError):
        live.retire("sj_" + "6" * 16)
