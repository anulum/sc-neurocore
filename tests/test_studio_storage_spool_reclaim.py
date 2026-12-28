# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the removal of finished generations from the spool

"""Remove what nobody uses from a real spool, and nothing else."""

from __future__ import annotations

import fcntl
import logging
import os
import resource
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.storage_live_spool import LiveSpools
from sc_neurocore.studio.platform.storage_spool_reclaim import (
    SpoolReclaimer,
    generation_is_claimed,
)
from sc_neurocore.studio.platform.storage_spool_staging import StagedGeneration, stage_generation
from sc_neurocore.studio.platform.storage_worker_bootstrap import WorkerDescriptor
from tests.studio_audit_event_support import before_event
from tests.studio_seccomp_support import REPOSITORY
from tools.host_limits import time_limit

JOB, OTHER = "sj_" + "1" * 16, "sj_" + "2" * 16
FIRST, SECOND = "a" * 32, "b" * 32
DEPTH = 3000


def _never(_job_id: str, _generation: str) -> bool:
    """Say that no worker runs."""
    return False


def _reclaimer(
    spool: Path,
    *,
    owner: int | None = None,
    running: Callable[[str, str], bool] = _never,
    pause: float = 0.0,
) -> SpoolReclaimer:
    """Return a reclaimer for a spool of this account."""
    return SpoolReclaimer(
        spool, owner=os.getuid() if owner is None else owner, running=running, pause=pause
    )


def _whole_pass(reclaimer: SpoolReclaimer) -> None:
    """Wait until a pass is due and run it to its end."""
    time.sleep(reclaimer.rest(60.0))
    began, longest = time.monotonic(), time_limit(60.0)
    reclaimer.advance(longest)
    assert time.monotonic() - began < longest


def _stage(spool: Path, job_id: str = JOB, generation: str = FIRST) -> StagedGeneration:
    """Stage a generation with one seed as the API does, claim included."""
    descriptor = WorkerDescriptor(
        version="studio.worker.descriptor.v1",
        job_id=job_id,
        generation=generation,
        task_name="analysis.run",
        authorized_route="/api/analysis/jobs",
        supervisor=supervisor_identity(),
        max_artifact_bytes=1024,
    )
    return stage_generation(
        spool, descriptor, payload=b"{}", seeds={"inputs/a.bin": b"a"}, group=os.getgid()
    )


@pytest.fixture
def spool(tmp_path: Path) -> Path:
    """Return an empty spool."""
    root = tmp_path / "spool"
    root.mkdir()
    return root


def test_a_generation_stays_until_the_last_reader_lets_it_go(spool: Path) -> None:
    """The claim follows the job from staging through its run to the stream of its last lines."""
    live = LiveSpools(retain=1, max_seed_bytes=64)
    reclaimer = _reclaimer(spool)
    with _stage(spool) as staged:
        _whole_pass(reclaimer)
        live.attach(JOB, staged.directory)
        (staged.path / JOB / "events.jsonl").write_bytes(b"last line\n")
    _whole_pass(reclaimer)
    live.retire(JOB)
    _whole_pass(reclaimer)
    assert live.read(JOB, "events.jsonl", offset=0, max_bytes=64) == (b"last line\n", 10)

    with _stage(spool, OTHER) as displacing:
        live.attach(OTHER, displacing.directory)
    live.retire(OTHER)
    _whole_pass(reclaimer)
    assert [path.name for path in spool.iterdir()] == [OTHER]

    live.close()
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []


def test_the_claim_ends_with_the_process_that_staged_the_generation(spool: Path) -> None:
    """An API that is killed holds nothing; its generations are removed."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\n"
            "from pathlib import Path\n"
            "from tests.test_studio_storage_spool_reclaim import _stage\n"
            "staged = _stage(Path(sys.argv[1]))\n"
            "print('staged', flush=True)\n"
            "time.sleep(3600)  # expires: ended by the test\n",
            str(spool),
        ],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": f"{REPOSITORY / 'src'}{os.pathsep}{REPOSITORY}"},
        stdout=subprocess.PIPE,
        text=True,
    )
    reclaimer = _reclaimer(spool)
    with child:
        assert child.stdout is not None
        assert child.stdout.readline() == "staged\n"
        _whole_pass(reclaimer)
        assert (spool / JOB / FIRST / "input" / "payload.json").read_bytes() == b"{}"
        child.kill()
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []


def test_the_question_whether_a_folder_is_claimed_leaves_it_as_it_was(spool: Path) -> None:
    """The launcher asks it before a start: the API, nobody, or a removal may hold the folder."""
    staged = _stage(spool)
    asked, other = (os.open(staged.path, os.O_RDONLY | os.O_DIRECTORY) for _ in range(2))
    try:
        assert generation_is_claimed(asked)
        staged.close()
        assert not generation_is_claimed(asked)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not generation_is_claimed(asked)
    finally:
        os.close(asked)
        os.close(other)


def test_a_generation_whose_worker_may_run_stays_without_a_claim(spool: Path) -> None:
    """After the end of the API a worker still runs for a moment."""
    _stage(spool).close()
    _stage(spool, generation=SECOND).close()
    alive = {(JOB, FIRST)}
    reclaimer = _reclaimer(spool, running=lambda job_id, name: (job_id, name) in alive)
    _whole_pass(reclaimer)
    assert [path.name for path in (spool / JOB).iterdir()] == [FIRST]
    alive.clear()
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []


def test_only_folders_of_jobs_are_touched(spool: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Names that no job has stay, in the spool and in the folder of a job."""
    _stage(spool).close()
    kept = [JOB.upper(), "notes", f"notes/{FIRST}", f"{JOB}0", f"{JOB}0/{FIRST}", f"{JOB}/{FIRST}0"]
    for name in kept:
        (spool / name).mkdir()
    (spool / JOB / "kept.txt").write_text("kept")
    _whole_pass(_reclaimer(spool))
    assert sorted(path.relative_to(spool).as_posix() for path in spool.rglob("*")) == sorted(
        [*kept, JOB, f"{JOB}/kept.txt"]
    )
    assert caplog.records == []


@pytest.mark.parametrize("name", [OTHER, f"{JOB}/{SECOND}"], ids=["job", "generation"])
def test_a_link_with_the_name_of_a_folder_is_not_followed(
    spool: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    """What it leads to could be removed: it is of this account, and nobody holds it."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _stage(elsewhere, OTHER).close()
    _stage(elsewhere, OTHER, SECOND).close()
    before = sorted(elsewhere.rglob("*"))
    _stage(spool).close()
    target = elsewhere / OTHER
    (spool / name).symlink_to(target if name == OTHER else target / SECOND)
    _whole_pass(_reclaimer(spool))
    assert sorted(elsewhere.rglob("*")) == before
    assert (spool / name).is_symlink()
    assert not (spool / JOB / FIRST).exists()
    assert [record.getMessage() for record in caplog.records] == [
        f"Studio could not remove {name} from the compute spool: Not a directory"
    ]


def test_links_and_special_files_are_removed_without_their_targets(
    spool: Path, tmp_path: Path
) -> None:
    """What a worker links to outside its folder survives."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("outside")
    with _stage(spool) as staged:
        work = staged.path / JOB
        (work / "folder-link").symlink_to(outside, target_is_directory=True)
        (work / "file-link").symlink_to(outside / "file")
        (staged.path / "tmp" / "dangling").symlink_to("nowhere")
        os.link(outside / "file", work / "hard-link")
        os.mkfifo(work / "pipe")
        with socket.socket(socket.AF_UNIX) as endpoint:
            here = os.open(work, os.O_RDONLY)
            endpoint.bind(f"/proc/self/fd/{here}/socket")
            os.close(here)
    _whole_pass(_reclaimer(spool))
    assert list(spool.iterdir()) == []
    assert (outside / "file").read_text() == "outside"
    assert (outside / "file").stat().st_nlink == 1


def test_a_folder_that_becomes_a_link_is_not_followed(spool: Path, tmp_path: Path) -> None:
    """Another worker may exchange a folder just before the step that opens it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("outside")
    outside.chmod(0o711)
    with _stage(spool) as staged:
        folder = staged.path / JOB / "folder"
        folder.mkdir()

    def exchange() -> None:
        """Put a link in the place of the folder."""
        folder.rmdir()
        folder.symlink_to(outside, target_is_directory=True)

    reclaimer = _reclaimer(spool)
    with before_event("open", lambda arguments: arguments[0] == "folder", exchange) as left:
        _whole_pass(reclaimer)
        assert left == [0]
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []
    assert (outside / "file").read_text() == "outside"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o711


def test_a_deep_tree_without_permissions_is_removed_with_few_descriptors(spool: Path) -> None:
    """Neither depth nor modes keep a folder; the open files do not grow with the depth."""
    with _stage(spool) as staged:
        folder = os.dup(staged.work)
        for _ in range(DEPTH):
            os.mkdir("d", dir_fd=folder)
            inner = os.open("d", os.O_RDONLY | os.O_DIRECTORY, dir_fd=folder)
            os.close(folder)
            folder = inner
        os.close(folder)
        closed = staged.path / JOB / "closed"
        (closed / "below").mkdir(parents=True)
        (closed / "below" / "file").write_text("x")
        (closed / "below").chmod(0)
        closed.chmod(0)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    present = max(int(name) for name in os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (present + 12, hard))
    try:
        _whole_pass(_reclaimer(spool))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert list(spool.iterdir()) == []


def test_the_work_is_cut_into_slices_and_continues_after_a_restart(spool: Path) -> None:
    """A slice of no length takes one step, and a new reclaimer finishes what one began."""
    staged = _stage(spool)
    for number in range(20):
        (staged.path / JOB / f"file-{number}").write_text("x")
    staged.close()

    first = _reclaimer(spool)
    assert first.rest(5.0) == 0.0
    counts: set[int] = set()
    while len(counts) < 10:
        first.advance(0.0)
        assert first.rest(5.0) == 0.0
        counts.add(sum(1 for _ in staged.path.rglob("file-*")))
    assert max(counts) - min(counts) == len(counts) - 1
    assert min(counts) > 0
    first.close()
    assert staged.path.exists()

    _whole_pass(_reclaimer(spool))
    assert list(spool.iterdir()) == []


def test_a_pass_is_followed_by_a_rest(spool: Path) -> None:
    """Between two passes the service waits for requests, and nothing is removed."""
    reclaimer = _reclaimer(spool, pause=3600.0)
    reclaimer.advance(time_limit(60.0))
    assert reclaimer.rest(5.0) == 5.0
    assert 3500.0 < reclaimer.rest(7200.0) <= 3600.0
    _stage(spool).close()
    reclaimer.advance(time_limit(60.0))
    assert (spool / JOB / FIRST).is_dir()
    reclaimer.close()


def test_a_pass_that_removes_nothing_is_followed_by_a_rest_for_all_its_slices(spool: Path) -> None:
    """The launcher does not look at a large spool all the time."""
    for number in range(10):
        _stage(spool, generation=f"{number:032x}").close()

    def running(_job_id: str, _generation: str) -> bool:
        """Say yes, and need at least ten milliseconds for it."""
        time.sleep(0.01)
        return True

    reclaimer = _reclaimer(spool, running=running)
    began = time.monotonic()
    slices = 0
    while reclaimer.rest(3600.0) == 0.0:
        reclaimer.advance(0.0)
        slices += 1
        assert slices < 100, "the reclaimer never rests"
    assert slices >= 10
    assert reclaimer.rest(3600.0) > 20 * 0.1 - (time.monotonic() - began)


def test_a_pass_that_removed_something_is_followed_by_the_plain_pause(spool: Path) -> None:
    """Jobs that leave files all the time fill the disk if the launcher rests for its work."""
    _stage(spool, generation=FIRST).close()
    _stage(spool, generation=SECOND).close()

    def running(_job_id: str, generation: str) -> bool:
        """Say yes for one of the two, and need more time than the pause."""
        time.sleep(0.05)
        return generation == SECOND

    reclaimer = _reclaimer(spool, running=running, pause=0.01)
    reclaimer.advance(time_limit(60.0))
    assert [path.name for path in (spool / JOB).iterdir()] == [SECOND]
    assert reclaimer.rest(3600.0) <= 0.01
    # The next pass finds nothing to remove, so the rest follows its work again.
    _whole_pass(reclaimer)
    assert reclaimer.rest(3600.0) > 0.01


def test_a_pass_that_could_not_remove_anything_is_followed_by_a_rest_for_its_work(
    spool: Path,
) -> None:
    """A folder that stays is no progress, so the launcher does not try it all the time."""
    _stage(spool).close()
    (spool / JOB).chmod(0o500)

    def running(_job_id: str, _generation: str) -> bool:
        """Say no, and need more time than the pause."""
        time.sleep(0.05)
        return False

    reclaimer = _reclaimer(spool, running=running, pause=0.01)
    reclaimer.advance(time_limit(60.0))
    rest = reclaimer.rest(3600.0)
    (spool / JOB).chmod(0o700)
    assert (spool / JOB / FIRST).is_dir()
    assert rest > 0.01


def test_the_rest_follows_the_work_of_one_pass_only(spool: Path) -> None:
    """A short pass behind a long one is followed by a short rest."""
    _stage(spool, generation=FIRST).close()
    _stage(spool, generation=SECOND).close()
    needed = 0.2

    def running(_job_id: str, generation: str) -> bool:
        """Say yes for one of the two, in the first pass after a while."""
        time.sleep(needed)
        return generation == SECOND

    reclaimer = _reclaimer(spool, running=running, pause=0.5)
    slices = 0
    while reclaimer.rest(3600.0) == 0.0:
        reclaimer.advance(0.0)
        slices += 1
        assert slices < 100, "the first pass does not end"
    assert not (spool / JOB / FIRST).exists()
    needed = 0.0
    time.sleep(reclaimer.rest(60.0))
    began = time.monotonic()
    reclaimer.advance(time_limit(60.0))
    assert reclaimer.rest(3600.0) <= max(0.5, 20 * (time.monotonic() - began))


def test_a_folder_that_cannot_be_removed_is_named_once(
    spool: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The next passes try it again without a word, and the other jobs are removed."""
    _stage(spool).close()
    _stage(spool, OTHER).close()
    (spool / JOB).chmod(0o500)
    reclaimer = _reclaimer(spool)
    _whole_pass(reclaimer)
    _whole_pass(reclaimer)
    assert [path.name for path in spool.iterdir()] == [JOB]
    assert [record.getMessage() for record in caplog.records] == [
        f"Studio could not remove {JOB}/{FIRST} from the compute spool: Permission denied"
    ]
    (spool / JOB).chmod(0o700)
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []
    assert len(caplog.records) == 1
    # A new reason after the removal is news.
    _stage(spool).close()
    (spool / JOB).chmod(0o500)
    _whole_pass(reclaimer)
    assert len(caplog.records) == 2
    (spool / JOB).chmod(0o700)


def test_a_folder_of_another_account_stays(spool: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The configured API identity decides whose folders are removed."""
    _stage(spool).close()
    _whole_pass(_reclaimer(spool, owner=os.getuid() + 1))
    assert (spool / JOB / FIRST).is_dir()
    assert [record.getMessage() for record in caplog.records] == [
        f"Studio could not remove {JOB} from the compute spool: it belongs to another account"
    ]


def test_a_spool_that_is_missing_is_named(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The service keeps running and names the reason once each time the spool is lost."""
    caplog.set_level(logging.WARNING)
    root = tmp_path / "spool"
    reclaimer = _reclaimer(root)
    for expected in (1, 2):
        _whole_pass(reclaimer)
        _whole_pass(reclaimer)
        assert [record.getMessage() for record in caplog.records] == [
            "Studio could not remove anything from the compute spool: No such file or directory"
        ] * expected
        root.mkdir()
        _whole_pass(reclaimer)
        root.rmdir()


@pytest.mark.parametrize("change", ["removed", "added"])
def test_a_change_from_outside_leaves_the_rest_for_the_next_pass(
    spool: Path, caplog: pytest.LogCaptureFixture, change: str
) -> None:
    """A worker of another job may remove or add an entry at any moment."""
    staged = _stage(spool)
    target = staged.path / "tmp" / "entry"
    target.write_text("x")
    staged.close()
    reclaimer = _reclaimer(spool)

    def interfere() -> None:
        """Change the folder just before the reclaimer's own step."""
        if change == "removed":
            target.unlink()
        else:
            (staged.path / "tmp" / "late").write_text("x")

    event = "os.remove" if change == "removed" else "os.rmdir"
    name = "entry" if change == "removed" else "tmp"
    with before_event(event, lambda arguments: arguments[0] == name, interfere) as left:
        _whole_pass(reclaimer)
        assert left == [0]
    assert staged.path.exists()
    _whole_pass(reclaimer)
    assert list(spool.iterdir()) == []
    assert caplog.records == []
