# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording upload custody refusals

"""Drive the recording staging authority through every refusal it owns.

The authority is used directly, as both storage modes use it, on real files.
Failed writes are real ``RLIMIT_FSIZE`` refusals in a child process: a chunk cut
short and refused on retry is truncated back to its acknowledged length, and
when another opener has emptied the file the restoring ``ftruncate`` is refused
too and the upload is dropped.

Not reached, by design: the guard against a write that stores nothing. The
staging file is a regular file opened without a buffer; its writes return a
positive count or raise, never 0 or ``None``, and no stand-in replaces it here.

That guard keeps an owner-licensed pragma. A test here holds its invariant on the
staging file itself: a blocking regular file whose writes report their full length.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import pytest

from sc_neurocore.studio.platform.recording_limits import RECORDING_CHUNK_BYTES, RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import (
    RecordingConflict,
    RecordingDeclaration,
    RecordingQuota,
)
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTOR = "alice"
DATA = bytes(range(256)) * 16


def _declaration(data: bytes = DATA) -> RecordingDeclaration:
    """Declare ``data`` as a NumPy recording with its exact length and digest."""
    return RecordingDeclaration("npy", len(data), hashlib.sha256(data).hexdigest())


def _sealed(uploads: RecordingUploads, data: bytes = DATA) -> str:
    """Stage, write and seal ``data``; return its upload ID."""
    upload_id = uploads.open(ACTOR, _declaration(data)).upload_id
    uploads.append(ACTOR, upload_id, 0, data)
    assert uploads.seal(ACTOR, upload_id).sealed
    return upload_id


@pytest.fixture
def uploads(tmp_path: Path) -> Iterator[RecordingUploads]:
    """Give each case its own authority with an always-pending job lookup."""
    authority = RecordingUploads(tmp_path, RecordingLimits(), is_pending_job=lambda _job: True)
    try:
        yield authority
    finally:
        authority.close()


def test_declarations_refuse_unknown_kinds_lengths_and_digests() -> None:
    """A declaration checks its kind, a positive integer size and a lowercase digest."""
    digest = hashlib.sha256(DATA).hexdigest()
    # Declarations arrive as untyped request fields, so each case is built from one.
    fields: dict[str, Any] = {"kind": "mp3", "size": len(DATA), "sha256": digest}
    with pytest.raises(ValueError, match="unsupported recording kind"):
        RecordingDeclaration(**fields)
    for size in (0, -1, True, 4.0):
        fields = {"kind": "npy", "size": size, "sha256": digest}
        with pytest.raises(ValueError, match="positive integer"):
            RecordingDeclaration(**fields)
    for bad in (digest.upper(), digest[:-1], digest + "0", "g" * 64):
        with pytest.raises(ValueError, match="lowercase hexadecimal"):
            RecordingDeclaration("npy", len(DATA), bad)


def test_a_closed_authority_refuses_new_and_existing_uploads(tmp_path: Path) -> None:
    """After close no upload opens and no earlier upload ID resolves."""
    authority = RecordingUploads(tmp_path, RecordingLimits())
    upload_id = authority.open(ACTOR, _declaration()).upload_id
    authority.close()
    with pytest.raises(RuntimeError, match="recording authority is closed"):
        authority.open(ACTOR, _declaration())
    with pytest.raises(KeyError, match="recording upload not found"):
        authority.append(ACTOR, upload_id, 0, DATA)


@pytest.mark.parametrize("shutdown", [False, True], ids=["expiry", "close-during-expiry"])
def test_expiry_preserves_an_active_reader_and_releases_its_file(
    tmp_path: Path, shutdown: bool
) -> None:
    """An expired borrow survives until release and a late timer honours shutdown."""
    entered = threading.Event()
    resume = threading.Event()
    timers: list[threading.Thread] = []
    lookups: list[str] = []
    pending = {"training"}
    previous = threading.getprofile()

    def is_pending(job_id: str) -> bool:
        """Record whether expiry consulted the queue after shutdown."""
        lookups.append(job_id)
        return job_id in pending

    authority = RecordingUploads(
        tmp_path, RecordingLimits(ttl_seconds=1), is_pending_job=is_pending
    )

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Pause the actual timer after cancellation has ceased to prevent dispatch."""
        if previous is not None:
            previous(frame, event, arg)
        if (
            event == "call"
            and frame.f_code.co_name == "_timer_expire"
            and frame.f_locals.get("self") is authority
        ):
            sys.setprofile(previous)
            timers.append(threading.current_thread())
            entered.set()
            assert resume.wait(time_limit(300)), "Reader did not resume expiry"

    threading.setprofile(observe)
    try:
        upload_id = _sealed(authority)
        with authority.borrow_seed(ACTOR, upload_id, _declaration()) as seed:
            descriptor = seed.stream.fileno()
            assert stat.S_ISREG(os.fstat(descriptor).st_mode)
            # Windows exposes blocking mode only for pipes.
            if os.name == "posix":
                assert os.get_blocking(descriptor)
            if shutdown:
                authority.pin(ACTOR, upload_id, "training")
            assert entered.wait(time_limit(300)), "Upload timer did not fire"
            if shutdown:
                authority.close()
            resume.set()
            (timer,) = timers
            timer.join(timeout=time_limit(300))
            assert not timer.is_alive()
            assert lookups == []
            with pytest.raises(KeyError, match="recording upload not found"):
                authority.seal(ACTOR, upload_id)
            assert seed.stream.read() == DATA
        assert seed.stream.closed
        if not shutdown:
            replacement = _sealed(authority)
            assert replacement != upload_id
    finally:
        threading.setprofile(previous)
        resume.set()
        authority.close()
        for timer in timers:
            timer.join(timeout=time_limit(300))


def test_the_staging_file_is_a_blocking_regular_file_that_stores_each_write(
    uploads: RecordingUploads,
) -> None:
    """Write to the staging file of a borrowed upload and have each write stored whole.

    The upload's write-progress guard keeps an owner-licensed pragma under the named
    invariant that its blocking local staging file accepts at least one byte of a
    non-empty write or raises. Check the blocking flag on POSIX. Windows exposes
    that flag only for pipes. On both systems, read the bytes back from the same
    regular file after writes ranging from one byte to a full recording chunk.
    """
    upload_id = _sealed(uploads)
    with uploads.borrow_seed(ACTOR, upload_id, _declaration()) as seed:
        descriptor = seed.stream.fileno()
        assert stat.S_ISREG(os.fstat(descriptor).st_mode)
        if os.name == "posix":
            assert os.get_blocking(descriptor)
        chunks = (b"\xff", b"\x81" * 4097, b"\xa5" * RECORDING_CHUNK_BYTES)
        for chunk in chunks:
            assert seed.stream.write(memoryview(chunk)) == len(chunk)
        seed.stream.seek(0)
        assert seed.stream.read() == b"".join(chunks)


def test_an_upload_needs_an_actor(uploads: RecordingUploads) -> None:
    """An empty actor cannot reserve a staging file."""
    with pytest.raises(ValueError, match="recording actor is required"):
        uploads.open("", _declaration())


@pytest.mark.parametrize("offset", [-1, True, 1.0, "0"])
def test_a_chunk_offset_must_be_a_nonnegative_integer(
    uploads: RecordingUploads, offset: Any
) -> None:
    """Negative, boolean, float and text offsets are refused before any lookup."""
    upload_id = uploads.open(ACTOR, _declaration()).upload_id
    with pytest.raises(ValueError, match="nonnegative integer"):
        uploads.append(ACTOR, upload_id, offset, DATA[:16])
    assert uploads.append(ACTOR, upload_id, 0, DATA[:16]).offset == 16


@pytest.mark.parametrize("size", [0, RECORDING_CHUNK_BYTES + 1])
def test_a_chunk_must_fit_its_byte_bounds(tmp_path: Path, size: int) -> None:
    """An empty chunk and one byte above the chunk ceiling are both refused."""
    data = bytes(RECORDING_CHUNK_BYTES + 1)
    authority = RecordingUploads(tmp_path, RecordingLimits())
    try:
        upload_id = authority.open(ACTOR, _declaration(data)).upload_id
        with pytest.raises(RecordingQuota, match="byte bounds"):
            authority.append(ACTOR, upload_id, 0, data[:size])
        assert authority.append(ACTOR, upload_id, 0, data[:RECORDING_CHUNK_BYTES]).offset == (
            RECORDING_CHUNK_BYTES
        )
    finally:
        authority.close()


def test_discard_releases_the_upload_and_its_reservation(tmp_path: Path) -> None:
    """A discarded upload is gone and its slot can be reserved again."""
    authority = RecordingUploads(tmp_path, RecordingLimits(actor_uploads=1, total_uploads=1))
    try:
        upload_id = authority.open(ACTOR, _declaration()).upload_id
        with pytest.raises(RecordingQuota):
            authority.open(ACTOR, _declaration())
        authority.discard(ACTOR, upload_id)
        with pytest.raises(KeyError, match="recording upload not found"):
            authority.append(ACTOR, upload_id, 0, DATA)
        assert not authority.open(ACTOR, _declaration()).sealed
    finally:
        authority.close()


def test_a_borrowed_upload_refuses_chunks_and_discard_until_returned(
    uploads: RecordingUploads,
) -> None:
    """While admission holds the bytes, nothing may change or release them."""
    upload_id = _sealed(uploads)
    with uploads.borrow_seed(ACTOR, upload_id, _declaration()) as seed:
        with pytest.raises(RecordingConflict, match="in use"):
            uploads.append(ACTOR, upload_id, 0, DATA[:16])
        with pytest.raises(RecordingConflict, match="in use"):
            uploads.discard(ACTOR, upload_id)
        with pytest.raises(RecordingConflict, match="available sealed upload"), ExitStack() as more:
            more.enter_context(uploads.borrow_seed(ACTOR, upload_id, _declaration()))
        # Expiry, run by the next open, leaves a borrowed upload alone.
        uploads.open(ACTOR, _declaration())
        assert seed.stream.read() == DATA
    uploads.discard(ACTOR, upload_id)


def test_close_waits_for_an_active_borrow_to_release_its_file(tmp_path: Path) -> None:
    """Close keeps a borrowed file open; the borrow's end then removes it."""
    authority = RecordingUploads(tmp_path, RecordingLimits())
    upload_id = _sealed(authority)
    with authority.borrow_seed(ACTOR, upload_id, _declaration()) as seed:
        authority.close()
        assert seed.stream.read() == DATA
    assert seed.stream.closed


def test_a_pin_needs_a_pending_job_lookup_a_borrow_and_one_upload_per_job(
    tmp_path: Path, uploads: RecordingUploads
) -> None:
    """Pins are refused without the isolated job lookup, without a borrow or across uploads."""
    (tmp_path / "embedded-free").mkdir()
    embedded = RecordingUploads(tmp_path / "embedded-free", RecordingLimits())
    try:
        upload_id = _sealed(embedded)
        with (
            embedded.borrow_seed(ACTOR, upload_id, _declaration()),
            pytest.raises(RecordingConflict, match="does not match its admission"),
        ):
            embedded.pin(ACTOR, upload_id, "job-1")
    finally:
        embedded.close()

    first = _sealed(uploads)
    second = _sealed(uploads)
    with pytest.raises(RecordingConflict, match="does not match its admission"):
        uploads.pin(ACTOR, first, "job-1")
    with uploads.borrow_seed(ACTOR, first, _declaration()):
        uploads.pin(ACTOR, first, "job-1")
        uploads.pin(ACTOR, first, "job-1")
    with (
        uploads.borrow_seed(ACTOR, second, _declaration()),
        pytest.raises(RecordingConflict, match="does not match its admission"),
    ):
        uploads.pin(ACTOR, second, "job-1")


def test_a_job_seed_is_lent_only_to_its_pinned_job(uploads: RecordingUploads) -> None:
    """An unknown job and a job pinned to another upload get no seed."""
    first = _sealed(uploads)
    second = _sealed(uploads)
    with uploads.borrow_seed(ACTOR, first, _declaration()):
        uploads.pin(ACTOR, first, "job-1")
    with pytest.raises(KeyError, match="recording job seed not found"), ExitStack() as stack:
        stack.enter_context(uploads.borrow_job_seed(ACTOR, "job-unknown", _declaration()))
    with pytest.raises(KeyError, match="recording job seed not found"), ExitStack() as stack:
        stack.enter_context(uploads.borrow_seed(ACTOR, second, _declaration(), pinned_job="job-1"))
    with uploads.borrow_job_seed(ACTOR, "job-1", _declaration()) as seed:
        assert seed.stream.read() == DATA


def test_unpinning_releases_only_the_hidden_upload_of_that_job(uploads: RecordingUploads) -> None:
    """A discarded but pinned upload lives until its job unpins it; other pins stay."""
    first = _sealed(uploads)
    second = _sealed(uploads)
    for job_id, upload_id in (("job-1", first), ("job-2", second)):
        with uploads.borrow_seed(ACTOR, upload_id, _declaration()):
            uploads.pin(ACTOR, upload_id, job_id)
        uploads.discard(ACTOR, upload_id)
    uploads.unpin("job-unknown")
    uploads.unpin("job-1")
    with pytest.raises(KeyError, match="recording job seed not found"), ExitStack() as stack:
        stack.enter_context(uploads.borrow_job_seed(ACTOR, "job-1", _declaration()))
    with uploads.borrow_job_seed(ACTOR, "job-2", _declaration()) as seed:
        assert seed.stream.read() == DATA


_FILE_SIZE_CHILD = """
import hashlib, os, resource, signal, sys
from pathlib import Path
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import RecordingDeclaration
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
chunk = 32 * 1024
data = bytes(range(256)) * (3 * chunk // 256)
declaration = RecordingDeclaration("npy", len(data), hashlib.sha256(data).hexdigest())
directory = Path(sys.argv[1])
uploads = RecordingUploads(directory, RecordingLimits())
upload_id = uploads.open("alice", declaration).upload_id
uploads.append("alice", upload_id, 0, data[:chunk])
resource.setrlimit(resource.RLIMIT_FSIZE, (chunk + chunk // 2, hard))
try:
    uploads.append("alice", upload_id, chunk, data[chunk : 2 * chunk])
except OSError as error:
    print("refused", error.errno)
resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
staging = []
for fd in os.listdir("/proc/self/fd"):
    try:
        if os.readlink(f"/proc/self/fd/{fd}").startswith(str(directory) + "/"):
            staging.append(os.fstat(int(fd)).st_size)
    except FileNotFoundError:
        pass  # the descriptor that listed the directory is already closed
print("length", *staging)
print("kept", uploads.append("alice", upload_id, 0, data[:chunk]).offset)
uploads.append("alice", upload_id, chunk, data[chunk : 2 * chunk])
uploads.append("alice", upload_id, 2 * chunk, data[2 * chunk :])
print("sealed", uploads.seal("alice", upload_id).sealed)
uploads.close()
"""


_UNRESTORABLE_CHILD = """
import hashlib, os, resource, signal, sys
from pathlib import Path
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import RecordingDeclaration
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
chunk = 32 * 1024
data = bytes(range(256)) * (3 * chunk // 256)
declaration = RecordingDeclaration("npy", len(data), hashlib.sha256(data).hexdigest())
directory = Path(sys.argv[1])
uploads = RecordingUploads(directory, RecordingLimits())
upload_id = uploads.open("alice", declaration).upload_id
uploads.append("alice", upload_id, 0, data[:chunk])
staging = [
    fd for fd in os.listdir("/proc/self/fd")
    if os.path.exists(f"/proc/self/fd/{fd}")
    and os.readlink(f"/proc/self/fd/{fd}").startswith(str(directory) + "/")
]
# Another opener of the same identity empties the staged file behind the authority.
os.truncate(f"/proc/self/fd/{staging[0]}", 0)
resource.setrlimit(resource.RLIMIT_FSIZE, (chunk // 2, hard))
try:
    uploads.append("alice", upload_id, chunk, data[chunk : 2 * chunk])
except OSError as error:
    print("refused", error.errno)
resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
try:
    uploads.append("alice", upload_id, chunk, data[chunk : 2 * chunk])
except KeyError as gone:
    print("dropped", gone.args[0])
print("staging", sum(
    1 for fd in os.listdir("/proc/self/fd")
    if os.path.exists(f"/proc/self/fd/{fd}")
    and os.readlink(f"/proc/self/fd/{fd}").startswith(str(directory) + "/")
))
uploads.close()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_FSIZE semantics are Linux semantics")
def test_an_upload_whose_file_cannot_be_restored_is_dropped(tmp_path: Path) -> None:
    """When the acknowledged length cannot be restored, the upload and its file are released.

    Another opener empties the staging file; under a lowered file-size limit the
    next chunk's write is refused with ``EFBIG``, and restoring the acknowledged
    length would grow the file past the limit, so ``ftruncate`` is refused too.
    The authority then drops the upload rather than keep a file of the wrong
    length.
    """
    child = subprocess.run(
        [sys.executable, "-c", _UNRESTORABLE_CHILD, str(tmp_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        timeout=time_limit(1800),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.split("\n")[:3] == [
        "refused 27",
        "dropped recording upload not found",
        "staging 0",
    ]


@pytest.mark.skipif(
    sys.platform != "linux", reason="RLIMIT_FSIZE partial writes are Linux semantics"
)
def test_a_file_size_refusal_restores_the_acknowledged_length(tmp_path: Path) -> None:
    """A chunk cut short by the file-size limit leaves the upload exactly as acknowledged.

    The first write crosses the limit and stores half the chunk, the retry of the
    rest is refused with ``EFBIG``, and the staging file is truncated back. Once
    the limit is lifted the same chunk is accepted and the digest still matches.
    """
    child = subprocess.run(
        [sys.executable, "-c", _FILE_SIZE_CHILD, str(tmp_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        timeout=time_limit(1800),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.split("\n")[:4] == [
        "refused 27",
        "length 32768",
        "kept 32768",
        "sealed True",
    ]
