# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Storage seed receipt and staging refusals

"""Drive the storage seed receipt and worker seed staging through their refusals.

Seed bytes cross two writes: the storage service receives them from the API into
private unlinked files, and the spool stager copies a received file into the
worker's seed directory. Every case runs the product on real sockets, real
directories and real files. The one race, a staging file widened between its
creation and its privacy check, is made by a real ``chmod`` while a child holds
the receipt's own ``fstat`` with seccomp user notification.

Not reached, by design: the guards against a write that stores nothing. A
buffered write on a regular file returns its full length or raises, and
``os.write`` on a regular file never returns 0 for a non-empty buffer; no
real file produces either, and no stand-in replaces one here.

Both guards keep owner-licensed pragmas, and a test here holds the receipt's
invariant: its staging file is a buffered binary stream that stores every frame
whole.
"""

from __future__ import annotations

import gc
import hashlib
import io
import os
import socket
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio.platform import storage_spool_staging as spool_staging
from sc_neurocore.studio.platform.storage_seed_files import (
    ReceivedStorageSeedFile,
    receive_storage_seed_files,
)
from sc_neurocore.studio.platform.storage_spool_staging import stage_generation
from sc_neurocore.studio.platform.storage_transport import write_frame
from tests.studio_seccomp_support import SECCOMP_AVAILABLE, run_child
from tests.test_studio_storage_spool_staging import _descriptor
from tools.host_limits import time_limit

needs_seccomp = pytest.mark.skipif(
    not SECCOMP_AVAILABLE, reason="held system calls need Linux x86_64"
)


def _open_descriptors() -> int:
    """Count this process's open file descriptors.

    A test collects garbage before its first count, or files that earlier tests left
    in reference cycles close while it runs.
    """
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture
def authority(tmp_path: Path) -> Iterator[int]:
    """Hold a private service-owned directory as the storage authority."""
    directory = tmp_path / "authority"
    directory.mkdir(mode=0o700)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _receive(channel: socket.socket, manifest: object, **changes: Any) -> Any:
    """Receive seeds with small bounds; ``changes`` replace single arguments."""
    arguments: dict[str, Any] = {
        "manifest": manifest,
        "expected_api_uid": os.getuid(),
        "frame_max_bytes": 4,
        "max_seed_bytes": 8,
        "max_seed_entries": 2,
        "max_manifest_bytes": 32,
        "deadline": time.monotonic() + time_limit(300),
    }
    arguments.update(changes)
    return receive_storage_seed_files(channel, **arguments)


@pytest.mark.parametrize(
    ("argument", "value", "reason"),
    [
        ("expected_api_uid", -1, "invalid storage API UID"),
        ("expected_api_uid", 0xFFFFFFFF, "invalid storage API UID"),
        ("expected_api_uid", True, "invalid storage API UID"),
        ("expected_api_uid", "0", "invalid storage API UID"),
        ("authority_dirfd", -1, "invalid storage authority directory"),
        ("authority_dirfd", True, "invalid storage authority directory"),
        ("manifest", [("input", 1)], "invalid storage seed manifest"),
    ],
)
def test_receipt_refuses_invalid_identities_directories_and_manifests(
    authority: int, argument: str, value: object, reason: str
) -> None:
    """A malformed caller argument is refused before any byte is read."""
    reader, writer = socket.socketpair()
    with reader, writer:
        changes = {"authority_dirfd": authority, argument: value}
        manifest = changes.pop("manifest", {"input": 1})
        with pytest.raises(ValueError, match=reason):
            _receive(reader, manifest, **changes)


def test_receipt_stages_every_frame_whole_through_a_buffered_binary_stream(
    authority: int,
) -> None:
    """Stage a seed sent in several frames through a buffered binary file that stores each whole.

    The receipt's write-progress guard keeps an owner-licensed pragma under the named
    invariant that its staging file is an ``io.BufferedIOBase`` on a regular file, whose
    write stores every byte or raises. A seed of eight bytes in frames of at most three
    lands byte for byte, in a stream of that kind backed by a regular file. Writes to that
    same stream then report their full length, from one byte to a mebibyte, on both sides
    of the stream's own buffer size.
    """
    reader, writer = socket.socketpair()
    with reader, writer:
        deadline = time.monotonic() + time_limit(300)
        for chunk in (b"abc", b"def", b"gh"):
            write_frame(writer, chunk, max_bytes=3, deadline=deadline)
        with _receive(
            reader,
            {"input": 8},
            authority_dirfd=authority,
            frame_max_bytes=3,
            deadline=deadline,
        ) as received:
            (seed,) = received.files
            assert isinstance(seed.stream, io.BufferedIOBase)
            assert stat.S_ISREG(os.fstat(seed.stream.fileno()).st_mode)
            assert seed.stream.read() == b"abcdefgh"
            assert seed.sha256 == hashlib.sha256(b"abcdefgh").hexdigest()
            for length in (1, io.DEFAULT_BUFFER_SIZE, io.DEFAULT_BUFFER_SIZE + 1, 1 << 20):
                assert seed.stream.write(memoryview(bytes(length))) == length


_PRIVACY_CHILD = """
import os, socket, stat, sys, time
from pathlib import Path
from sc_neurocore.studio.platform.storage_seed_files import receive_storage_seed_files
from sc_neurocore.studio.platform.storage_transport import write_frame
from tests.studio_syscall_support import finish, hold_system_calls
from tools.host_limits import time_limit

authority = Path(sys.argv[1]) / "authority"
authority.mkdir(mode=0o700)
directory = os.open(authority, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
loosened = []

def decide(call):
    if call.name == "fstat":
        descriptor = call.arguments[0] & 0xFFFFFFFF
    elif call.name == "newfstatat" and call.text(1) == "":
        descriptor = call.arguments[0] & 0xFFFFFFFF
    else:
        return None
    target = os.readlink(f"/proc/self/fd/{descriptor}")
    if not loosened and target.startswith(str(authority) + "/") and target.endswith(" (deleted)"):
        # Another process of the service identity widens the staging file's mode.
        os.chmod(f"/proc/self/fd/{descriptor}", 0o644)
        loosened.append(target)
    return None

hold_system_calls(["fstat", "newfstatat"], decide)
reader, writer = socket.socketpair()
write_frame(writer, b"abc", max_bytes=4, deadline=time.monotonic() + time_limit(300))
before = len(os.listdir("/proc/self/fd"))
out = {}
try:
    receive_storage_seed_files(
        reader, manifest={"input": 3}, expected_api_uid=os.getuid(), authority_dirfd=directory,
        frame_max_bytes=4, max_seed_bytes=8, max_seed_entries=2, max_manifest_bytes=32,
        deadline=time.monotonic() + time_limit(300),
    )
except PermissionError as refused:
    out["refused"] = str(refused)
out["loosened"] = bool(loosened)
out["channel_closed"] = reader.fileno() == -1
out["descriptors_released"] = len(os.listdir("/proc/self/fd")) <= before - 1
out["authority_empty"] = os.listdir(authority) == []
finish(out)
"""


@needs_seccomp
def test_receipt_refuses_a_staging_file_whose_mode_another_process_widened(tmp_path: Path) -> None:
    """A staging file made readable by others between its creation and its check is refused.

    While the receipt's own ``fstat`` of the new staging file is held, a real
    ``chmod`` through ``/proc/self/fd`` widens it to 0644, as any process of the
    service identity could. The receipt refuses, closes the file and the
    channel, and leaves nothing in the authority.
    """
    result = run_child(_PRIVACY_CHILD, arguments=(str(tmp_path),))
    assert result == {
        "refused": "storage seed staging file is not private",
        "loosened": True,
        "channel_closed": True,
        "descriptors_released": True,
        "authority_empty": True,
    }


def test_a_failed_later_seed_closes_every_earlier_staged_file(authority: int) -> None:
    """When the second seed's transfer breaks, the first seed's file is closed too.

    The check runs while ``pytest.raises`` still holds the traceback, and with it
    the receiving frame and its list of staged files: a file the receipt left
    open would still hold its descriptor here.
    """
    gc.collect()
    before = _open_descriptors()
    reader, writer = socket.socketpair()
    with reader:
        deadline = time.monotonic() + time_limit(300)
        write_frame(writer, b"ab", max_bytes=4, deadline=deadline)
        write_frame(writer, b"x", max_bytes=4, deadline=deadline)
        writer.close()
        with pytest.raises(EOFError) as broken:
            _receive(reader, {"a": 2, "b": 3}, authority_dirfd=authority)
        assert broken.tb is not None
        assert reader.fileno() == -1
        assert _open_descriptors() == before


def _received(name: str, content: bytes, *, size: int | None = None) -> ReceivedStorageSeedFile:
    """Describe received bytes, optionally declaring another size."""
    return ReceivedStorageSeedFile(
        name=name,
        stream=io.BytesIO(content),
        size=len(content) if size is None else size,
        sha256=hashlib.sha256(content).hexdigest(),
    )


def test_staging_copies_a_received_recording_byte_for_byte(tmp_path: Path) -> None:
    """A received file larger than one copy block lands whole, with the seed file mode and group."""
    spool = tmp_path / "spool"
    spool.mkdir()
    content = bytes(range(256)) * 1100
    seed = _received("recording.npy", content)
    descriptor = _descriptor()
    with stage_generation(
        spool,
        descriptor,
        payload=b"{}",
        seeds={"inputs/recording.npy": seed},
        group=os.getegid(),
    ) as staged:
        copied = staged.path / descriptor.job_id / ".studio_seed" / "inputs" / "recording.npy"
        assert copied.read_bytes() == content
        metadata = copied.stat()
        assert (metadata.st_gid, metadata.st_mode & 0o777) == (
            os.getegid(),
            spool_staging.FILE_MODE,
        )


@pytest.mark.parametrize(
    ("key", "seed", "reason"),
    [
        ("recording.npy", _received("recording.wav", b"abc"), "name is inconsistent"),
        ("recording.npy", _received("recording.npy", b"abcd", size=3), "exceeds its declaration"),
        ("recording.npy", _received("recording.npy", b"ab", size=3), "is incomplete"),
    ],
    ids=["renamed", "longer", "shorter"],
)
def test_staging_refuses_a_recording_seed_unlike_its_declaration(
    tmp_path: Path, key: str, seed: ReceivedStorageSeedFile, reason: str
) -> None:
    """A received file is copied only under its own name and at its declared length."""
    spool = tmp_path / "spool"
    spool.mkdir()
    gc.collect()
    before = _open_descriptors()
    with pytest.raises(ValueError, match=reason):
        stage_generation(spool, _descriptor(), payload=b"{}", seeds={key: seed}, group=os.getegid())
    assert _open_descriptors() == before
