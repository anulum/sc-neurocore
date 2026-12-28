# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — storage peer boundary tests

"""Real Linux peer identity and framed transfer, not OS-isolation qualification."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import errno
import os
import socket
import subprocess
import sys
import tempfile
import time

import pytest

from sc_neurocore.studio.platform.storage_peer import (
    read_verified_frame,
    require_storage_peer,
    require_storage_supervisor_identity,
    write_verified_frame,
)
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from tests.studio_storage_launcher_support import short_root
from tools.host_limits import time_limit


@contextmanager
def peer_endpoint() -> Iterator[str]:
    """Reserve a private socket name that fits even when the test checkout is deep.

    Yields
    ------
    str
        Absolute path to the endpoint in a directory owned by this test.
    """
    prefix = "scpeer-"
    suffix = "/peer.sock"
    root = short_root(
        base_name=f"/{prefix}" + "0" * 8,
        longest_suffix=suffix,
        purpose="the storage peer socket",
    )
    with tempfile.TemporaryDirectory(prefix=prefix, dir=root) as directory:
        yield directory + suffix


def test_socketpair_reports_creation_identity_without_timeout_change() -> None:
    """Kernel credentials describe this socketpair's actual creating process."""
    left, right = socket.socketpair()
    with left, right:
        left.settimeout(time_limit(0.3))
        original = left.gettimeout()
        assert original is not None and original >= 0.3
        peer = require_storage_peer(left, expected_uid=os.getuid())
        assert (peer.pid, peer.uid, peer.gid) == (os.getpid(), os.getuid(), os.getgid())
        assert left.gettimeout() == original
        with pytest.raises(FrozenInstanceError):
            peer.__setattr__("uid", os.getuid() + 1)


def test_pidfd_binds_live_connected_peer_generation() -> None:
    """A real pidfd and proc start token identify this socket's creator."""
    left, right = socket.socketpair()
    with left, right:
        identity = require_storage_supervisor_identity(left, expected_uid=os.getuid())
        assert identity == supervisor_identity()
        assert left.fileno() >= 0


def test_pidfd_refuses_untrusted_uid_before_generation_read() -> None:
    """A wrong configured UID closes the connection before lease identity use."""
    left, right = socket.socketpair()
    with left, right:
        with pytest.raises(PermissionError):
            require_storage_supervisor_identity(left, expected_uid=os.getuid() + 1)
        assert left.fileno() == -1


@pytest.mark.parametrize("sending", [False, True])
def test_denied_peer_cannot_transfer_frame(sending: bool) -> None:
    """UID denial precedes malformed input parsing and outbound header emission."""
    left, right = socket.socketpair()
    with left, right:
        if not sending:
            right.sendall(b"\xff\xff\xff\xff")
        with pytest.raises(PermissionError):
            if sending:
                write_verified_frame(
                    left,
                    b"secret",
                    expected_uid=os.getuid() + 1,
                    max_bytes=8,
                    deadline=time.monotonic() + time_limit(1),
                )
            else:
                read_verified_frame(
                    left,
                    expected_uid=os.getuid() + 1,
                    max_bytes=8,
                    deadline=time.monotonic() + time_limit(1),
                )
        assert left.fileno() == -1
        if sending:
            assert right.recv(1) == b""


@pytest.mark.parametrize("uid", [-1, True, 0xFFFFFFFF, 2**40])
def test_bad_configuration_preserves_socket(uid: int) -> None:
    """Invalid configured UIDs do not close or consume the connection."""
    left, right = socket.socketpair()
    with left, right:
        right.sendall(b"a")
        with pytest.raises(ValueError, match="expected_uid"):
            require_storage_peer(left, expected_uid=uid)
        assert left.recv(1) == b"a"


@pytest.mark.parametrize(
    "family,kind",
    [
        (socket.AF_INET, socket.SOCK_STREAM),
        (socket.AF_UNIX, socket.SOCK_DGRAM),
        (socket.AF_UNIX, socket.SOCK_STREAM),
    ],
)
def test_unsupported_or_unconnected_socket_refuses(family: int, kind: int) -> None:
    """TCP, datagram and unconnected Unix sockets never supply accepted identity."""
    with socket.socket(family, kind) as channel:
        with pytest.raises(PermissionError):
            require_storage_peer(channel, expected_uid=os.getuid())
        assert channel.fileno() == -1


def test_child_connect_identity_and_bidirectional_verified_frames() -> None:
    """A child connects after launch and both peers verify UID before byte transfer."""
    child_code = """
import socket, sys, time
from tools.host_limits import time_limit
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
    channel.settimeout(time_limit(5))
    channel.connect(sys.argv[1])
    deadline = time.monotonic() + time_limit(5)
    data = read_verified_frame(channel, expected_uid=int(sys.argv[2]), max_bytes=64, deadline=deadline)
    write_verified_frame(channel, data[::-1], expected_uid=int(sys.argv[2]), max_bytes=64, deadline=deadline)
"""
    with peer_endpoint() as endpoint, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(endpoint)
        listener.listen(1)
        listener.settimeout(time_limit(10))
        child = subprocess.Popen(
            [sys.executable, "-c", child_code, endpoint, str(os.getuid())],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            channel, _ = listener.accept()
            with channel:
                peer = require_storage_peer(channel, expected_uid=os.getuid())
                assert peer.pid == child.pid
                assert peer.pid != os.getpid()
                assert require_storage_supervisor_identity(
                    channel, expected_uid=os.getuid()
                ) == supervisor_identity(child.pid)
                deadline = time.monotonic() + time_limit(5)
                write_verified_frame(
                    channel,
                    b"actual-peer",
                    expected_uid=os.getuid(),
                    max_bytes=64,
                    deadline=deadline,
                )
                assert (
                    read_verified_frame(
                        channel, expected_uid=os.getuid(), max_bytes=64, deadline=deadline
                    )
                    == b"reep-lautca"
                )
            stdout, stderr = child.communicate(timeout=time_limit(10))
            assert child.returncode == 0, stderr
            assert stdout == ""
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=time_limit(10))


def test_pidfd_refuses_peer_that_exited_after_connect() -> None:
    """A connection left behind by a dead API process cannot admit a job."""
    child_code = (
        "import socket,sys\nwith socket.socket(socket.AF_UNIX) as s: s.connect(sys.argv[1])\n"
    )
    with peer_endpoint() as endpoint, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(endpoint)
        listener.listen(1)
        listener.settimeout(time_limit(5))
        child = subprocess.Popen(
            [sys.executable, "-c", child_code, endpoint],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            channel, _ = listener.accept()
            with channel:
                _, stderr = child.communicate(timeout=time_limit(5))
                assert child.returncode == 0, stderr
                with pytest.raises(PermissionError):
                    require_storage_supervisor_identity(channel, expected_uid=os.getuid())
                assert channel.fileno() == -1
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=time_limit(5))


#: Verify a real peer process that ends at one chosen moment of its verification.
#:
#: The peer is a process of its own, connected over a Unix socket. An audit hook only observes
#: the interpreter's own ``open`` events: when the verification is about to open the named
#: process file, the peer is killed, and either left unreaped or reaped, before the file opens.
#: Without a file name the peer ends before its verification starts.
_PEER_ENDS_DURING_VERIFICATION = """
import os, socket, subprocess, sys
from tools.host_limits import time_limit
from sc_neurocore.studio.platform.storage_peer import require_storage_supervisor_identity

moment, reaped = sys.argv[1], sys.argv[2] == "reaped"
connect = (
    "import socket,sys\\nwith socket.socket(socket.AF_UNIX) as s:\\n"
    "    s.connect(bytes.fromhex(sys.argv[1])); sys.stdin.read()"
)
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
    listener.bind("")
    listener.listen(1)
    listener.settimeout(time_limit(30))
    peer = subprocess.Popen(
        [sys.executable, "-c", connect, listener.getsockname().hex()], stdin=subprocess.PIPE
    )
    channel, _ = listener.accept()
    ended = []

    def end_peer():
        ended.append(peer.pid)
        peer.kill()
        os.waitid(os.P_PID, peer.pid, os.WEXITED | os.WNOWAIT)
        if reaped:
            peer.wait()

    def observe(event, arguments):
        if event == "open" and not ended and str(arguments[0]).startswith(moment):
            end_peer()

    descriptors = len(os.listdir("/proc/self/fd"))
    if moment:
        moment = moment.format(peer=peer.pid)
        sys.addaudithook(observe)
    else:
        end_peer()
    try:
        require_storage_supervisor_identity(channel, expected_uid=os.getuid())
    except PermissionError as refusal:
        closed = descriptors - len(os.listdir("/proc/self/fd"))
        print(refusal, refusal.__cause__, channel.fileno(), len(ended), closed, sep="|")
    peer.wait()
    peer.stdin.close()
"""


@pytest.mark.parametrize(
    ("moment", "reaped", "reason"),
    [
        ("", "unreaped", "storage supervisor peer has exited"),
        ("/proc/self/fdinfo/", "reaped", "storage peer pidfd identity changed"),
        ("/proc/{peer}/stat", "reaped", "storage supervisor generation is unavailable"),
        ("/proc/{peer}/stat", "unreaped", "storage supervisor peer exited during verification"),
    ],
)
def test_a_peer_that_ends_around_its_verification_is_refused(
    moment: str, reaped: str, reason: str
) -> None:
    """Whichever read a peer's end falls between, no identity and no open descriptor stay."""
    result = subprocess.run(
        [sys.executable, "-c", _PEER_ENDS_DURING_VERIFICATION, moment, reaped],
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    refusal = "storage supervisor identity verification refused"
    assert result.stdout.strip() == f"{refusal}|{reason}|-1|1|1"


def test_a_peer_no_descriptor_can_be_opened_for_is_refused() -> None:
    """At the process's own descriptor limit the kernel gives no pidfd, so no identity is returned."""
    script = """
import os, resource, socket
from sc_neurocore.studio.platform.storage_peer import require_storage_supervisor_identity

channel, other = socket.socketpair()
limit = max(channel.fileno(), other.fileno()) + 1
resource.setrlimit(resource.RLIMIT_NOFILE, (limit, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
try:
    require_storage_supervisor_identity(channel, expected_uid=os.getuid())
except PermissionError as refusal:
    print(refusal, refusal.__cause__.errno, channel.fileno(), sep="|")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    refusal = "storage supervisor identity verification refused"
    assert result.stdout.strip() == f"{refusal}|{errno.EMFILE}|-1"
