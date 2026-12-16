# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Storage boundary refusals reachable under one identity

"""Drive the storage listener and client refusals that one OS identity can reach.

The listener's start-up integrity checks guard windows between two system
calls. A child interpreter holds the second call with seccomp user
notification, performs the real competing change (a replaced authority
directory, a FIFO in place of the new socket, a socket removed or replaced
before its mode change) and then lets the call run, so every refusal is the
kernel's or the listener's own; no error is injected and product code is not
changed.

The client's refusals that precede any second identity are reached directly:
an over-long endpoint path, a timeout above the platform limit and an endpoint
directory owned by neither root nor the storage identity.

Not reached here, by design (see the unit's exception register): the
listener's "not started" check inside ``_assert_endpoint``, whose window holds
no system call, and every check that needs a distinct storage and API
identity, which the hosted two-identity acceptance covers.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from threading import TIMEOUT_MAX

import pytest

from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_connection import connect_storage_authority
from tests.studio_seccomp_support import SECCOMP_AVAILABLE, run_child
from tests.studio_storage_listener_support import boundary

needs_seccomp = pytest.mark.skipif(
    not SECCOMP_AVAILABLE, reason="held system calls need Linux x86_64"
)

_PRELUDE = (
    "import errno, os, stat, sys\n"
    "from pathlib import Path\n"
    "from sc_neurocore.studio.platform.storage_listener import StorageRecordListener\n"
    "from tests.studio_storage_listener_support import boundary\n"
    "from tests.studio_syscall_support import finish, hold_system_calls\n"
    "config, ledger, gateway = boundary(Path(sys.argv[1]))\n"
    "listener = StorageRecordListener(config, ledger=ledger, gateway=gateway)\n"
    "out = {}\n"
)


@pytest.fixture
def short_base() -> Iterator[Path]:
    """Give each case a short private base so the socket path fits the Unix limit."""
    base = Path(tempfile.mkdtemp(prefix="scb"))
    try:
        yield base
    finally:
        shutil.rmtree(base)


@needs_seccomp
def test_an_authority_replaced_during_start_is_refused(short_base: Path) -> None:
    """A directory swapped in under the authority's name cannot become the ledger root."""
    result = run_child(
        _PRELUDE + "root = str(config.authority_root)\n"
        "swapped = []\n"
        "def decide(call):\n"
        "    path = call.text(0) if call.name in ('stat', 'lstat') else call.text(1)\n"
        "    if not swapped and path == root:\n"
        "        os.rename(root, root + '-moved')\n"
        "        os.mkdir(root, 0o700)\n"
        "        swapped.append(True)\n"
        "    return None\n"
        "hold_system_calls(['stat', 'lstat', 'newfstatat', 'statx'], decide)\n"
        "try:\n"
        "    listener.start()\n"
        "except PermissionError as refused:\n"
        "    out['refused'] = str(refused)\n"
        "out['swapped'] = bool(swapped)\n"
        "out['socket'] = config.socket_path.exists()\n"
        "out['ledger_kept'] = (Path(root + '-moved') / ledger.path.name).is_file()\n"
        "listener.stop()\n"
        "finish(out)\n",
        arguments=(str(short_base),),
    )
    assert result == {
        "refused": "storage ledger authority changed",
        "swapped": True,
        "socket": False,
        "ledger_kept": True,
    }


@needs_seccomp
def test_a_new_socket_replaced_before_its_check_is_refused_and_left_alone(
    short_base: Path,
) -> None:
    """A FIFO put in place of the just-bound socket is refused and never unlinked.

    The second start then finds the endpoint occupied: the listener does not
    adopt or remove what it did not create.
    """
    result = run_child(
        _PRELUDE + "name = config.socket_path.name\n"
        "seen = []\n"
        "def decide(call):\n"
        "    if call.name in ('newfstatat', 'statx') and call.text(1) == name:\n"
        "        seen.append(True)\n"
        "        if len(seen) == 2:\n"
        "            os.unlink(config.socket_path)\n"
        "            os.mkfifo(config.socket_path, 0o660)\n"
        "    return None\n"
        "hold_system_calls(['newfstatat', 'statx'], decide)\n"
        "try:\n"
        "    listener.start()\n"
        "except PermissionError as refused:\n"
        "    out['refused'] = str(refused)\n"
        "out['fifo_kept'] = stat.S_ISFIFO(os.lstat(config.socket_path).st_mode)\n"
        "try:\n"
        "    listener.start()\n"
        "except FileExistsError as occupied:\n"
        "    out['second'] = str(occupied)\n"
        "out['still_fifo'] = stat.S_ISFIFO(os.lstat(config.socket_path).st_mode)\n"
        "listener.stop()\n"
        "finish(out)\n",
        arguments=(str(short_base),),
    )
    assert result == {
        "refused": "storage socket creation identity changed",
        "fifo_kept": True,
        "second": "storage socket endpoint already exists",
        "still_fifo": True,
    }


@needs_seccomp
def test_a_failed_start_tolerates_its_socket_already_removed(short_base: Path) -> None:
    """When the socket vanishes before its mode change, clean-up still completes.

    The socket is really unlinked while the mode change is held; the call then
    runs and the kernel answers ENOENT. The failed start has released every
    descriptor it opened before the refusal reaches the caller (counted while
    the refusal still holds its frames), and the same listener then starts and
    stops cleanly.
    """
    result = run_child(
        _PRELUDE + "removing = [True]\n"
        "def decide(call):\n"
        "    if removing[0] and call.text(1) == config.socket_path.name:\n"
        "        removing[0] = False\n"
        "        os.unlink(config.socket_path)\n"
        "    return None\n"
        "hold_system_calls(['fchmodat', 'fchmodat2'], decide)\n"
        "before = sorted(os.listdir('/proc/self/fd'))\n"
        "try:\n"
        "    listener.start()\n"
        "except FileNotFoundError as refused:\n"
        "    out['refused'] = errno.errorcode[refused.errno]\n"
        "    out['released'] = sorted(os.listdir('/proc/self/fd')) == before\n"
        "out['left'] = config.socket_path.exists()\n"
        "with listener:\n"
        "    out['restarted'] = config.socket_path.is_socket()\n"
        "out['removed'] = not config.socket_path.exists()\n"
        "listener.stop()\n"
        "ledger.close()\n"
        "finish(out)\n",
        arguments=(str(short_base),),
    )
    assert result == {
        "refused": "ENOENT",
        "released": True,
        "left": False,
        "restarted": True,
        "removed": True,
    }


@needs_seccomp
def test_a_failed_start_never_unlinks_a_socket_it_did_not_create(short_base: Path) -> None:
    """When the socket is replaced before its mode change, the replacement survives.

    The socket is really renamed away and a regular file written in its place
    while the mode change is held; the call then runs on that file. The
    listener's endpoint check refuses the start, and clean-up removes only the
    inode the listener bound, so the file and the renamed original are both
    left where they are, and every descriptor the start opened is released
    before the refusal reaches the caller.
    The parent directory is writable only by the storage identity, so only
    that identity can make this replacement.
    """
    result = run_child(
        _PRELUDE + "kept = str(config.socket_path) + '.orig'\n"
        "replacing = [True]\n"
        "def decide(call):\n"
        "    if replacing[0] and call.text(1) == config.socket_path.name:\n"
        "        replacing[0] = False\n"
        "        os.rename(config.socket_path, kept)\n"
        "        config.socket_path.write_bytes(b'foreign')\n"
        "    return None\n"
        "hold_system_calls(['fchmodat', 'fchmodat2'], decide)\n"
        "before = sorted(os.listdir('/proc/self/fd'))\n"
        "try:\n"
        "    listener.start()\n"
        "except PermissionError as refused:\n"
        "    out['refused'] = str(refused)\n"
        "    out['released'] = sorted(os.listdir('/proc/self/fd')) == before\n"
        "out['foreign'] = config.socket_path.read_bytes().decode()\n"
        "out['original_socket'] = stat.S_ISSOCK(os.lstat(kept).st_mode)\n"
        "listener.stop()\n"
        "ledger.close()\n"
        "finish(out)\n",
        arguments=(str(short_base),),
    )
    assert result == {
        "refused": "storage socket endpoint changed",
        "released": True,
        "foreign": "foreign",
        "original_socket": True,
    }


def _client_configuration(base: Path, **changes: object) -> StorageBoundaryConfiguration:
    """Return a boundary whose API identity is this process and whose storage identity is not."""
    config, ledger, _gateway = boundary(base)
    ledger.close()
    uid = os.getuid()
    update = {"api_uid": uid, "storage_uid": uid + 1, "worker_uid": uid + 2, **changes}
    return config.model_copy(update=update)


def test_client_refuses_an_endpoint_path_over_the_unix_limit(short_base: Path) -> None:
    """A socket path of 108 bytes or more is refused before any directory is opened."""
    config = _client_configuration(short_base)
    long_name = config.socket_path.with_name("s" * (108 - len(str(config.socket_path.parent))))
    with pytest.raises(ValueError, match="exceeds the Unix endpoint limit"):
        connect_storage_authority(config.model_copy(update={"socket_path": long_name}))


def test_client_refuses_a_timeout_above_the_platform_limit(short_base: Path) -> None:
    """A transfer timeout the socket layer cannot represent is refused."""
    config = _client_configuration(short_base, transfer_timeout_seconds=TIMEOUT_MAX * 2)
    with pytest.raises(ValueError, match="exceeds the platform limit"):
        connect_storage_authority(config)


def test_client_refuses_an_endpoint_under_a_directory_another_user_controls(
    short_base: Path,
) -> None:
    """A directory owned by neither root nor the storage identity ends the connection attempt.

    The test's own temporary directory is such a directory: this process is
    the API identity, not the storage identity.
    """
    config = _client_configuration(short_base)
    assert config.socket_path.parent.stat().st_uid == os.getuid() != config.storage_uid
    with pytest.raises(PermissionError, match="ancestor has an untrusted owner"):
        connect_storage_authority(config)


def test_client_refuses_any_identity_but_the_configured_api(short_base: Path) -> None:
    """A process whose real, effective and saved UID are not the API identity is refused."""
    config = _client_configuration(short_base)
    other = config.model_copy(update={"api_uid": os.getuid() + 3})
    with pytest.raises(PermissionError, match="configured Linux API identity"):
        connect_storage_authority(other)
