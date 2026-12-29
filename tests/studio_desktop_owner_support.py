# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A desktop launcher process observed and suspended from outside

"""Run the desktop owner as a process of its own and meet it on its real descriptors.

The owner starts the real backend through its public interface. The test stays outside: it finds the
backend in the process table, suspends either process with the signals of the operating system, writes
into the readiness pipe, or answers on the listening socket both of them hold. Nothing inside the owner
or the backend is replaced.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from tools.host_limits import time_limit

# The profile hook replaces nothing. It suspends the process when the owner turns from the backend's own
# record to its first request, as a machine that goes to sleep at that moment would.
_OWNER = """
import json, os, signal, socket, sys, threading, time
from sc_neurocore.studio.desktop import DesktopStartRefused
from sc_neurocore.studio.desktop.runtime import DesktopBackend

control = socket.socket(fileno=int(sys.argv[1]))
backend = DesktopBackend()


def answer():
    while command := control.recv(64):
        if command == b"cancel":
            backend.cancel_startup()
            control.send(b"cancelled")
        else:
            socket.send_fds(control, [b"listener"], [int(command)])


def suspend(frame, event, _argument):
    if event == "call" and frame.f_code.co_name == "build_opener":
        sys.setprofile(None)
        os.kill(os.getpid(), signal.SIGSTOP)


threading.Thread(target=answer, daemon=True).start()
control.send(str(time.monotonic()).encode())
if sys.argv[3] == "suspend":
    sys.setprofile(suspend)
try:
    instance = backend.start(timeout_seconds=float(sys.argv[2]))
    outcome = {"origin": instance.origin, "ui_sha256": instance.ui_sha256}
except DesktopStartRefused as refusal:
    outcome = {"refused": str(refusal)}
report = backend.close()
outcome.update(reaped=report.reaped, returncode=report.returncode)
print(json.dumps(outcome))
"""


@dataclass(frozen=True, slots=True)
class BackendProcess:
    """The backend an owner started, as the process table shows it.

    Attributes
    ----------
    pid : int
        Process identifier.
    command : tuple of str
        The complete command line the owner built.
    """

    pid: int
    command: tuple[str, ...]

    def descriptor(self, option: str) -> int:
        """Return the descriptor number the owner passed under an option.

        Parameters
        ----------
        option : str
            Name of the option, such as ``--socket-fd``.

        Returns
        -------
        int
            The number, which is the same in the owner and in the backend.
        """
        return int(self.command[self.command.index(option) + 1])


def wait_until(condition: Callable[[], bool], expected: str) -> None:
    """Wait for a state of a real process, as long as the host may need for it.

    Parameters
    ----------
    condition : callable
        Whether the state has been reached.
    expected : str
        The state in words, for the failure.
    """
    limit = time.monotonic() + time_limit(300)
    while not condition():
        assert time.monotonic() < limit, f"Not reached: {expected}"
        time.sleep(0.005)


def backend_of(owner: int) -> BackendProcess | None:
    """Find the backend among the children of an owner.

    Parameters
    ----------
    owner : int
        Process identifier of the owner.

    Returns
    -------
    BackendProcess or None
        The backend, or ``None`` while the owner has not started one.
    """
    for listing in Path(f"/proc/{owner}/task").glob("*/children"):
        for child in listing.read_text(encoding="ascii").split():
            raw = Path(f"/proc/{child}/cmdline").read_bytes()
            command = tuple(os.fsdecode(part) for part in raw.split(b"\0")[:-1])
            if "sc_neurocore.studio.desktop.backend" in command:
                return BackendProcess(int(child), command)
    return None


def suspended(pid: int) -> bool:
    """Tell whether the operating system holds a process stopped.

    Parameters
    ----------
    pid : int
        Process to look at.

    Returns
    -------
    bool
        Whether every thread of it is stopped.
    """
    return all(
        stat.read_text(encoding="utf-8").rpartition(")")[2].split()[0] == "T"
        for stat in Path(f"/proc/{pid}/task").glob("*/stat")
    )


def in_swap(pid: int) -> bool:
    """Tell whether the operating system has moved a part of a process to swap.

    Parameters
    ----------
    pid : int
        Process to look at.

    Returns
    -------
    bool
        Whether it has to read memory back from the disk before it can end.
    """
    status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    return int(status.partition("VmSwap:")[2].split()[0]) > 0


class DesktopOwner:
    """One launcher process that starts the real backend and reports what came of it.

    Attributes
    ----------
    pid : int
        Process identifier of the owner.
    deadline : float
        Monotonic time at which the readiness deadline of the owner passes.
    """

    def __init__(
        self,
        environ: Mapping[str, str],
        *,
        timeout_seconds: float | None = None,
        suspend: bool = False,
    ) -> None:
        """Start the owner.

        Parameters
        ----------
        environ : mapping of str to str
            Private user environment of the owner and its backend.
        timeout_seconds : float or None
            Readiness deadline the owner passes to the public start, one that fits the host by
            default.
        suspend : bool
            Whether the owner is suspended before its first request to the backend.
        """
        deadline = time_limit(300) if timeout_seconds is None else timeout_seconds
        self._control, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._control.settimeout(time_limit(300))
        with remote:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _OWNER,
                    str(remote.fileno()),
                    str(deadline),
                    "suspend" if suspend else "run",
                ],
                env=dict(environ),
                pass_fds=[remote.fileno()],
                stdout=subprocess.PIPE,
                text=True,
            )
        self.pid = self._process.pid
        self._stopped: list[int] = []
        # Monotonic time is shared by all processes of the machine.
        self.deadline = float(self._control.recv(64)) + deadline

    def __enter__(self) -> DesktopOwner:
        """Return the running owner."""
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Let every suspended process run and end, also after a failed test.

        Parameters
        ----------
        exception_type : type of BaseException or None
            Kind of the failure, if there is one.
        exception : BaseException or None
            The failure itself.
        traceback : TracebackType or None
            Where it happened.
        """
        for pid in tuple(self._stopped):
            self.resume(pid)
        try:
            if self._process.poll() is None:
                self._control.send(b"cancel")
            self._process.communicate(timeout=time_limit(300))
        finally:
            self._control.close()

    def backend(self) -> BackendProcess:
        """Wait for the backend the owner starts.

        Returns
        -------
        BackendProcess
            The real child of the owner.
        """
        wait_until(lambda: backend_of(self.pid) is not None, "the owner started a backend")
        found = backend_of(self.pid)
        assert found is not None
        return found

    def listener(self, backend: BackendProcess) -> socket.socket:
        """Take a descriptor of the listening socket the owner reserved.

        Parameters
        ----------
        backend : BackendProcess
            Backend whose command names the socket.

        Returns
        -------
        socket.socket
            The same socket the owner and the backend hold.
        """
        self._control.send(str(backend.descriptor("--socket-fd")).encode())
        message, descriptors, _, _ = socket.recv_fds(self._control, 64, 1)
        assert message == b"listener"
        received = socket.socket(fileno=descriptors[0])
        received.settimeout(time_limit(300))
        return received

    def cancel(self) -> None:
        """Cancel the startup from another thread of the owner, as its window does."""
        self._control.send(b"cancel")
        assert self._control.recv(64) == b"cancelled"

    def suspend(self, pid: int) -> None:
        """Stop a process and wait until all of its threads stand still.

        Parameters
        ----------
        pid : int
            The owner or its backend.
        """
        os.kill(pid, signal.SIGSTOP)
        self._stopped.append(pid)
        wait_until(lambda: suspended(pid), f"process {pid} is suspended")

    def resume(self, pid: int) -> None:
        """Let a suspended process run on.

        Parameters
        ----------
        pid : int
            The owner or its backend.
        """
        if pid in self._stopped:
            self._stopped.remove(pid)
        os.kill(pid, signal.SIGCONT)

    def outcome(self) -> dict[str, object]:
        """Wait for the owner's end and read what it reported.

        Returns
        -------
        dict of str to object
            The admitted origin and interface or the refusal, and how the backend ended.
        """
        output, _ = self._process.communicate(timeout=time_limit(600))
        assert self._process.returncode == 0
        result: dict[str, object] = json.loads(output)
        return result


def exchange(origin: str, path: str) -> bytes:
    """Read one complete answer of the real backend, headers included.

    Parameters
    ----------
    origin : str
        Address of the backend.
    path : str
        Path to ask for.

    Returns
    -------
    bytes
        Every byte the backend sent before it closed the connection.
    """
    host, port = origin.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=time_limit(120)) as connection:
        connection.sendall(
            f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n".encode()
        )
        received = bytearray()
        while chunk := connection.recv(65_536):
            received += chunk
    return bytes(received)


def accept_request(listener: socket.socket) -> tuple[socket.socket, str]:
    """Accept the owner's next request on the shared listening socket.

    Parameters
    ----------
    listener : socket.socket
        The socket the owner reserved.

    Returns
    -------
    tuple[socket.socket, str]
        The open connection and the path that was asked for.
    """
    connection, _ = listener.accept()
    connection.settimeout(time_limit(120))
    request = b""
    while b"\r\n\r\n" not in request:
        request += connection.recv(4096)
    return connection, request.split(b" ", 2)[1].decode("ascii")
