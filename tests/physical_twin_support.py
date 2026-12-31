# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shared physical-twin test support

"""A hardware twin on the loopback address, for the tests of the bridge that talks to it."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class HardwareTwin:
    """Where a running twin listens and what it received.

    Attributes
    ----------
    port : int
        Port on ``127.0.0.1``.
    received : list of bytes
        The first line of each connection.
    """

    port: int
    received: list[bytes] = field(default_factory=list)


@contextmanager
def hardware_twin(reply: bytes) -> Iterator[HardwareTwin]:
    """Answer each connection with the same bytes until the block ends.

    Parameters
    ----------
    reply : bytes
        What follows a received line before the connection is closed.

    Yields
    ------
    HardwareTwin
        The port and the lines received so far.
    """
    with socket.create_server(("127.0.0.1", 0)) as server:
        twin = HardwareTwin(server.getsockname()[1])

        def serve() -> None:
            while True:
                connection, _ = server.accept()
                with connection, connection.makefile("rb") as lines:
                    line = lines.readline()
                    if not line:
                        return
                    twin.received.append(line)
                    connection.sendall(reply)

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            yield twin
        finally:
            # A connection that says nothing ends the server.
            socket.create_connection(("127.0.0.1", twin.port)).close()
            thread.join()


__all__ = ["HardwareTwin", "hardware_twin"]
