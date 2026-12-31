# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Physical-twin TCP tests

"""Connection, empty reply, malformed JSON, and successful exchange contracts."""

from __future__ import annotations

import socket

import pytest

from sc_neurocore.drivers.physical_twin import PhysicalTwinBridge
from tests.physical_twin_support import hardware_twin


def _bridge(port: int) -> PhysicalTwinBridge:
    """Return a bridge to a twin on this machine."""
    return PhysicalTwinBridge(ip="127.0.0.1", port=port, mode="TCP")


def test_tcp_connection_failure_marks_disconnected() -> None:
    """A port that is taken and does not listen refuses the connection."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        bridge = _bridge(taken.getsockname()[1])
        with pytest.raises(ConnectionError, match="hardware twin connection failed: .*refused"):
            bridge.sync_step(0.5, 1)
    assert bridge.connected is False


def test_a_twin_that_never_answers_marks_disconnected() -> None:
    """The bridge waits for an answer as long as it was told and no longer."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        bridge = PhysicalTwinBridge(
            ip="127.0.0.1",
            port=silent.getsockname()[1],
            mode="TCP",
            timeout_s=0.2,  # expires: the twin never answers
        )
        with pytest.raises(ConnectionError, match="hardware twin connection failed: timed out"):
            bridge.sync_step(0.5, 1)
    assert bridge.connected is False


def test_tcp_empty_reply_marks_disconnected() -> None:
    """A twin that closes the connection without a line leaves the bridge disconnected."""
    with hardware_twin(b"") as twin:
        bridge = _bridge(twin.port)
        with pytest.raises(ConnectionError, match="closed connection without a reply"):
            bridge.sync_step(0.5, 1)
    assert bridge.connected is False


def test_tcp_non_json_reply_raises_value_error() -> None:
    """A line that is no JSON is refused."""
    with (
        hardware_twin(b"definitely not json\n") as twin,
        pytest.raises(ValueError, match="not valid JSON"),
    ):
        _bridge(twin.port).sync_step(0.5, 1)


def test_tcp_successful_exchange_marks_connected() -> None:
    """A twin that agrees with the software is connected, and its voltage is returned."""
    with hardware_twin(b'{"v_mem": 0.5}\n') as twin:
        bridge = _bridge(twin.port)
        assert bridge.sync_step(0.5, 1) == pytest.approx(0.5)
    assert bridge.connected is True
