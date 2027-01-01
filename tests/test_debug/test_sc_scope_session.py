# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC scope session edge tests

"""Contracts for SC scope session start, capture, and status edges."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.debug.sc_scope import (
    LiveAnalyzer,
    ScopeSession,
    TransportBackend,
    TransportConfig,
    TransportType,
    TriggerCondition,
    TriggerType,
)
from tests.test_debug.sc_scope_edges_support import _session


@pytest.mark.parametrize("kind", [TransportType.JTAG, TransportType.UART, TransportType.PYNQ_DMA])
def test_a_hardware_source_needs_the_class_of_a_deployment(kind: TransportType) -> None:
    """Without one nothing is connected, no data come and a session does not start."""
    backend = TransportBackend(TransportConfig(kind))

    assert backend.connect() is False
    assert backend.is_connected is False
    assert backend.read_bitstream(8) is None
    session = ScopeSession(transport=backend, analyzer=LiveAnalyzer())
    assert session.start() is False
    assert session.status()["running"] is False


def test_disconnected_transport_reads_none() -> None:
    """A transport that has not connected returns no data."""
    backend = TransportBackend(TransportConfig(TransportType.SIMULATED))

    assert backend.read_bitstream(8) is None


class _RecordedWords(TransportBackend):
    """The adapter of a deployment: it reads little-endian words from the file of its port."""

    def connect(self) -> bool:
        """Connect when the file is there."""
        self.is_connected = Path(self.config.port).is_file()
        return self.is_connected

    def read_bitstream(self, num_words: int, layer_id: int = 0) -> np.ndarray[Any, Any] | None:
        """Return the words of the file, or ``None`` when it does not hold enough of them."""
        words = np.fromfile(self.config.port, dtype="<u4", count=num_words)
        return words if len(words) == num_words else None


def _recorded_session(port: Path) -> ScopeSession:
    """Return a session whose words come from a file."""
    backend = _RecordedWords(TransportConfig(TransportType.UART, port=str(port)))
    return ScopeSession(transport=backend, analyzer=LiveAnalyzer(num_layers=2))


def test_a_session_does_not_start_without_its_source(tmp_path: Path) -> None:
    """An adapter that finds no source ends the start, and nothing is running."""
    session = _recorded_session(tmp_path / "unplugged")

    assert session.start() is False
    assert session.is_running is False


def test_a_source_without_enough_words_gives_no_sample(tmp_path: Path) -> None:
    """A running session returns the words that there are, and no sample when they end."""
    port = tmp_path / "port"
    port.write_bytes(b"")
    session = _recorded_session(port)
    assert session.start() is True
    assert session.capture_one(layer_id=0, num_words=2) is None

    np.array([0x0F0F0F0F, 0xFFFFFFFF], dtype="<u4").tofile(port)
    sample = session.capture_one(layer_id=0, num_words=2)
    assert sample is not None
    assert sample.words.tolist() == [0x0F0F0F0F, 0xFFFFFFFF]


def test_session_status_reports_zero_elapsed_before_start() -> None:
    """Status before any start reports a zero elapsed time."""
    session: ScopeSession = _session()

    status: dict[str, Any] = session.status()

    assert status["running"] is False
    assert status["elapsed_s"] == 0


def test_a_session_reports_a_violated_error_budget() -> None:
    """A sample outside the tolerance of its layer fires, one without a budget does not."""
    session: ScopeSession = _session()
    for layer in (0, 1):
        session.triggers.add_trigger(
            TriggerCondition(TriggerType.ERROR_BUDGET_VIOLATION, layer_id=layer)
        )
    session.add_error_budget(0, expected_density=0.9, tol=0.1)
    session.start()
    samples = session.capture_sweep(num_layers=2, num_words=64)
    session.add_error_budget(0, expected_density=0.3, tol=0.3)
    session.capture_one(layer_id=0, num_words=64)

    (event,) = session.triggers.events
    assert event.trigger_type == TriggerType.ERROR_BUDGET_VIOLATION
    assert event.layer_id == 0
    assert event.measured_value == pytest.approx(0.9 - samples[0].density)
    assert event.threshold == 0.1
