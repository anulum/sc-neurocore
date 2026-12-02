# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeRingBuffer from former test_wave4.py

"""Focused suite: TestSpikeRingBuffer from former test_wave4.py."""

from __future__ import annotations

from sc_neurocore.debug.hil_client import (
    SpikeEvent,
    SpikeRingBuffer,
)


class TestSpikeRingBuffer:
    """The fixed-size spike ring buffer."""

    def test_push_and_snapshot(self) -> None:
        """Pushed spikes appear in order."""
        rb = SpikeRingBuffer(4)
        for i in range(3):
            rb.push(SpikeEvent(sequence=i))
        snap = rb.snapshot()
        assert len(snap) == 3
        assert snap[0].sequence == 0

    def test_overwrite_on_full(self) -> None:
        """A full buffer overwrites its oldest spikes."""
        rb = SpikeRingBuffer(2)
        for i in range(5):
            rb.push(SpikeEvent(sequence=i))
        snap = rb.snapshot()
        assert len(snap) == 2
        assert snap[-1].sequence == 4

    def test_snapshot_limit(self) -> None:
        """A snapshot returns at most the requested count."""
        rb = SpikeRingBuffer(100)
        for i in range(50):
            rb.push(SpikeEvent(sequence=i))
        snap = rb.snapshot(5)
        assert len(snap) == 5

    def test_snapshot_before_the_first_push_is_empty(self) -> None:
        """A new buffer holds nothing, whatever count is asked for."""
        rb = SpikeRingBuffer(4)
        assert rb.snapshot() == []
        assert rb.snapshot(2) == []
