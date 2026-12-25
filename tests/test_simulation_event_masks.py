# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Missing coordinates in a captured spike interval

"""Verify the event interval before converting monitor data to a binary raster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.network import SpikeMonitor
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from tests.test_network_spike_recording import _build


class _MaskedMonitor(SpikeMonitor):
    """Provide an event view with independently masked times and channels."""

    hidden_step: int | None = None
    hidden_channel: int | None = None

    def raster_data(self) -> tuple[NDArray[np.generic], NDArray[np.generic]]:
        """Keep the original numeric values underneath each mask."""
        steps, channels = super().raster_data()
        times = np.ma.array(steps, mask=False)
        units = np.ma.array(channels, mask=False)
        if self.hidden_step is not None:
            times[self.hidden_step] = np.ma.masked
        if self.hidden_channel is not None:
            units[self.hidden_channel] = np.ma.masked
        return times, units


@pytest.mark.parametrize(("step", "channel"), [(0, None), (None, -1), (7, 7)])
def test_reject_masked_capture(tmp_path: Path, step: int | None, channel: int | None) -> None:
    """A missing coordinate cannot replace a complete recording, even in partial mode."""
    network, monitor = _build(0.001, [1.0] * 8)
    masked = _MaskedMonitor(monitor.population)
    network.add(masked)
    network.run(0.008, dt=0.001, backend="python")
    assert masked.count == monitor.count == 16
    descriptor = tmp_path / "capture.json"
    saved = export_spike_recording(network, monitor, descriptor, backend="python")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    masked.hidden_step = step
    masked.hidden_channel = channel
    with pytest.raises(ValueError, match="masked"):
        export_spike_recording(
            network,
            masked,
            descriptor,
            backend="python",
            frame_rows=3,
            overwrite=True,
            allow_partial=True,
        )
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert verify_simulation_recording(descriptor) == saved


def test_ignore_masks_outside_capture(tmp_path: Path) -> None:
    """Exclude events from an earlier seed and events appended after the run."""
    network, monitor = _build(0.001, [1.0] * 8)
    masked = _MaskedMonitor(monitor.population)
    network.add(masked)
    network.run(0.004, dt=0.001, backend="python")
    network.seed = 73
    network.run(0.004, dt=0.001, backend="python")
    masked.record_event(2, 8)
    masked.hidden_step = 0
    masked.hidden_channel = -1
    descriptor = tmp_path / "latest.json"
    saved = export_spike_recording(
        network, masked, descriptor, backend="python", frame_rows=3, allow_partial=True
    )
    assert (saved.start_step, saved.stop_step, saved.network_seed) == (4, 8, 73)
    assert verify_simulation_recording(descriptor) == saved
    output = tmp_path / "latest.npy"
    decode_recording(saved.codec_path, output, field_name="raster", backend="python")
    expected = np.zeros((4, 4), dtype=np.int8)
    expected[1::2] = 1
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected, strict=True)
