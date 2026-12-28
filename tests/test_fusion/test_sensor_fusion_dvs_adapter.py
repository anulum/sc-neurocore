# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDVSAdapter from former test_sensor_fusion.py

"""Focused suite: TestDVSAdapter from former test_sensor_fusion.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.fusion.sensor_fusion import (
    DVSAdapter,
    SensorModality,
)


class TestDVSAdapter:
    """Event encoding of the DVS adapter."""

    def test_encode_events(self) -> None:
        """Ten camera events encode as ten DVS events with their resolution."""
        ts = np.arange(10, dtype=np.float64) * 1000
        x = np.arange(10) % 128
        y = np.arange(10) % 128
        pol = np.ones(10, dtype=np.int8)
        stream = DVSAdapter.encode_events(ts, x, y, pol)
        assert stream.modality == SensorModality.DVS
        assert stream.num_events == 10
        assert "resolution" in stream.metadata

    def test_address_encoding(self) -> None:
        """An event's address is its row times the width plus its column."""
        ts = np.array([0.0, 1000.0])
        x = np.array([5, 10])
        y = np.array([3, 7])
        pol = np.array([1, -1], dtype=np.int8)
        stream = DVSAdapter.encode_events(ts, x, y, pol, resolution=(128, 128))
        assert stream.addresses[0] == (3 * 128 + 5) % (128 * 128)

    def test_the_corners_of_a_sensor_have_the_first_and_the_last_address(self) -> None:
        """Every pixel of a sensor that is wider than high has an address of its own."""
        x, y = np.meshgrid(np.arange(5.0), np.arange(3.0))
        stream = DVSAdapter.encode_events(
            np.zeros(15), x.ravel(), y.ravel(), np.ones(15, dtype=np.int8), resolution=(5, 3)
        )
        assert stream.addresses.tolist() == list(range(15))

    @pytest.mark.parametrize(
        ("x", "y"), [(-1.0, 2.0), (5.0, 1.0), (1.0, -1.0), (1.0, 3.0), (1.5, 1.0), (1.0, np.nan)]
    )
    def test_an_event_that_is_no_pixel_is_refused(self, x: float, y: float) -> None:
        """It is named, and does not become an event of another pixel."""
        with pytest.raises(ValueError, match=rf"event 1 at x={x}, y={y} is no pixel of the 5 x 3"):
            DVSAdapter.encode_events(
                np.zeros(2),
                np.array([4.0, x]),
                np.array([2.0, y]),
                np.ones(2, dtype=np.int8),
                resolution=(5, 3),
            )
