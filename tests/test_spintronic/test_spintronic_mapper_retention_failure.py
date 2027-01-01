# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRetentionFailure from former test_spintronic_mapper.py

"""Focused suite: TestRetentionFailure from former test_spintronic_mapper.py."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicDeviceConfig,
    SpintronicTech,
    retention_failure_probability,
)


class TestRetentionFailure:
    """Retention failure over a storage time."""

    def test_high_stability_no_fail(self) -> None:
        """A thermal stability above 100 never fails retention."""
        assert retention_failure_probability(101.0, 3.15e8) == 0.0  # Δ>100 → 0

    def test_low_stability_fails(self) -> None:
        """A low thermal stability has a positive failure chance."""
        p = retention_failure_probability(10.0, 1.0)
        assert p > 0.0

    def test_the_required_retention_decides(self) -> None:
        """A cell of 40 kT loses its state within ten years with a probability of 74 %."""
        device = SpintronicDeviceConfig.from_tech(SpintronicTech.STT_MTJ)
        device.width_nm *= 40.0 / device.thermal_stability
        seconds = 10 * 365.25 * 24 * 3600
        wanted = 1.0 - math.exp(-seconds * 1e9 * math.exp(-40.0))
        assert device.retention_failure == pytest.approx(wanted)
        assert 0.7 < device.retention_failure < 0.8
        device.retention_years = 0.01
        assert device.retention_failure < 0.01
