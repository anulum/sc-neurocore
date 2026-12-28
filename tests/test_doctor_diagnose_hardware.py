# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the architecture doctor says about the device

"""The doctor judges a network by the resource of its device that is used up first."""

from __future__ import annotations

import pytest

from sc_neurocore.doctor import (
    diagnose,
)
from sc_neurocore.doctor.diagnose import (
    Severity,
)
from sc_neurocore.energy import estimate
from sc_neurocore.energy.fpga_models import TARGETS


class TestDiagnoseHardware:
    """Diagnosing the hardware fit."""

    def test_small_network_fits(self) -> None:
        """A small network gets a fit finding."""
        r = diagnose([(4, 2)], target="artix7")
        hw = [f for f in r.findings if f.category.startswith("hardware")]
        assert len(hw) >= 1

    def test_overprovisioned(self) -> None:
        """An oversized device is reported."""
        r = diagnose([(4, 2)], target="artix7")
        over = [f for f in r.findings if f.category == "hardware_overprovisioned"]
        assert len(over) >= 1

    def test_large_network_exceeds(self) -> None:
        """A network too large for the device is critical."""
        r = diagnose([(256, 128), (128, 64)], target="ice40", bitstream_length=512)
        hw = [f for f in r.findings if f.category == "hardware_fit"]
        assert any(f.severity == Severity.CRITICAL for f in hw)

    @pytest.mark.parametrize(
        ("neurons", "severity", "message"),
        [
            (11, Severity.INFO, "Only 18% of the multipliers of artix7 used"),
            (30, Severity.OK, "Fits on artix7: 50% of the multipliers"),
            (50, Severity.WARNING, "High utilization: 83% of the multipliers"),
            (61, Severity.CRITICAL, "Network exceeds the multiplier budget of artix7: 102% of its"),
        ],
    )
    def test_the_scarcest_resource_decides(
        self, neurons: int, severity: Severity, message: str
    ) -> None:
        """A narrow layer uses up the multipliers while most look-up tables are free."""
        network = [(2, neurons)]
        assert estimate(network, target="artix7").utilization_pct < 20
        finding = diagnose(network, target="artix7").findings[0]
        assert finding.severity is severity
        assert finding.message.startswith(message)
        assert finding.metric == pytest.approx(100 * 4 * neurons / TARGETS["artix7"].total_dsp)
