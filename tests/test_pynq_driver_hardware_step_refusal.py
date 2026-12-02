# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the driver's HARDWARE step refusal

"""The driver refuses a HARDWARE step, which needs the PYNQ DMA path it does not implement."""

from __future__ import annotations

import pytest

from sc_neurocore.drivers.sc_neurocore_driver import SC_NeuroCore_Driver


def test_run_step_in_hardware_mode_is_refused_by_name() -> None:
    """A driver switched to HARDWARE refuses to step and names the missing PYNQ overlay."""
    driver = SC_NeuroCore_Driver(mode="EMULATION", seed=7)
    driver.mode = "HARDWARE"
    with pytest.raises(NotImplementedError, match="HARDWARE DMA transfer requires PYNQ overlay"):
        driver.run_step(None)
