# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCalibrationRoutine from former test_analog_bridge_extended.py

"""Focused suite: TestCalibrationRoutine from former test_analog_bridge_extended.py."""

from __future__ import annotations

import unittest
from sc_neurocore.analog_bridge import (
    AnalogBridge,
    CalibrationRoutine,
)


class TestCalibrationRoutine(unittest.TestCase):
    """Calibration sweep and ENOB contract checks."""

    def setUp(self) -> None:
        """Create a low-resolution calibration routine."""
        self.bridge = AnalogBridge(g_range=(0, 100), v_range=(-80, -40), dac_res=4)
        self.cal = CalibrationRoutine(self.bridge)

    def test_sweep_length(self) -> None:
        """The conductance sweep includes both endpoints and ten intervals."""
        sweep = self.cal.sweep_conductance()
        self.assertEqual(len(sweep), 11)

    def test_sweep_endpoints(self) -> None:
        """The conductance sweep starts and ends at the configured range."""
        sweep = self.cal.sweep_conductance()
        self.assertAlmostEqual(sweep[0][1], 0.0, places=2)
        self.assertAlmostEqual(sweep[-1][1], 100.0, places=2)

    def test_max_error_positive_for_low_res(self) -> None:
        """A low-resolution DAC has non-zero quantization error."""
        err = self.cal.max_quantization_error()
        self.assertGreater(err, 0)

    def test_effective_bits_are_the_bits_of_the_converter(self) -> None:
        """An ideal converter has the bits it has, whatever the sweep meets."""
        for bits in (1, 4, 6, 10):
            for num_steps in (1, 10, 64, 1000):
                with self.subTest(bits=bits, num_steps=num_steps):
                    bridge = AnalogBridge(g_range=(0, 100), dac_res=bits)
                    found = CalibrationRoutine(bridge, num_steps).effective_resolution_bits()
                    self.assertAlmostEqual(found, bits, places=9)

    def test_high_res_low_error(self) -> None:
        """A higher-resolution DAC reduces maximum quantization error."""
        bridge_hires = AnalogBridge(g_range=(0, 100), v_range=(-80, -40), dac_res=16)
        cal_hires = CalibrationRoutine(bridge_hires)
        err_hires = cal_hires.max_quantization_error()
        err_lores = self.cal.max_quantization_error()
        self.assertLess(err_hires, err_lores)

    def test_a_sweep_on_the_steps_has_no_error(self) -> None:
        """A sweep that meets every step exactly leaves the bits of the converter."""
        cal = CalibrationRoutine(AnalogBridge(g_range=(0, 15), dac_res=4), num_steps=15)
        self.assertEqual(cal.max_quantization_error(), 0.0)
        self.assertEqual(cal.effective_resolution_bits(), 4.0)
