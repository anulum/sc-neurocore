# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAging from former test_intelligence_verification_and_safety.py

"""Focused suite: TestAging from former test_intelligence_verification_and_safety.py."""

from __future__ import annotations

import math
import unittest

from sc_neurocore.compiler.intelligence import (
    predict_aging,
)


class TestAging(unittest.TestCase):
    """Predicting transistor ageing."""

    def test_degradation_increases(self) -> None:
        """Ten years degrade more than five."""
        r5 = predict_aging(250.0, years=5.0, temperature_c=25.0)
        r10 = predict_aging(250.0, years=10.0, temperature_c=25.0)
        self.assertGreater(r10.degradation_pct, r5.degradation_pct)
        self.assertLess(r10.degraded_fmax_mhz, r5.degraded_fmax_mhz)

    def test_high_temp_worse(self) -> None:
        """A hotter part degrades more."""
        r_cool = predict_aging(250.0, temperature_c=25.0)
        r_hot = predict_aging(250.0, temperature_c=125.0)
        self.assertGreater(r_hot.degradation_pct, r_cool.degradation_pct)

    def test_dominant_mechanism(self) -> None:
        """The dominant mechanism is NBTI or HCI."""
        r = predict_aging(250.0)
        self.assertIn(r.dominant_mechanism, ("NBTI", "HCI"))

    def test_high_voltage_stress_can_make_hci_dominant(self) -> None:
        """High voltage can make HCI dominant."""
        r = predict_aging(250.0, voltage_v=1.4, temperature_c=25.0, years=10.0)
        self.assertGreater(r.hci_degradation_pct, r.nbti_degradation_pct)
        self.assertEqual(r.dominant_mechanism, "HCI")

    def test_predict_aging_rejects_invalid_inputs(self) -> None:
        """Each invalid ageing input is rejected."""
        invalid_cases = [
            ({"initial_fmax_mhz": 0.0}, "initial_fmax_mhz"),
            ({"initial_fmax_mhz": 250.0, "voltage_v": 0.0}, "voltage_v"),
            ({"initial_fmax_mhz": 250.0, "temperature_c": -274.0}, "temperature_c"),
            ({"initial_fmax_mhz": 250.0, "years": -1.0}, "years"),
        ]
        for kwargs, message in invalid_cases:
            with self.assertRaisesRegex(ValueError, message):
                predict_aging(**kwargs)

    def test_heat_counts_as_a_longer_time(self) -> None:
        """Ten hot years slow a part down as much as the longer time at 25 °C that they stand for."""
        for hot_c, energy_ev, field in (
            (85.0, 0.55, "nbti_degradation_pct"),
            (85.0, 0.20, "hci_degradation_pct"),
            (125.0, 0.55, "nbti_degradation_pct"),
        ):
            factor = math.exp(energy_ev / 8.617333262e-5 * (1 / 298.15 - 1 / (hot_c + 273.15)))
            hot = predict_aging(500.0, years=10.0, temperature_c=hot_c)
            cool = predict_aging(500.0, years=10.0 * factor, temperature_c=25.0)
            self.assertAlmostEqual(getattr(hot, field), getattr(cool, field), delta=0.01)

    def test_the_usual_temperatures_stay_below_the_limit(self) -> None:
        """From 25 to 125 °C ten years give different answers, and none is the limit of 50 %."""
        found = [
            predict_aging(500.0, temperature_c=float(t)).degradation_pct for t in range(25, 126, 10)
        ]
        self.assertEqual(found[0], 4.5)
        self.assertEqual(found, sorted(set(found)))
        self.assertLess(found[-1], 50.0)

    def test_a_new_part_has_its_full_clock(self) -> None:
        """No time in operation gives no slow-down, whatever the temperature."""
        new = predict_aging(500.0, years=0.0, temperature_c=125.0)
        self.assertEqual((new.degradation_pct, new.degraded_fmax_mhz), (0.0, 500.0))
