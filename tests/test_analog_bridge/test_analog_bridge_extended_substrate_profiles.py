# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSubstrateProfiles from former test_analog_bridge_extended.py

"""Focused suite: TestSubstrateProfiles from former test_analog_bridge_extended.py."""

from __future__ import annotations

import sc_neurocore.analog_bridge as analog_bridge
import unittest
from sc_neurocore.analog_bridge import (
    AEREvent,
    AnalogBridge,
    AnalogSubstrateProfile,
    CalibrationRoutine,
    EventDrivenInterface,
)


class TestSubstrateProfiles(unittest.TestCase):
    """Substrate profile contract checks."""

    def test_package_exports_bridge_api(self) -> None:
        """Package entry point exports the documented analog bridge API."""
        expected: dict[str, object] = {
            "AEREvent": AEREvent,
            "AnalogBridge": AnalogBridge,
            "AnalogSubstrateProfile": AnalogSubstrateProfile,
            "CalibrationRoutine": CalibrationRoutine,
            "EventDrivenInterface": EventDrivenInterface,
        }
        self.assertEqual(analog_bridge.__tier__, "research")
        self.assertEqual(analog_bridge.__all__, list(expected))
        for name, exported in expected.items():
            self.assertIs(getattr(analog_bridge, name), exported)

    def test_brainscales3(self) -> None:
        """The BrainScaleS-3 profile exposes its DAC and fan-in limits."""
        p = AnalogSubstrateProfile.brainscales3()
        self.assertEqual(p.name, "BrainScaleS-3")
        self.assertEqual(p.dac_resolution, 6)
        self.assertEqual(p.max_fanin, 256)

    def test_dynapse2(self) -> None:
        """The DynapSE-2 profile exposes its DAC resolution."""
        p = AnalogSubstrateProfile.dynapse2()
        self.assertEqual(p.name, "DynapSE-2")
        self.assertEqual(p.dac_resolution, 7)

    def test_profile_constructor(self) -> None:
        """Profile construction configures bridge resolution from the profile."""
        bridge = AnalogBridge(profile=AnalogSubstrateProfile.brainscales3())
        self.assertEqual(bridge.dac_res, 6)
        self.assertEqual(bridge.dac_levels, 64)

    def test_legacy_constructor(self) -> None:
        """Legacy range construction preserves explicit DAC resolution."""
        bridge = AnalogBridge(g_range=(0, 100), v_range=(-80, -40), dac_res=10)
        self.assertEqual(bridge.dac_levels, 1024)

    def test_ranges_and_converters_that_give_no_steps_are_refused(self) -> None:
        """A range must rise and be finite, and a converter needs a bit."""
        for g_range, v_range in (
            ((10.0, 10.0), (-80.0, -40.0)),
            ((0.0, 100.0), (-40.0, -80.0)),
            ((0.0, float("inf")), (-80.0, -40.0)),
            ((float("nan"), 1.0), (-80.0, -40.0)),
        ):
            with self.assertRaisesRegex(ValueError, "must be finite and rise"):
                AnalogBridge(g_range=g_range, v_range=v_range)
        with self.assertRaisesRegex(ValueError, "at least one bit"):
            AnalogBridge(dac_res=0)
