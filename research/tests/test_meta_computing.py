# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of four meta-computing models

"""Each of four meta-computing models gives a result of the right shape or value."""

import unittest
import numpy as np
from meta.time_crystal import TimeCrystalLayer
from meta.vacuum import VacuumNoiseSource
from meta.hyper_turing import OracleLayer
from meta.black_hole import EventHorizonLayer


class TestMetaComputing(unittest.TestCase):
    """One case for each of the four models."""

    def test_time_crystal(self):
        """A drive of four cycles gives four bits."""
        tc = TimeCrystalLayer(n_spins=4)
        bits = tc.get_bitstream(cycles=4)
        self.assertEqual(len(bits), 4)

    def test_vacuum_source(self):
        """The source gives the channels and the length that were asked for."""
        vac = VacuumNoiseSource(dimension=2)
        bits = vac.generate_virtual_bits(length=100)
        self.assertEqual(bits.shape, (2, 100))

    def test_hyper_turing(self):
        """A constant stream counts as halted."""
        oracle = OracleLayer()
        res = oracle.solve_halting(np.zeros(100))
        self.assertTrue(res)

    def test_black_hole(self):
        """Two streams become as many as the layer has outputs, with their length."""
        bh = EventHorizonLayer(n_inputs=2, n_outputs=4)
        bits = np.zeros((2, 10), dtype=np.uint8)
        scrambled = bh.scramble(bits)
        self.assertEqual(scrambled.shape, (4, 10))


if __name__ == "__main__":
    unittest.main()
