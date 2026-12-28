# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRacetrackShiftRegister from former test_spintronic_mapper.py

"""Focused suite: TestRacetrackShiftRegister from former test_spintronic_mapper.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.spintronic.spintronic_mapper import (
    RacetrackShiftRegister,
)


class TestRacetrackShiftRegister:
    """Shifting bits along a racetrack register."""

    def test_load_and_shift(self) -> None:
        """A right shift moves each bit up and shifts in a zero."""
        rt = RacetrackShiftRegister(n_positions=8)
        rt.load(np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8))
        rt.shift_right()
        assert rt.bits is not None
        assert rt.bits[0] == 0  # shifted in zero
        assert rt.bits[1] == 1  # original bit[0]

    def test_shift_left(self) -> None:
        """A left shift moves each bit down and shifts in a zero."""
        rt = RacetrackShiftRegister(n_positions=4)
        rt.load(np.array([1, 0, 1, 0], dtype=np.int8))
        rt.shift_left()
        assert rt.bits is not None
        assert rt.bits[-1] == 0
        assert rt.bits[0] == 0  # original bit[1]

    def test_shift_energy(self) -> None:
        """Each shift costs a positive energy."""
        rt = RacetrackShiftRegister(n_positions=8)
        assert rt.shift_energy_fj > 0

    def test_shift_right_injects_error_under_rng(self) -> None:
        """A certain error rate flips one bit on a right shift."""
        # With a certain shift-error rate, the rng-driven bit flip path is taken.
        rt = RacetrackShiftRegister(n_positions=8, shift_error_rate=1.0)
        rt.load(np.zeros(8, dtype=np.int8))
        rt.shift_right(rng=np.random.default_rng(0))
        assert rt.bits is not None
        assert int(rt.bits.sum()) == 1  # the single injected flip

    def test_shift_left_injects_error_under_rng(self) -> None:
        """A certain error rate flips one bit on a left shift."""
        rt = RacetrackShiftRegister(n_positions=8, shift_error_rate=1.0)
        rt.load(np.zeros(8, dtype=np.int8))
        rt.shift_left(rng=np.random.default_rng(0))
        assert rt.bits is not None
        assert int(rt.bits.sum()) == 1

    @pytest.mark.parametrize("value", [2, 256, -1, 0.9])
    def test_a_track_stores_bits_only(self, value: float) -> None:
        """A refused load leaves the bits that were there."""
        rt = RacetrackShiftRegister(n_positions=3, bits=np.array([1.0, 0.0, 1.0]))
        with pytest.raises(ValueError, match="data must contain only 0/1 bits"):
            rt.load(np.array([0, value, 0]))
        assert rt.bits is not None
        assert (rt.bits.tolist(), rt.bits.dtype) == ([1, 0, 1], np.int8)
        with pytest.raises(ValueError, match="bits must contain only 0/1 bits"):
            RacetrackShiftRegister(n_positions=3, bits=np.array([0, value, 0]))
