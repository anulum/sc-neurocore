# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFemtoSwitch from former test_zero_coverage_a.py

"""Focused suite: TestFemtoSwitch from former test_zero_coverage_a.py."""

from __future__ import annotations

import numpy as np
import pytest


class TestFemtoSwitch:
    """The femtoscale switch research module."""

    @pytest.mark.parametrize("kind", [np.uint8, np.int8, np.int64])
    def test_interact(self, kind: type[np.integer]) -> None:
        """Two colours give the third one and equal colours stay, in every type of number."""
        from post_silicon.femto import FemtoSwitch

        a = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=kind)
        b = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=kind)
        result = FemtoSwitch().interact(a, b)
        assert result.tolist() == [0, 2, 1, 2, 1, 0, 1, 0, 2]
        assert result.dtype == kind

    def test_interact_of_booleans(self) -> None:
        """Two streams of booleans give the third colour as a number."""
        from post_silicon.femto import FemtoSwitch

        a = np.array([False, True, True])
        result = FemtoSwitch().interact(a, np.array([False, False, True]))
        assert result.tolist() == [0, 2, 1]

    def test_bit_to_quark(self) -> None:
        """A one becomes green and a zero red, in an array of its own."""
        from post_silicon.femto import FemtoSwitch

        bits = np.array([1, 0, 1, 1], dtype=np.uint8)
        quarks = FemtoSwitch().bit_to_quark(bits)
        assert quarks.tolist() == [1, 0, 1, 1]
        assert not np.shares_memory(quarks, bits)
