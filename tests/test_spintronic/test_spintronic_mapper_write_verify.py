# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestWriteVerify from former test_spintronic_mapper.py

"""Focused suite: TestWriteVerify from former test_spintronic_mapper.py."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicCell,
    SpintronicDeviceConfig,
    SpintronicTech,
    write_verify,
)


class TestWriteVerify:
    """Write-and-verify programming of a cell."""

    def test_success(self) -> None:
        """A quiet write succeeds within an error of 4."""
        dev = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        cell = SpintronicCell(0, 0, dev)
        result = write_verify(cell, 200)
        assert result.success
        assert result.error <= 4

    def test_with_noise(self) -> None:
        """A noisy write takes at least one attempt."""
        dev = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        cell = SpintronicCell(0, 0, dev)
        rng = np.random.default_rng(42)
        result = write_verify(cell, 200, rng=rng)
        assert result.attempts >= 1

    def test_exhausts_attempts_when_noise_never_settles(self) -> None:
        """Noise that never settles fails after max_attempts."""

        # A noise source that always overshoots the tolerance forces every
        # attempt to miss, so the loop reports failure after max_attempts.
        class _AlwaysFarNoise:
            def normal(self, _mean: float, _std: float) -> float:
                return 100.0

        dev = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        cell = SpintronicCell(0, 0, dev)
        result = write_verify(
            cell, 200, max_attempts=3, rng=cast(np.random.Generator, _AlwaysFarNoise())
        )
        assert result.success is False
        assert result.attempts == 3

    @pytest.mark.parametrize("target", [-32768, -300, 0, 900, 32767])
    def test_every_weight_of_sixteen_bits_can_be_written(self, target: int) -> None:
        """Negative weights and weights above two are written like others."""
        cell = SpintronicCell(0, 0, SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM))
        result = write_verify(cell, target, max_attempts=50, rng=np.random.default_rng(1))
        assert result.success
        assert abs(cell.weight_q88 - target) <= 4

    def test_weights_and_attempts_out_of_range_are_refused(self) -> None:
        """A weight of 17 bits and a loop without an attempt are errors."""
        cell = SpintronicCell(0, 0, SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM))
        with pytest.raises(ValueError, match="must fit 16 bits, got 32768"):
            write_verify(cell, 32768)
        with pytest.raises(ValueError, match="max_attempts must be positive"):
            write_verify(cell, 1, max_attempts=0)
