# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_lfsr_taps_cosim.py

"""Parameter-faithful Fibonacci LFSR emission checked in a real HDL simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.hdl_gen import Lfsr16Emitter
from tests.test_hdl_gen.test_sobol_dimensions_cosim import simulate_values


@pytest.mark.parametrize("standard", ["-g2001", "-g2012"])
@pytest.mark.parametrize("tap_mask", [0xB400, 0xD008, 0x8000, 0xFFFF])
@pytest.mark.parametrize("seed", [0, 17, 0x10042])
def test_tap_mask_matches_polynomial_recurrence(
    tap_mask: int, seed: int, standard: str, tmp_path: Path
) -> None:
    """Each selected polynomial coefficient contributes the declared feedback bit."""
    emitter = Lfsr16Emitter(seed=seed, tap_mask=tap_mask)
    values = simulate_values(
        emitter.generate(), emitter.module_name, "state", tmp_path, standard, 257
    )
    state = seed & 0xFFFF or 0xACE1
    expected = []
    for _ in range(257):
        feedback = (
            sum(
                (state >> (16 - degree)) & 1
                for degree in range(1, 17)
                if tap_mask & (1 << (degree - 1))
            )
            % 2
        )
        state = (state >> 1) | (feedback << 15)
        expected.append(state)
    assert values == expected


@pytest.mark.parametrize("tap_mask", [True, False, 0, -1, 0x10000, 0x4000, 1.5, "0xB400", None])
def test_invalid_tap_masks_are_refused(tap_mask: Any) -> None:
    """A full-width polynomial mask must be a non-boolean sixteen-bit integer."""
    with pytest.raises(ValueError, match="tap_mask"):
        Lfsr16Emitter(tap_mask=tap_mask)
