# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Narrow structured exponential proof boundaries

"""Check Q16.16 range claims against the executable integer programs."""

import pytest

from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.compiler.narrow_exponential_ranges import (
    narrow_exponential_bounds,
    q1616_offset_exp_fourth_power_excludes_zero,
)

_SCALE = 1 << 16
_RAIL = (1 << 31) - 1


def test_exp_constant_tails_cover_the_finite_scan_boundaries() -> None:
    """Require exact values at both joins and both signed rails."""
    unit = program("exp", 32, 16)
    for low, high, expected in ((-_RAIL - 1, -13 * _SCALE, 0), (12 * _SCALE, _RAIL, _RAIL)):
        assert narrow_exponential_bounds("exp", (low, high)) == (expected, expected)
        assert {unit.evaluate(code) for code in (low, low + 1, high - 1, high)} == {expected}
    assert q1616_offset_exp_fourth_power_excludes_zero()


def test_exprel_series_and_saturation_transitions() -> None:
    """Locate the first saturated code and straddle the two series cutoffs."""
    unit = program("exprel", 32, 16)
    low, high = 0, _RAIL
    while high - low > 1:
        middle = (low + high) // 2
        if unit.evaluate(middle) == _RAIL:
            high = middle
        else:
            low = middle
    assert unit.evaluate(low) < unit.evaluate(high) == _RAIL
    for centre in (-_SCALE, -_SCALE // 8, 0, _SCALE // 8, _SCALE, high):
        for code in range(centre - 2, centre + 3):
            lower, upper = narrow_exponential_bounds("exprel", (code, code))
            assert 0 < lower <= unit.evaluate(code) <= upper
    assert narrow_exponential_bounds("exprel", (21 * _SCALE, _RAIL)) == (_RAIL, _RAIL)


@pytest.mark.parametrize("function", ("exp", "exprel"))
def test_changed_mantissa_table_invalidates_nonzero_evidence(function: str) -> None:
    """Reject a real program with an altered leading coefficient, including warm caches."""
    unit = program(function, 32, 16)
    original = unit.tables["exp2"]
    assert narrow_exponential_bounds(function, (0, _SCALE))[0] > 0
    try:
        unit.tables["exp2"] = ((0, 0, 0), *original[1:])
        assert narrow_exponential_bounds(function, (0, _SCALE)) == (-_RAIL - 1, _RAIL)
        if function == "exp":
            assert unit.evaluate(0) == 0
            assert not q1616_offset_exp_fourth_power_excludes_zero()
    finally:
        unit.tables["exp2"] = original
    assert narrow_exponential_bounds(function, (0, _SCALE))[0] > 0
