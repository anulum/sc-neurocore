# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Narrow structured exponential proof boundaries

"""Check Q16.16 range claims against the executable integer programs."""

import numpy as np
import pytest

from sc_neurocore.compiler import function_units as units
from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.compiler.narrow_exponential_ranges import (
    _exp_block,
    _nonzero_interior,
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


def test_exp_blocks_match_reference_at_every_shift_and_block_join() -> None:
    """Compare both sides of each binary scaling change and scan boundary."""
    joins = set(range(-13 * _SCALE, 12 * _SCALE + 1, 1 << 14))
    for power in range(-18, 18):
        low, high = -13 * _SCALE, 12 * _SCALE
        while high - low > 1:
            mid = (low + high) // 2
            if units.exp_parts(mid, 16)[0] < power:
                low = mid
            else:
                high = mid
        joins.add(high)
    codes = sorted(
        x for join in joins for x in range(join - 1, join + 2) if -13 * _SCALE <= x <= 12 * _SCALE
    )
    coefficients = np.asarray(units.table("exp2"), dtype=np.int64).T
    actual = _exp_block(np.asarray(codes, dtype=np.int64), coefficients)
    assert actual.tolist() == [units.exp(x, 32, 16) for x in codes]


def test_fourth_power_wrap_invalidates_cached_scan_for_other_coefficients() -> None:
    """At power three a mantissa of 15/8 gives base 16, whose fourth power wraps."""
    original = units.table("exp2")
    assert q1616_offset_exp_fourth_power_excludes_zero()
    changed = ((15 << 27, 0, 0), *original[1:])
    assert not _nonzero_interior(changed)
    assert q1616_offset_exp_fourth_power_excludes_zero()
