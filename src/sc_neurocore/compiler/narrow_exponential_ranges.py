# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Narrow structured exponential range proofs

"""Conservative code bounds from the narrow integer exponential programs."""

from collections.abc import Iterable
from functools import cache

import numpy as np
import numpy.typing as npt

from . import expr_lut_tables
from . import function_units as units
from .function_unit_ir import Program
from .function_unit_programs import program

_FRACTION = 16
_SCALE = 1 << _FRACTION
_RAIL = (1 << 31) - 1


@cache
def _q88_reference(function: str) -> tuple[Program, tuple[int, ...]]:
    """Keep the exhaustive integer image separate from the active program."""
    evaluate = units.exp if function == "exp" else units.exprel
    outputs = tuple(evaluate(code, 16, 8) for code in range(-32768, 32768))
    return program.__wrapped__(function, 16, 8), outputs


def q88_exponential_bounds(function: str, codes: tuple[int, int]) -> tuple[int, int]:
    """Bound a signed Q8.8 input interval by scanning its exact output codes.

    Parameters
    ----------
    function : {'exp', 'exprel'}
        Structured exponential unit.
    codes : tuple of int
        Inclusive signed input codes after narrowing.

    Returns
    -------
    tuple of int
        Smallest and largest result codes, or the full word on program drift.
    """
    if function not in {"exp", "exprel"} or not -32768 <= codes[0] <= codes[1] <= 32767:
        return (-32768, 32767)
    reference, outputs = _q88_reference(function)
    if program(function, 16, 8) != reference:
        return (-32768, 32767)
    cells = outputs[codes[0] + 32768 : codes[1] + 32769]
    return min(cells), max(cells)


@cache
def _reference_program(function: str) -> Program:
    """Build a separate copy so a changed cached output cannot reuse the proof."""
    return program.__wrapped__(function, 32, _FRACTION)


@cache
def _table_has_required_bounds() -> bool:
    """Check the mantissa and its eighth-scale subintervals before using them."""
    one = 1 << units.P
    table = units.table("exp2")
    eighth = len(table) // 8
    return (
        units.P == 30
        and one <= units._LOG2E_HIGH
        and units._LOG2E_LOW >= 0
        and all(a >= one and b >= 0 and c >= 0 and a + b + c <= 2 * one for a, b, c in table)
        and all(a + b + c <= 31 * one // 16 for a, b, c in table[: 7 * eighth])
        and table[7 * eighth][0] <= 31 * one // 16
        and all(a >= 33 * one // 32 for a, _, _ in table[eighth:])
    )


def _exp_output(mantissa: int, power: int) -> int:
    """Apply the shared exponential scaling and signed output saturation."""
    shift = power + _FRACTION - units.P
    if shift < -(units.P + 2):
        return 0
    if shift > 62 - (units.P + 1):
        return _RAIL
    return min(_RAIL, units.shift_round(mantissa, shift))


def narrow_exponential_bounds(function: str, codes: tuple[int, int]) -> tuple[int, int]:
    """Bound one Q16.16 structured exponential unit's inclusive codes.

    Parameters
    ----------
    function : {'exp', 'exprel'}
        Unit evaluated by the shared narrow integer program.
    codes : tuple of int
        Lowest and highest signed input code after narrowing.

    Returns
    -------
    tuple of int
        Conservative inclusive result bounds. An unsupported table returns
        the entire signed word so it cannot establish nonzero admission.
    """
    if (
        function not in {"exp", "exprel"}
        or not _table_has_required_bounds()
        or program(function, 32, _FRACTION) != _reference_program(function)
    ):
        return (-_RAIL - 1, _RAIL)
    low, high = codes
    low_power = units.exp_parts(low, _FRACTION)[0]
    if function == "exp":
        high_power = units.exp_parts(high, _FRACTION)[0]
        return (_exp_output(1 << units.P, low_power), _exp_output(2 << units.P, high_power))
    # The Q16.16 program selects its saturated large branch for k > 20.
    if low_power > 20:
        return (_RAIL, _RAIL)
    # At x <= -1 the magnitude of exp(x)-1 is at least 1/2. On the outer
    # middle interval it is at least 1/32. The origin series is at least
    # 1/2: z/2 and z^3/24 together subtract less than 1/2 at |z| < 1/8.
    # At x >= 1 the magnitude is at least one. The emitted ratio scales
    # these magnitudes by scale squared divided by the absolute input code.
    lower = _SCALE // 32
    if low <= -_SCALE:
        lower = min(lower, (_SCALE * _SCALE) // (-2 * low))
    if high >= _SCALE:
        lower = min(lower, (_SCALE * _SCALE) // high)
    return (lower, _RAIL)


def _nonzero_fourths(outputs: Iterable[int], fraction: int) -> bool:
    """Check wide addition followed by three left-associated signed products."""
    scale = 1 << fraction
    rail = 1 << (2 * fraction - 1)
    mask = 2 * rail - 1

    def multiply(left: int, right: int) -> int:
        """Truncate and wrap after every product."""
        return ((((left * right) >> fraction) + rail) & mask) - rail

    for output in outputs:
        base = scale + output
        if multiply(multiply(multiply(base, base), base), base) == 0:
            return False
    return True


def _exp_block(
    codes: npt.NDArray[np.int64], coefficients: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """Evaluate the Q16.16 reference on one block inside [-13, 12]."""
    # Match exp_parts and interpolate, including both truncations of the
    # quadratic. The reduced position has 9 index bits and 21 residual bits.
    product = codes * units._LOG2E_HIGH + ((codes * units._LOG2E_LOW) >> 31)
    power = product >> (_FRACTION + units.P)
    position = (product >> _FRACTION) & ((1 << units.P) - 1)
    index = position >> 21
    rest = position & ((1 << 21) - 1)
    a, b, c = coefficients
    slope = b[index] + ((c[index] * rest) >> 21)
    mantissa = a[index] + ((slope * rest) >> 21)

    # The shift ranges from -33 to +3. A rounded shift by 33 is zero
    # even at the upper mantissa bound of 2**31. Round before saturation.
    shift = power + _FRACTION - units.P
    right = np.maximum(-shift, 0)
    scaled = mantissa << np.maximum(shift, 0)
    rounded = (scaled + ((1 << right) >> 1)) >> right
    return np.asarray(np.minimum(rounded, _RAIL), dtype=np.int64)


@cache
def _nonzero_interior(table: tuple[tuple[int, int, int], ...]) -> bool:
    """Scan the exact reference in bounded blocks, including both joins."""
    coefficients = np.asarray(table, dtype=np.int64).T.copy()
    stop = 12 * _SCALE + 1
    block = 1 << 14
    for start in range(-13 * _SCALE, stop, block):
        codes = np.arange(start, min(start + block, stop), dtype=np.int64)
        base = _SCALE + _exp_block(codes, coefficients)
        value = base
        for _ in range(3):
            # The offset is wide. Only each shifted product wraps to int32.
            value = ((value * base) >> _FRACTION).astype(np.int32).astype(np.int64)
        if np.any(value == 0):
            return False
    return True


def finite_offset_exp_fourths(fraction: int, lowering: str) -> bool:
    """Check every possible exponential output of a finite grid.

    Parameters
    ----------
    fraction : int
        Half the signed word width, between 1 and 32.
    lowering : str
        Table lowering, or structured lowering for the Q8.8 image.

    Returns
    -------
    bool
        Whether all truncating fourth powers of one plus the output exclude zero.
    """
    if lowering == "lut-v1" and 1 <= fraction <= 32:
        return _nonzero_fourths(expr_lut_tables.exp_lut_entries(2 * fraction, fraction), fraction)
    if lowering != "v2" or fraction != 8:
        return False
    reference, outputs = _q88_reference("exp")
    return program("exp", 16, 8) == reference and _nonzero_fourths(outputs, 8)


def q1616_offset_exp_fourth_power_excludes_zero() -> bool:
    """Prove the truncating Q16.16 fourth power of one plus a structured exponential.

    Both constant tails must still refer to the original program on every
    call. Only the exhaustive reference computation is cached. Each signed
    product fits 64 bits before shifting and wrapping.
    """
    low, high = -13 * _SCALE, 12 * _SCALE
    return (
        units.P == units.B == 30
        and units.SEGMENT_BITS["exp2"] == 9
        and narrow_exponential_bounds("exp", (-_RAIL - 1, low)) == (0, 0)
        and narrow_exponential_bounds("exp", (high, _RAIL)) == (_RAIL, _RAIL)
        and _nonzero_interior(units.table("exp2"))
    )
