# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Encoded range bounds for wide exponential functions

"""Bound wide exponential code outputs using rational function envelopes."""

import hashlib
import json
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor

from .function_unit_ir import Program
from .function_unit_programs import program
from .wide_function_units import wide_program

# The finite Taylor sum through term 3 gives the lower bound on e.
# The sum through term 6 plus a geometric upper bound on its tail is < 87/32.
_E_LOWER = Fraction(8, 3)
_E_UPPER = Fraction(87, 32)
_LIMIT = 64


@lru_cache(maxsize=16)
def _reference_program(function: str, width: int, fraction: int) -> Program:
    """Keep a separate reference independent of both levels of program caching."""
    return wide_program.__wrapped__(function, width, fraction)


def _exp_lower(argument: Fraction) -> Fraction:
    """Lower-bound the exact exponential using an integer argument below x."""
    exponent = floor(argument)
    if exponent < -_LIMIT:
        return Fraction(0)
    if exponent < 0:
        return _E_UPPER**exponent
    return _E_LOWER ** min(exponent, _LIMIT)


def _exp_upper(argument: Fraction) -> Fraction:
    """Upper-bound the exact exponential for x below the clipping cutoff."""
    exponent = ceil(argument)
    if exponent <= 0:
        return _E_LOWER ** max(exponent, -_LIMIT)
    return _E_UPPER**exponent


def _exprel_lower(argument: Fraction) -> Fraction:
    """Lower-bound the relative exponential, which increases with x."""
    if argument <= 0:
        return 1 / (1 - argument)
    limited = min(argument, Fraction(_LIMIT))
    return max(Fraction(1), (_exp_lower(limited) - 1) / limited)


def _exprel_upper(argument: Fraction) -> Fraction:
    """Upper-bound the relative exponential using the integral on [0, 1]."""
    if argument < 0:
        return min(Fraction(1), -1 / argument)
    return _exp_upper(argument)


def wide_exponential_bounds(
    function: str, codes: tuple[int, int], width: int, fraction: int
) -> tuple[int, int]:
    """Bound a wide exponential unit's inclusive code outputs.

    Parameters
    ----------
    function : {'exp', 'exprel'}
        Unit whose monotone mathematical reference is bounded.
    codes : tuple of int
        Lowest and highest signed input code after narrowing.
    width, fraction : int
        Supported wide v2 word geometry.

    Returns
    -------
    tuple of int
        The enclosing integer bounds after clipping and the documented
        one-output-LSB error allowance for the shared wide program.
    """
    scale = 1 << fraction
    rail = (1 << (width - 1)) - 1
    if function not in {"exp", "exprel"} or program(
        function, width, fraction
    ) != _reference_program(function, width, fraction):
        return (-rail - 1, rail)
    low, high = (Fraction(code, scale) for code in codes)
    lower = _exp_lower(low) if function == "exp" else _exprel_lower(low)
    if high >= _LIMIT:
        upper = rail
    else:
        reference = _exp_upper(high) if function == "exp" else _exprel_upper(high)
        upper = min(rail, floor(reference * scale) + 1)
    return (max(0, min(rail, ceil(lower * scale)) - 1), upper)


def q3232_offset_exp_fourth_power_excludes_zero() -> bool:
    """Check the Q32.32 tails and bind the exhaustive middle to its exact exp program.

    The generated truncating kernel for ``(1 + exp(I)) ** 4`` has no zero
    on the inclusive interval [5, 22] (73,014,444,033 input codes). The
    guide describes the replay. A change to any opcode, constant, table,
    output or intermediate width invalidates that finite result.
    """
    unit = program("exp", 64, 32)
    encoded = json.dumps(asdict(unit), sort_keys=True, separators=(",", ":")).encode()
    expected = "009a5a6476f717941f40ffbea66a91c5321167ba2dd0bda2ee00385b0749d76b"
    if hashlib.sha256(encoded).hexdigest() != expected:
        return False

    scale, rail = 1 << 32, (1 << 63) - 1
    below = wide_exponential_bounds("exp", (-rail - 1, 5 * scale), 64, 32)
    above = wide_exponential_bounds("exp", (22 * scale, rail), 64, 32)

    def fourth_power(code: int) -> int:
        """Replay the three narrowing products for one saturated exponential."""
        base = scale + code
        value = base
        for _ in range(3):
            shifted = (value * base) >> 32
            value = ((shifted + rail + 1) % (1 << 64)) - rail - 1
        return value

    # Before the first wrap, truncation cannot increase any power above
    # its real value. At the other end check both possible output codes.
    return (
        below[0] >= 0
        and (scale + below[1]) ** 4 < (rail + 1) * scale**3
        and rail - 1 <= above[0] <= above[1] == rail
        and all(fourth_power(code) != 0 for code in (rail - 1, rail))
    )
