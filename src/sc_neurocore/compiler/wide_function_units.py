# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wide fixed-point transcendental function programs

"""Width-preserving roots, logarithm, exponential, activation and circular units.

Range-reduced Taylor polynomials run in signed Q56.72. Splitting operands
into 36-bit limbs keeps the rounded fixed-point products within 128 bits.
The external result alone is rounded to the caller's fixed-point format.
"""

from __future__ import annotations

from fractions import Fraction
from functools import cache
from math import factorial, isqrt

from .function_unit_ir import Program
from .magnitude_function_programs import build_bit_length, build_bounded_isqrt_with_remainder

FUNCTIONS = frozenset(
    {"cbrt", "cos", "cosh", "exp", "exprel", "log", "sigmoid", "sin", "sqrt", "tanh"}
)
_FRACTION = 72
_SCALE = 1 << _FRACTION
_LIMB = _FRACTION // 2
_EXP_LIMIT = 48


@cache
def _constants() -> tuple[Fraction, Fraction]:
    # ln(2) = 2 atanh(1/3); Machin's formula computes pi.
    ln2 = 2 * sum(
        (Fraction(1, (2 * k + 1) * 3 ** (2 * k + 1)) for k in range(80)),
        Fraction(0),
    )

    def atan_inverse(n: int) -> Fraction:
        return sum(
            (Fraction((-1) ** k, (2 * k + 1) * n ** (2 * k + 1)) for k in range(60)),
            Fraction(0),
        )

    pi = 16 * atan_inverse(5) - 4 * atan_inverse(239)
    return ln2, 2 * pi


def _qmul(p: Program, a: str, b: str) -> str:
    """Round the product of two reduced Q56.72 codes without a 144-bit product."""
    ah, al = p.shr(a, _LIMB), p.mask(a, _LIMB)
    bh, bl = p.shr(b, _LIMB), p.mask(b, _LIMB)
    cross = p.add(p.mul(ah, bl), p.mul(al, bh))
    carry = p.add(p.shr(p.mul(al, bl), _LIMB), p.const(1 << (_LIMB - 1)))
    return p.add(p.mul(ah, bh), p.shr(p.add(cross, carry), _LIMB))


def _horner(p: Program, arg: str, coefficients: tuple[int, ...]) -> str:
    result = p.const(coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        result = p.add(p.const(coefficient), _qmul(p, result, arg))
    return result


def _round_to_word(p: Program, value: str, fraction: int, width: int) -> str:
    shift = _FRACTION - fraction
    rounded = p.shr(p.add(value, p.const(1 << (shift - 1))), shift)
    upper = p.const((1 << (width - 1)) - 1)
    return p.select(p.lt(upper, rounded), upper, rounded)


def _reduce_exp(p: Program, code: str, fraction: int) -> tuple[str, str]:
    """Return the binary exponent and the reduced Q56.72 argument."""
    ln2, _ = _constants()
    limit = _EXP_LIMIT << fraction
    low, high = p.const(-limit), p.const(limit)
    clamped = p.select(p.lt(code, low), low, p.select(p.lt(high, code), high, code))
    estimate = p.mul(clamped, p.const(round(Fraction(1 << 60, 1) / ln2)))
    # k approximates the nearest multiple of ln(2); correct either boundary
    # against the accurate reduction so the Taylor input stays within ln(2)/2.
    k = p.shr(p.add(estimate, p.const(1 << (fraction + 59))), fraction + 60)
    step = p.const(round(ln2 * _SCALE))
    half_step = p.shr(step, 1)
    x = p.shl(clamped, _FRACTION - fraction)
    remainder = p.sub(x, p.mul(k, step))
    advance = p.lt(half_step, remainder)
    retreat = p.lt(remainder, p.neg(half_step))
    correction = p.sub(advance, retreat)
    k = p.add(k, correction)
    remainder = p.sub(remainder, p.mul(correction, step))
    return k, remainder


def _exp_parts(p: Program, code: str, fraction: int) -> tuple[str, str]:
    """Return the power of two and Q56.72 mantissa before output rounding."""
    k, remainder = _reduce_exp(p, code, fraction)
    coefficients = tuple(round(Fraction(_SCALE, factorial(i))) for i in range(24))
    return k, _horner(p, remainder, coefficients)


def _scale_exp(p: Program, k: str, mantissa: str, width: int, fraction: int, *, zero: str) -> str:
    """Round a positive Q56.72 mantissa and binary exponent to a signed word."""
    scale = p.add(k, p.const(fraction))
    # For scale < -1 the output rounds to zero. Above the word boundary it
    # saturates. Clamp both unused shifts before the eager select evaluates.
    under = p.lt(scale, p.const(-1))
    over = p.lt(p.const(width - 1), scale)
    shift = p.select(
        under,
        p.const(_FRACTION + 1),
        p.select(over, p.const(_FRACTION - width + 1), p.sub(p.const(_FRACTION), scale)),
    )
    half = p.shl_var(p.const(1), p.sub(shift, p.const(1)))
    rounded = p.shr_var(p.add(mantissa, half), shift)
    maximum = p.const((1 << (width - 1)) - 1)
    saturated = p.select(p.lt(maximum, rounded), maximum, rounded)
    return p.select(under, zero, p.select(over, maximum, saturated))


def _exp(p: Program, code: str, width: int, fraction: int) -> str:
    zero = p.const(0)
    k, mantissa = _exp_parts(p, code, fraction)
    return _scale_exp(p, k, mantissa, width, fraction, zero=zero)


def _cosh(p: Program, code: str, width: int, fraction: int) -> str:
    """Align the paired exponentials and round their half-sum once."""
    zero = p.const(0)
    magnitude = p.select(p.lt(code, zero), p.neg(code), code)
    k, reduced = _reduce_exp(p, magnitude, fraction)
    squared = _qmul(p, reduced, reduced)
    even_series = tuple(round(Fraction(_SCALE, factorial(2 * i))) for i in range(12))
    odd_series = tuple(round(Fraction(_SCALE, factorial(2 * i + 1))) for i in range(12))
    even = _horner(p, squared, even_series)
    odd = _qmul(p, reduced, _horner(p, squared, odd_series))

    # Align exp(-abs(x)) with exp(abs(x)). The negative exponential's
    # mantissa is below 2**73, so shifting it by 74 or more rounds to zero.
    shift = p.shl(k, 1)
    limit = p.const(_FRACTION + 2)
    shift = p.select(p.lt(limit, shift), limit, shift)
    half = p.shr(p.shl_var(p.const(1), shift), 1)
    tail = p.shr_var(p.add(p.sub(even, odd), half), shift)
    mantissa = p.add(p.add(even, odd), tail)
    return _scale_exp(p, k, mantissa, width, fraction - 1, zero=zero)


def _scaled_positive_quotient(
    p: Program, numerator: str, divisor: str, shift: str, width: int
) -> str:
    """Round a scaled ratio without shifting an operand past the signed word."""
    zero = p.const(0)
    one = p.const(1)
    rail = p.const((1 << (width - 1)) - 1)
    down = p.lt(shift, zero)
    left = p.select(down, zero, shift)
    right = p.select(down, p.neg(shift), zero)

    # Both factors fit a 64-bit unsigned magnitude. Their product is below
    # 2**126 because the output rail is strictly below 2**63.
    rail_product = p.mul(rail, divisor)
    saturates = p.select(down, zero, p.lt(p.shr_var(rail_product, left), numerator))
    # A shifted divisor of at least 2**126 rounds a numerator below 2**73
    # to zero. Substitute a small divisor and zero the numerator before
    # evaluating either shift, including in unused branches of the program.
    divisor_overflows = p.lt(p.shr_var(p.const((1 << 126) - 1), right), divisor)
    discard_numerator = p.select(saturates, one, divisor_overflows)
    safe_numerator = p.select(discard_numerator, zero, numerator)
    dividend = p.shl_var(safe_numerator, left)
    denominator = p.shl_var(p.select(divisor_overflows, one, divisor), right)
    rounded = p.div(p.add(dividend, p.shr(denominator, 1)), denominator)
    clipped = p.select(p.lt(rail, rounded), rail, rounded)
    return p.select(saturates, rail, clipped)


def _exprel(p: Program, code: str, width: int, fraction: int) -> str:
    """Evaluate the relative exponential with a continuous origin and safe rails."""
    zero = p.const(0)
    one = p.const(1)
    negative = p.lt(code, zero)
    magnitude = p.select(negative, p.neg(code), code)
    near = p.le(magnitude, p.const((1 << fraction) // 2))
    reduced = p.shl(p.select(near, code, zero), _FRACTION - fraction)
    coefficients = tuple(round(Fraction(_SCALE, factorial(i + 1))) for i in range(24))
    series = _round_to_word(p, _horner(p, reduced, coefficients), fraction, width)

    # Outside the central interval, form exp(x)-1 before narrowing the
    # result. On the positive side keep the factor 2**k outside the
    # subtraction. On the negative side subtract the small exponential from one.
    k, mantissa = _exp_parts(p, code, fraction)
    negative_k = p.neg(k)
    small_shift = p.select(p.lt(negative_k, one), one, negative_k)
    small_half = p.shl_var(one, p.sub(small_shift, one))
    small_exp = p.shr_var(p.add(mantissa, small_half), small_shift)
    # Guard the unused case k < 0 so the unit subtraction cannot overflow.
    positive_k = p.select(p.lt(k, zero), zero, k)
    scaled_one = p.shr_var(p.const(_SCALE), positive_k)
    difference = p.select(negative, p.sub(p.const(_SCALE), small_exp), p.sub(mantissa, scaled_one))
    numerator = p.select(near, zero, difference)
    divisor = p.select(p.eq(magnitude, zero), one, magnitude)
    shift = p.add(p.select(negative, zero, positive_k), p.const(2 * fraction - _FRACTION))
    ratio = _scaled_positive_quotient(p, numerator, divisor, shift, width)
    # Even Q64.0 saturates by x = 48, irrespective of the original denominator.
    rail = p.const((1 << (width - 1)) - 1)
    far = p.select(p.le(p.const(_EXP_LIMIT << fraction), code), rail, ratio)
    return p.select(near, series, far)


def _rounded_ratio(
    p: Program, numerator: str, divisor: str, fraction: int, *, leading_bits: int
) -> str:
    """Round a nonnegative quotient using a first shift bounded by the caller."""
    half = p.shr(divisor, 1)
    leading = min(fraction, leading_bits)
    dividend = p.shl(numerator, leading)
    if leading == fraction:
        return p.div(p.add(dividend, half), divisor)
    quotient = p.div(dividend, divisor)
    remainder = p.sub(dividend, p.mul(quotient, divisor))
    # Continue from the exact remainder so rounding occurs only once.
    remaining = fraction - leading
    low = p.div(p.add(p.shl(remainder, remaining), half), divisor)
    return p.add(p.shl(quotient, remaining), low)


def _activation(p: Program, code: str, width: int, fraction: int, *, tanh: bool) -> str:
    """Evaluate sigmoid or tanh through a decaying exponential and one final rounding."""
    negative = p.lt(code, p.const(0))
    reflected = p.select(negative, code, p.neg(code))
    k, mantissa = _exp_parts(p, p.shl(reflected, int(tanh)), fraction)
    shift = p.neg(k)
    half = p.shr(p.shl_var(p.const(1), shift), 1)
    tail = p.shr_var(p.add(mantissa, half), shift)
    one = p.const(_SCALE)
    numerator = p.sub(one, tail) if tanh else p.select(negative, tail, one)
    # The numerator is at most 2**72. A 54-bit shift leaves room for rounding.
    rounded = _rounded_ratio(p, numerator, p.add(one, tail), fraction, leading_bits=54)
    rail = p.const((1 << (width - 1)) - 1)
    positive = p.select(p.lt(rail, rounded), rail, rounded)
    return p.select(negative, p.neg(rounded), positive) if tanh else positive


def _log(p: Program, code: str, width: int, fraction: int) -> str:
    """Evaluate the natural logarithm with the signed minimum for nonpositive inputs."""
    positive = p.lt(p.const(0), code)
    argument = p.select(positive, code, p.const(1))
    lead = p.sub(build_bit_length(p, argument), p.const(1))
    one = p.const(1 << 63)
    mantissa = p.shl_var(argument, p.sub(p.const(63), lead))
    # Fold Q63 into [sqrt(1/2), sqrt(2)]. The initial shift adds at least
    # one trailing zero, so halving the folded mantissa is exact.
    fold = p.le(p.const(isqrt(2 << 126) + 1), mantissa)
    mantissa = p.select(fold, p.shr(mantissa, 1), mantissa)
    exponent = p.sub(p.add(lead, fold), p.const(fraction))
    delta = p.sub(mantissa, one)
    magnitude = p.select(fold, p.neg(delta), delta)
    # The reduced numerator is below 2**62. Extract 64 bits before
    # shifting the remainder to complete the rounded Q56.72 ratio.
    ratio = _rounded_ratio(p, magnitude, p.add(mantissa, one), _FRACTION, leading_bits=64)
    reduced = p.select(fold, p.neg(ratio), ratio)
    coefficients = tuple(round(Fraction(2 * _SCALE, 2 * k + 1)) for k in range(14))
    residual = _qmul(p, reduced, _horner(p, _qmul(p, reduced, reduced), coefficients))
    ln2, _ = _constants()
    value = p.add(p.mul(exponent, p.const(round(ln2 * _SCALE))), residual)
    rounded = _round_to_word(p, value, fraction, width)
    lower = p.const(-(1 << (width - 1)))
    return p.select(positive, p.select(p.lt(rounded, lower), lower, rounded), lower)


def _cube_root_digit(p: Program, magnitude: str, offset: int) -> str:
    """Read three bits of the radicand, including its implicit fractional padding."""
    if offset >= 0:
        return p.mask(p.shr(magnitude, offset), 3)
    if offset > -3:
        return p.mask(p.shl(magnitude, -offset), 3)
    return p.const(0)


def _split_less(p: Program, left: tuple[str, str], right: tuple[str, str]) -> str:
    """Compare unsigned integers represented by high and low limbs."""
    high_left, low_left = left
    high_right, low_right = right
    return p.select(
        p.eq(high_left, high_right), p.lt(low_left, low_right), p.lt(high_left, high_right)
    )


def _cube_rounding_threshold(p: Program, root: str, square: str) -> str:
    """Return ceil((root + 1/2)**3 - root**3) without widening the square."""
    three_root = p.mul(root, p.const(3))
    whole = p.add(p.add(square, p.shr(square, 1)), p.shr(three_root, 2))
    eighths = p.add(p.shl(p.mask(square, 1), 2), p.shl(p.mask(three_root, 2), 1))
    return p.add(whole, p.shr(p.add(eighths, p.const(8)), 3))


def _cbrt(p: Program, code: str, width: int, fraction: int) -> str:
    """Round the signed cube root using the exact integer radicand and remainder."""
    zero, one, three = p.const(0), p.const(1), p.const(3)
    negative = p.lt(code, zero)
    magnitude = p.select(negative, p.neg(code), code)
    root = square = remainder_high = remainder_low = zero
    # The output magnitude cubed is abs(code) * 2**(2*fraction).
    # Bring down one base-eight digit per root bit, without materialising
    # the full radicand. Keep the remainder in base 2**64 limbs.
    digits = (width + 2 * fraction + 2) // 3
    for index in range(digits - 1, -1, -1):
        digit = _cube_root_digit(p, magnitude, 3 * index - 2 * fraction)
        next_low = p.add(p.shl(remainder_low, 3), digit)
        remainder_high = p.add(p.shl(remainder_high, 3), p.shr(next_low, 64))
        remainder_low = p.mask(next_low, 64)
        doubled = p.shl(root, 1)
        doubled_square = p.shl(square, 2)
        # The difference (doubled+1)**3 - doubled**3 is
        # 3*doubled_square + 3*doubled + 1. Multiply the square in limbs.
        trial_low_raw = p.add(
            p.mul(p.mask(doubled_square, 64), three), p.add(p.mul(doubled, three), one)
        )
        trial = (
            p.add(p.mul(p.shr(doubled_square, 64), three), p.shr(trial_low_raw, 64)),
            p.mask(trial_low_raw, 64),
        )
        too_large = _split_less(p, (remainder_high, remainder_low), trial)
        take = p.sub(one, too_large)
        sub_high = p.select(take, trial[0], zero)
        sub_low = p.select(take, trial[1], zero)
        borrow = p.lt(remainder_low, sub_low)
        remainder_high = p.sub(remainder_high, p.add(sub_high, borrow))
        remainder_low = p.mask(p.sub(remainder_low, sub_low), 64)
        root = p.add(doubled, take)
        square = p.add(doubled_square, p.select(take, p.add(p.shl(doubled, 1), one), zero))
    threshold = _cube_rounding_threshold(p, root, square)
    below_half = _split_less(
        p, (remainder_high, remainder_low), (p.shr(threshold, 64), p.mask(threshold, 64))
    )
    rounded = p.add(root, p.sub(one, below_half))
    rail = p.const((1 << (width - 1)) - 1)
    return p.select(negative, p.neg(rounded), p.select(p.lt(rail, rounded), rail, rounded))


def _sqrt(p: Program, code: str, width: int, fraction: int) -> str:
    """Round the exact square root of the radicand; a negative input gives zero."""
    zero = p.const(0)
    # The output squared is code * 2**fraction, below 2**126 for every format.
    radicand = p.shl(p.select(p.lt(code, zero), zero, code), fraction)
    top_pair = (width - 2 + fraction) // 2 * 2
    root, remainder = build_bounded_isqrt_with_remainder(p, radicand, top_pair, use_borrow=True)
    # (root + 1/2)**2 is root**2 + root + 1/4, so a larger integer remainder rounds up.
    # Even the largest code of Q1.(width-1) leaves a remainder equal to the root, and
    # the result stays inside the word without clipping.
    return p.add(root, p.lt(root, remainder))


def _turns(p: Program, code: str, fraction: int) -> str:
    _, tau = _constants()
    coefficient = round(Fraction(1 << (_FRACTION + 64 - fraction), 1) / tau)
    high, low = divmod(coefficient, 1 << 64)
    high_high, high_low = divmod(high, 1 << _LIMB)
    # Only the low 72 bits of code * high affect the phase. Reducing one
    # operand per limb avoids an overflow for formats with small fractions.
    high_product = p.add(
        p.mul(code, p.const(high_low)),
        p.shl(p.mul(p.mask(code, _LIMB), p.const(high_high)), _LIMB),
    )
    scaled_low = p.shr(p.mul(code, p.const(low)), 64)
    return p.mask(p.add(high_product, scaled_low), _FRACTION)


def _circular(p: Program, code: str, width: int, fraction: int, *, cosine: bool) -> str:
    _, tau = _constants()
    phase = _turns(p, code, fraction)
    quadrant = p.shr(p.add(phase, p.const(_SCALE // 8)), _FRACTION - 2)
    residual = p.sub(phase, p.shl(quadrant, _FRACTION - 2))
    radians = _qmul(p, residual, p.const(round(tau * _SCALE)))
    squared = _qmul(p, radians, radians)
    sine = tuple(round(Fraction((-1) ** k * _SCALE, factorial(2 * k + 1))) for k in range(11))
    cosine_series = tuple(round(Fraction((-1) ** k * _SCALE, factorial(2 * k))) for k in range(12))
    odd = _qmul(p, radians, _horner(p, squared, sine))
    even = _horner(p, squared, cosine_series)
    rotated = p.add(quadrant, p.const(int(cosine)))
    magnitude = p.select(p.mask(rotated, 1), even, odd)
    result = p.select(p.mask(p.shr(rotated, 1), 1), p.neg(magnitude), magnitude)
    return _round_to_word(p, result, fraction, width)


@cache
def wide_program(function: str, data_width: int, fraction: int) -> Program:
    """Build a checked 128-bit program for an original-width v2 function call.

    Parameters
    ----------
    function : {'cbrt', 'cos', 'cosh', 'exp', 'exprel', 'log', 'sigmoid', 'sin', 'sqrt', 'tanh'}
        Arithmetic unit to emit or evaluate.
    data_width, fraction : int
        Signed output width in [32, 64] and a fractional width below it.

    Returns
    -------
    Program
        One-input program that returns the rounded, saturated output code.

    Raises
    ------
    ValueError
        If the function or fixed-point format is unsupported.
    """
    if function not in FUNCTIONS:
        raise ValueError(f"no wide v2 unit for {function!r}")
    if not 32 <= data_width <= 64 or not 0 <= fraction < data_width:
        raise ValueError(f"invalid wide v2 format: {data_width} bits with {fraction} fractional")
    p = Program(word_bits=128)
    code = p.input()
    if function == "cbrt":
        p.output = _cbrt(p, code, data_width, fraction)
    elif function == "cosh":
        p.output = _cosh(p, code, data_width, fraction)
    elif function == "exp":
        p.output = _exp(p, code, data_width, fraction)
    elif function == "exprel":
        p.output = _exprel(p, code, data_width, fraction)
    elif function == "log":
        p.output = _log(p, code, data_width, fraction)
    elif function in {"sigmoid", "tanh"}:
        p.output = _activation(p, code, data_width, fraction, tanh=function == "tanh")
    elif function == "sqrt":
        p.output = _sqrt(p, code, data_width, fraction)
    else:
        p.output = _circular(p, code, data_width, fraction, cosine=function == "cos")
    return p
