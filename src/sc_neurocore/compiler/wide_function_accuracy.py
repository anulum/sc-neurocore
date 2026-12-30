# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — High-precision reference for wide transcendental code measurements

"""Measure wide arithmetic against real values without rounding them to binary64 first."""

from __future__ import annotations

from decimal import Decimal, localcontext

from .wide_function_units import wide_program

# The reference uses an independently written decimal constant and recurrence.
_PI = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
)


def _circular_reference(argument: Decimal, *, cosine: bool) -> Decimal:
    pi2 = _PI * 2
    angle = argument % pi2
    if angle > _PI:
        angle -= pi2
    elif angle < -_PI:
        angle += pi2
    if cosine:
        angle += _PI / 2
    term = total = angle
    for n in range(1, 95):
        term *= -(angle * angle) / ((2 * n) * (2 * n + 1))
        total += term
        if abs(term) < Decimal("1e-90"):
            break
    return total


def _root_reference(argument: Decimal, *, square: bool) -> Decimal:
    if square:
        return argument.sqrt() if argument > 0 else Decimal(0)
    return (abs(argument).ln() / 3).exp().copy_sign(argument) if argument else Decimal(0)


def _reference(function: str, argument: Decimal, scale: int, low: int, high: int) -> Decimal:
    if function in {"sin", "cos"}:
        value = _circular_reference(argument, cosine=function == "cos")
    elif function in {"cbrt", "sqrt"}:
        value = _root_reference(argument, square=function == "sqrt")
    elif function == "cosh":
        magnitude = abs(argument)
        if magnitude >= 48:
            return Decimal(high)
        head = magnitude.exp()
        value = (head + 1 / head) / 2
    elif function == "log":
        if argument <= 0:
            return Decimal(low)
        value = argument.ln()
    elif function == "exprel":
        if argument >= 48:
            return Decimal(high)
        if argument == 0:
            value = Decimal(1)
        elif argument < -256:
            value = -1 / argument
        else:
            value = (argument.exp() - 1) / argument
    elif function in {"sigmoid", "tanh"}:
        magnitude = abs(argument)
        decay = magnitude * (2 if function == "tanh" else 1)
        tail = (-decay).exp() if decay < 256 else Decimal(0)
        if function == "tanh":
            value = ((1 - tail) / (1 + tail)).copy_sign(argument)
        else:
            value = (tail if argument < 0 else 1) / (1 + tail)
    elif argument >= 48:
        return Decimal(high)
    elif argument <= -120:
        return Decimal(0)
    else:
        value = argument.exp()
    return max(Decimal(low), min(Decimal(high), value * scale))


def wide_error_lsb(function: str, code: int, width: int, fraction: int) -> float:
    """Return absolute error in output LSB against a clipped Decimal reference.

    Parameters
    ----------
    function : {'cbrt', 'cos', 'cosh', 'exp', 'exprel', 'log', 'sigmoid', 'sin', 'sqrt', 'tanh'}
        Wide arithmetic unit.
    code, width, fraction : int
        Signed input code and its Q format.

    Returns
    -------
    float
        Absolute error with conversion to binary64 only after subtraction.
    """
    scale = 1 << fraction
    low, high = -(1 << (width - 1)), (1 << (width - 1)) - 1
    unit = wide_program(function, width, fraction)
    result = unit.evaluate(code)
    with localcontext() as context:
        context.prec = 96
        ideal = _reference(function, Decimal(code) / scale, scale, low, high)
        return float(abs(Decimal(result) - ideal))
