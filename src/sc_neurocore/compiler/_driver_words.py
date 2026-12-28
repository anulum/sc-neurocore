# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Host driver generation

"""Check the format of a generated driver and write its fixed-point words in C."""

from __future__ import annotations

_REGISTER_WIDTH = 32


def validate_driver_format(
    params: dict[str, int], *, base_address: int, data_width: int, fraction: int
) -> None:
    """Refuse a format that the 32-bit registers of a driver cannot carry.

    Parameters
    ----------
    params : dict[str, int]
        Parameter names and their register widths in bits.
    base_address : int
        Address of the first register.
    data_width : int
        Width of the neuron's words.
    fraction : int
        Fraction bits of the words.

    Raises
    ------
    ValueError
        If a width is outside 1 to 32 bits, the fraction leaves no sign bit or the
        address is negative.
    """
    if not 1 <= data_width <= _REGISTER_WIDTH:
        raise ValueError(
            f"data_width {data_width} is outside the supported range [1, {_REGISTER_WIDTH}]"
        )
    if not 0 <= fraction < data_width:
        raise ValueError(
            f"fraction {fraction} must satisfy 0 <= fraction < data_width ({data_width})"
        )
    if base_address < 0:
        raise ValueError(f"base_address {base_address} must be non-negative")
    for name, width in params.items():
        if not 1 <= width <= _REGISTER_WIDTH:
            raise ValueError(
                f"parameter {name!r} width {width} is outside the range [1, {_REGISTER_WIDTH}]"
            )


def c_word_functions(fits: str, encode: str, fraction: int) -> list[str]:
    """Write the C functions that check and encode a value.

    Parameters
    ----------
    fits : str
        Name of the function that tells whether a value has a word of a given width.
    encode : str
        Name of the function that returns the nearest word, the even one of two
        equally near. It is defined for values that fit 32 bits.
    fraction : int
        Fraction bits of the words.

    Returns
    -------
    list[str]
        Source lines. The functions need no mathematics library.
    """
    scale = f"{1 << fraction}.0"
    return [
        f"static inline int {fits}(double value, int width) {{",
        "    double limit = (double)(1ULL << (width - 1));",
        f"    double scaled = value * {scale};",
        "    /* At one bit the even endpoint is zero. At every wider width it is -limit. */",
        "    if (width == 1) return scaled > -1.5 && scaled <= 0.5;",
        "    return scaled >= -limit - 0.5 && scaled < limit - 0.5;",
        "}",
        "",
        f"static inline int32_t {encode}(double value) {{",
        f"    double scaled = value * {scale};",
        "    int32_t word = (int32_t)scaled;",
        "    double rest = scaled - (double)word;",
        "    if (rest > 0.5 || (rest == 0.5 && (word & 1) != 0)) return word + 1;",
        "    if (rest < -0.5 || (rest == -0.5 && (word & 1) != 0)) return word - 1;",
        "    return word;",
        "}",
    ]
