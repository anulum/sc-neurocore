# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wide fixed-point kernel arithmetic

"""Render the 128-bit arithmetic helpers for kernels with 33–64 bit states."""

from ..verilog_compiler_config import Q88


def wide_c_preamble(q: Q88, word: str) -> list[str]:
    """Return the C arithmetic helpers for the chosen word storage and rounding."""
    dw, fraction = q.data_width, q.fraction
    limit = 1 << (dw - 1)
    rounding = q.rounding == "nearest" and fraction > 0
    bias = 1 << (fraction - 1) if rounding else 0
    wrap_bias = (
        "    product = sc_wrap(sc_signed((uword)product + (product < 0 ? HALF_BIAS - 1 : HALF_BIAS)), WIDE_BITS);"
        if rounding
        else ""
    )
    exact_bias = (
        "    product += (a < 0) != (b < 0) && a != 0 && b != 0 ? HALF_BIAS - 1 : HALF_BIAS;"
        if rounding
        else ""
    )
    return f"""#include <stdint.h>

typedef __int128 sword;
typedef unsigned __int128 uword;
#define FRAC_BITS {fraction}
#define WORD_BITS {dw}
#define WIDE_BITS {2 * dw}
#define MAX_VAL ((sword){limit - 1}LL)
#define MIN_VAL (-MAX_VAL - 1)
#define HALF_BIAS ((uword){bias}ULL)

static inline sword sc_signed(uword x) {{
    return x > (((uword)1 << 127) - 1) ? -1 - (sword)~x : (sword)x;
}}

static inline sword sc_wrap(sword x, int bits) {{
    if (bits >= 128) {{ return x; }}
    uword sign = (uword)1 << (bits - 1);
    uword mask = (sign << 1) - 1;
    uword v = (uword)x & mask;
    return sc_signed((v & sign) != 0 ? v | ~mask : v);
}}

static inline sword sc_sdiv128(sword dividend, sword divisor) {{
    sword minimum = sc_signed((uword)1 << 127);
    if (dividend == minimum && divisor == -1) {{ return minimum; }}
    return dividend / divisor;
}}

static inline {word} sat(sword x) {{
    return ({word})(x > MAX_VAL ? MAX_VAL : x < MIN_VAL ? MIN_VAL : x);
}}

static inline {word} fxmul(sword a, sword b) {{
    sword product = sc_wrap(sc_signed((uword)a * (uword)b), WIDE_BITS);
{wrap_bias}
    return ({word})sc_wrap(product >> FRAC_BITS, WORD_BITS);
}}

static inline sword fxmul_exact(sword a, sword b) {{
    uword product = (uword)a * (uword)b;
{exact_bias}
    return sc_wrap(sc_signed(product >> FRAC_BITS), WORD_BITS);
}}

static inline {word} fxmod(sword value, sword period) {{
    sword remainder = sc_wrap(value, WORD_BITS) % period;
    return ({word})(remainder < 0 ? remainder + period : remainder);
}}

""".splitlines()


def wide_rust_preamble(q: Q88, word: str) -> list[str]:
    """Return Rust helpers with the same wrapping and saturation as the hardware."""
    dw, fraction = q.data_width, q.fraction
    limit = 1 << (dw - 1)
    rounding = q.rounding == "nearest" and fraction > 0
    bias = 1 << (fraction - 1) if rounding else 0
    wrap_bias = (
        "    product = sc_wrap(product.wrapping_add(if product < 0 { HALF_BIAS as i128 - 1 } else { HALF_BIAS as i128 }), WIDE_BITS);"
        if rounding
        else ""
    )
    exact_bias = (
        "    product = product.wrapping_add(if (a < 0) != (b < 0) && a != 0 && b != 0 { HALF_BIAS - 1 } else { HALF_BIAS });"
        if rounding
        else ""
    )
    mut = "mut " if rounding else ""
    return f"""const FRAC_BITS: u32 = {fraction};
const WORD_BITS: u32 = {dw};
const WIDE_BITS: u32 = {2 * dw};
const MAX_VAL: i128 = {limit - 1};
const MIN_VAL: i128 = -MAX_VAL - 1;
const HALF_BIAS: u128 = {bias};

fn sc_wrap(x: i128, bits: u32) -> i128 {{
    if bits >= 128 {{ return x; }}
    let shift = 128 - bits;
    x.wrapping_shl(shift) >> shift
}}

fn sat(x: i128) -> {word} {{
    x.clamp(MIN_VAL, MAX_VAL) as {word}
}}

fn fxmul(a: i128, b: i128) -> {word} {{
    let {mut}product = sc_wrap(a.wrapping_mul(b), WIDE_BITS);
{wrap_bias}
    sc_wrap(product >> FRAC_BITS, WORD_BITS) as {word}
}}

fn fxmul_exact(a: i128, b: i128) -> i128 {{
    let {mut}product = (a as u128).wrapping_mul(b as u128);
{exact_bias}
    sc_wrap((product >> FRAC_BITS) as i128, WORD_BITS)
}}

fn fxmod(value: i128, period: i128) -> {word} {{
    let remainder = sc_wrap(value, WORD_BITS) % period;
    (if remainder < 0 {{ remainder + period }} else {{ remainder }}) as {word}
}}

""".splitlines()
