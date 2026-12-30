# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bit-true simulation kernel

"""Bit-true fixed-point simulation kernels for the equation compiler.

The generated C / Rust reproduces the exact two's-complement arithmetic of the
Verilog RTL (see :mod:`sc_neurocore.compiler.verilog_compiler`): wrap-truncate
fixed-point multiply, saturating (or wrapping) commit of every integration
method the RTL lowers (explicit Euler, discrete map, classical RK4, exponential
Euler, Gauss–Seidel, and macro steps of sub-stepped crossing models),
positive-period modulo, and transcendental look-up tables with the RTL's index
arithmetic — all lowered by :mod:`sc_neurocore.compiler.c_fixed_emitter`.

Two entry points:

* :func:`generate_bittrue_kernel` — a lightweight kernel from a bare
  ``{state_var: derivative}`` mapping. It advances each variable by one
  unit-``dt`` explicit-Euler step (``next = sat(reg + dt·f)`` with ``dt = 1``);
  free identifiers and, if referenced, the input current become step arguments.
  This form has no per-instance input/threshold contract, so it exercises the
  bit-true *primitives* rather than a whole neuron.
* :func:`generate_bittrue_kernel_from_neuron` — a full per-neuron kernel that is
  **bit-for-bit identical to the Verilog produced by**
  :func:`sc_neurocore.compiler.verilog_compiler.compile_to_verilog`: same dt,
  threshold, reset rules, parameter encoding and single ``I`` input. That
  identity is checked, not proven, by the iverilog co-simulation in
  ``tests/test_bit_true_cosim_bit_true_cosim.py``, which drives the compiled
  RTL and this kernel with the same stimulus and asserts equal per-cycle state
  traces: it holds for the stimuli and models tested.
"""

from __future__ import annotations

import math
import re

from ...hdl_gen._ident import HardwareNameRefused, equation_ident, sanitize_ident
from ...neurons.equation_builder import EquationNeuron
from .. import expr_lut_tables
from ..c_fixed_emitter import (
    _emit_neuron_expr,
    emit_c_fixed_expr,
    kernel_accumulator_type,
    kernel_integer_literal,
    signed_q,
    validate_kernel_geometry,
)
from ..equation_lowering import prepare_neuron
from ..function_unit_ir import TABLE_PREFIX
from ..lut_accuracy import GEOMETRY
from ..verilog_compiler_config import FUNCTION_LOWERINGS, Q88
from .kernel_threshold import _lower_threshold
from .wide_kernel_preamble import wide_c_preamble, wide_rust_preamble

_NATIVE_WIDTHS = frozenset({8, 16, 32, 64})


def _ctype(data_width: int) -> str:
    """C integer type name holding a ``data_width``-bit word (native or widened)."""
    if data_width in _NATIVE_WIDTHS:
        return f"int{data_width}_t"
    return "int32_t" if data_width <= 32 else "int64_t"


def _rtype(data_width: int) -> str:
    """Rust integer type name holding a ``data_width``-bit word (native or widened)."""
    if data_width in _NATIVE_WIDTHS:
        return f"i{data_width}"
    return "i32" if data_width <= 32 else "i64"


def c_word_type(data_width: int) -> str:
    """Return the C integer type the kernel uses for a ``data_width``-bit word.

    Harnesses that drive a generated kernel (per-step input words, decoded
    state reads) must pass and read exactly this type; it is the type of the
    ``I_t`` step argument and of every ``<state>_out`` field.
    """
    return _ctype(data_width)


BIT_TRUE_ARITHMETIC_SCHEMA_VERSION = "sc-neurocore.bit-true-arithmetic.v1"


def kernel_arithmetic_contract(
    *,
    data_width: int = 16,
    fraction: int = 8,
    overflow: str = "saturate",
    rounding: str = "truncate",
    method: str = "euler",
    function_lowering: str = "v2",
    random_draws: tuple[int, int] | None = None,
    random_precision: str = "standard",
) -> dict[str, object]:
    """State the fixed-point arithmetic a generated neuron kernel performs.

    The description is derived from the same configuration checks the
    generator applies, so it cannot drift from what
    :func:`generate_bittrue_kernel_from_neuron` emits: value encoding,
    multiply width collapse and product rounding, accumulate overflow
    handling, division and modulo lowering, look-up-table geometry for the
    transcendental vocabulary, and the threshold / reset / output sequencing
    of the RTL ``always`` block the kernel mirrors.

    Parameters
    ----------
    data_width, fraction : int
        Fixed-point word geometry (``Q<data_width - fraction>.<fraction>``
        in the Studio label convention, ``Q8.8`` = 16 bits).
    overflow : str
        ``"saturate"`` or ``"wrap"`` (the accumulate commit policy).
    rounding : str
        ``"truncate"`` or ``"nearest"`` (the multiply product policy).
    method : str
        ``"euler"`` (``next = commit(reg + fxmul(f, dt_q))``), ``"map"``
        (``next = commit(f)``), ``"rk4"`` (four wrapped stages),
        ``"exp_euler"`` or ``"gauss_seidel"``; ``state_update`` states each.
    function_lowering : str
        ``"v2"`` (integer function units) or ``"lut-v1"`` (look-up tables): the
        lowering whose transcendentals are described.
    random_precision : str
        ``"standard"`` or ``"exact"``: the ``randn()`` lowering described.
    random_draws : tuple of int, optional
        ``(seed, stream)`` of a neuron that calls ``rand``, ``randn`` or
        ``poisson``; ``None`` when it draws nothing.

    Returns
    -------
    dict
        Path-free, JSON-portable statement of the arithmetic.

    Raises
    ------
    ValueError
        For a geometry, mode or method the kernel does not mirror, with the
        same message the generator would raise.

    """
    if function_lowering not in FUNCTION_LOWERINGS:
        raise ValueError(f"unknown function_lowering {function_lowering!r}")
    q = Q88(
        data_width=data_width,
        fraction=fraction,
        overflow=overflow,
        rounding=rounding,
        function_lowering=function_lowering,
    )
    _validate_modes(q)
    if method not in KERNEL_METHODS:
        raise ValueError(
            "bit-true neuron kernel currently supports method "
            f"{', '.join(repr(m) for m in KERNEL_METHODS)}, got {method!r}"
        )
    validate_kernel_geometry(q)
    max_word = (1 << (data_width - 1)) - 1
    min_word = -(1 << (data_width - 1))
    scale = 1 << fraction
    if rounding == "nearest" and fraction > 0:
        multiply = (
            f"product wrapped to {2 * data_width} bits, biased by half a unit "
            f"(2**{fraction - 1}, minus one for a negative product) and wrapped again, "
            f"then arithmetic shift right by {fraction} and wrap to {data_width} bits"
        )
    else:
        multiply = (
            f"product wrapped to {2 * data_width} bits, arithmetic shift right by "
            f"{fraction} (truncation towards negative infinity), wrap to {data_width} bits"
        )
    if overflow == "wrap":
        commit = f"two's-complement wrap of the sum to {data_width} bits"
    else:
        commit = f"saturation of the sum to [{min_word}, {max_word}]"
    if method == "map":
        update = f"next = commit(f(state)); commit = {commit}"
    elif method == "exp_euler":
        update = (
            "d = wrap((f(state) * dt) * exprel(A(state) * dt)) evaluated as one expression, "
            f"A the symbolic Jacobian; next = commit(reg + d); commit = {commit}"
        )
    elif method == "gauss_seidel":
        update = (
            "in declaration order d = fxmul(f(state), dt_q), each later variable reading "
            f"the earlier ones at their committed next value; next = commit(reg + d); "
            f"commit = {commit}"
        )
    elif method == "rk4":
        update = (
            "k_i = wrap(f(s_i)) to the word; s_1 = wrap(reg + narrow(k_1 * enc(dt/2))), "
            "s_2 likewise from k_2, s_3 = wrap(reg + narrow(k_3 * enc(dt))); "
            "d = narrow((k_1 + 2 k_2 + 2 k_3 + k_4) * enc(dt/6)); next = commit(reg + d); "
            f"narrow = the exact product shifted right by {fraction} under the rounding "
            f"mode and wrapped to the word; commit = {commit}"
        )
    else:
        update = f"next = commit(reg + fxmul(f(state), dt_q)); commit = {commit}"
    return {
        "schema_version": BIT_TRUE_ARITHMETIC_SCHEMA_VERSION,
        "kind": "generated-bit-true-kernel",
        "q_format": f"Q{data_width - fraction}.{fraction}",
        "data_width": data_width,
        "fraction": fraction,
        "signed": True,
        "resolution": 1.0 / scale,
        "min_value": min_word / scale,
        "max_value": q.max_value,
        "value_encoding": (
            f"round(value * 2**{fraction}) to nearest (ties to even), two's-complement "
            f"wrapped to {data_width} bits; parameters, constants, initial state, the "
            "time step and every input word use this encoding"
        ),
        "addition": (
            f"sums and differences are carried unwrapped ({2 * data_width} bits in the RTL, "
            f"{128 if data_width > 32 else 64} in the kernel) until a multiply, divide, "
            "look-up table or commit narrows "
            "them; an expression whose sum could exceed that is refused"
        ),
        "comparison": (
            "compares the unwrapped values; a comparison used as a number is 1.0 or 0.0, "
            "and 'and' / 'or' combine comparisons"
        ),
        "multiply": multiply,
        "division_by_constant": "multiply by the encoded reciprocal of the constant",
        "division": (
            f"numerator shifted left by {fraction} and wrapped to {2 * data_width} bits, "
            f"integer division by the encoded divisor, quotient wrapped to {data_width} bits"
        ),
        "modulo": (
            f"dividend wrapped to {data_width} bits, signed remainder by the encoded "
            "positive period, one period added when negative"
        ),
        "integer_power": "repeated wrap-truncate multiplies (exponents 2 to 8)",
        "transcendentals": _transcendentals(function_lowering, data_width, fraction),
        "overflow": overflow,
        "rounding": rounding,
        "method": method,
        "state_update": update,
        "sequencing": (
            "candidate = update(reg); spike = threshold(candidate, <var>_prev = reg); "
            "on spike every reset rule is evaluated on the candidate and saturated, "
            "otherwise the candidate is committed; the reported state and spike are "
            "the post-step values"
        ),
        "threshold_detection": (
            "level: the spike fires on every step the condition holds; for a "
            "crossing-detection neuron, only on a step where it holds and did not hold "
            "on the previous candidate (at reset, on the initial state)"
        ),
        "input": (
            f"one signed {data_width}-bit word per step ({c_word_type(data_width)}), "
            "held for the whole step"
        ),
        "randomness": _randomness(random_draws, random_precision),
        "identity_evidence": (
            "the generated kernel mirrors the compile_to_verilog RTL; the Icarus "
            "Verilog co-simulation test checks equal per-cycle traces on the stimuli "
            "it runs, which is a check, not a proof"
        ),
    }


def _transcendentals(function_lowering: str, data_width: int, fraction: int) -> str:
    """Describe the validated lowering using the wide unit registry or actual grid widths."""
    if function_lowering == "v2":
        from ..function_units import uses_wide_unit
        from ..wide_function_units import FUNCTIONS

        if uses_wide_unit("exp", data_width, fraction):
            return (
                f"v2 functions ({', '.join(sorted(FUNCTIONS))}): shared 128-bit integer "
                "programs with rounded, saturated signed output codes"
            )
        return (
            "v2 function units: one straight-line 64-bit integer program per function "
            "(range reduction, polynomial or table segments, reconstruction), the same "
            "program in the RTL and the kernel; measured errors in "
            "docs/validation/function_units_v2_accuracy.md"
        )
    widths = sorted(
        {
            expr_lut_tables.lut_offset_width(
                data_width,
                round(grid.lo * (1 << fraction)),
                max(0, round(-math.log2(grid.step)) - fraction),
            )
            for grid in GEOMETRY.values()
        }
    )
    index = (
        f"{widths[0]} bits"
        if len(widths) == 1
        else f"{widths[0]} to {widths[-1]} bits depending on the grid"
    )
    return (
        "look-up tables on the RTL sample grids (exp, tanh, cosh, exprel, sigmoid, "
        "sin, cos, cbrt: [-16, 16) step 0.125; log and sqrt on their own grids); "
        f"argument truncated to {data_width} bits, index computed in {index} and "
        "clamped to the table; measured errors in docs/validation/lut_accuracy_v1.md"
    )


_RANDN_PRECISION = {
    "standard": "30-bit internals, within 0.5 LSB + 2**-24 of the model's value",
    "exact": (
        "60-bit internals (exact_normal) and one rounding to nearest, within "
        "0.5 LSB + 2**-45 of the exact transform"
    ),
}


def _randomness(random_draws: tuple[int, int] | None, precision: str = "standard") -> str:
    """Describe the counter-based draws of a neuron, or their absence."""
    if random_draws is None:
        return "none: the neuron calls no rand(), randn() or poisson() and names no xi"
    seed, stream = random_draws
    return (
        f"counter-based Philox4x32-10 keyed by seed {seed}, counter (call site, step, "
        f"stream {stream}); the step counter is reset to 0 and advances once per step; "
        "rand() = floor(word0 * 2**fraction / 2**32); randn() = integer Box-Muller of "
        f"words 0 and 1, {_RANDN_PRECISION[precision]}, saturated; poisson(lam) = exact inversion of word 0 against "
        "ceil(2**32 * CDF(k)) for a constant mean in [0, 100]; replayable from seed, stream "
        "and step; the diffusion-noise symbol xi is randn() of call site 2**32 - 1 "
        "times 1/sqrt(dt)"
    )


def _validate_modes(q: Q88) -> None:
    """Reject overflow / rounding modes the bit-true kernel does not mirror."""
    if q.rounding not in {"truncate", "nearest"}:
        raise ValueError(
            f"bit-true kernel supports rounding 'truncate' or 'nearest', got {q.rounding!r} "
            "('bankers' is not yet mirrored; 'stochastic' needs an LFSR and is not "
            "deterministically co-simulable)."
        )
    if q.overflow not in {"saturate", "wrap"}:
        raise ValueError(
            f"bit-true kernel supports overflow 'saturate' or 'wrap', got {q.overflow!r} "
            "('trap' emits a Verilog $fatal, which has no value-trace equivalent)."
        )


_FIELD_KEYWORDS = {
    "c": frozenset(
        [
            "auto",
            "break",
            "case",
            "char",
            "const",
            "continue",
            "default",
            "do",
            "double",
            "else",
            "enum",
            "extern",
            "float",
            "for",
            "goto",
            "if",
            "inline",
            "int",
            "long",
            "register",
            "restrict",
            "return",
            "short",
            "signed",
            "sizeof",
            "static",
            "struct",
            "switch",
            "typedef",
            "union",
            "unsigned",
            "void",
            "volatile",
            "while",
            "_Alignas",
            "_Alignof",
            "_Atomic",
            "_Bool",
            "_Complex",
            "_Generic",
            "_Imaginary",
            "_Noreturn",
            "_Static_assert",
            "_Thread_local",
        ]
    ),
    "rust": frozenset(
        [
            "as",
            "async",
            "await",
            "break",
            "const",
            "continue",
            "crate",
            "dyn",
            "else",
            "enum",
            "extern",
            "false",
            "fn",
            "for",
            "if",
            "impl",
            "in",
            "let",
            "loop",
            "match",
            "mod",
            "move",
            "mut",
            "pub",
            "ref",
            "return",
            "self",
            "Self",
            "static",
            "struct",
            "super",
            "trait",
            "true",
            "type",
            "unsafe",
            "use",
            "where",
            "while",
            "abstract",
            "become",
            "box",
            "do",
            "final",
            "gen",
            "macro",
            "override",
            "priv",
            "try",
            "typeof",
            "unsized",
            "virtual",
            "yield",
            "_",
        ]
    ),
}


def _kernel_state(name: str, language: str) -> str:
    """State fields occur verbatim in C and Rust, unlike the decorated HDL wires."""
    stem = equation_ident(name, state=True)
    if stem in _FIELD_KEYWORDS[language]:
        raise HardwareNameRefused(
            f"Invalid state variable: {stem!r}. It is a reserved word of {language.title()}."
        )
    return stem


def _preamble_c(q: Q88) -> list[str]:
    """Emit C word arithmetic helpers and constants for the chosen format.

    ``fxmul`` multiplies as unsigned 64-bit words: a signed product that
    overflows 64 bits is undefined in C, while the RTL keeps its low
    ``2*data_width`` bits, which the unsigned product reproduces.
    The 64-bit quotient helper preserves the wrapped minimum on division by
    minus one, the only nonzero division whose result cannot fit in int64_t.
    """
    dw, frac = q.data_width, q.fraction
    ctype = _ctype(dw)
    if dw > 32:
        return wide_c_preamble(q, ctype)
    max_val = (1 << (dw - 1)) - 1
    min_val = -(1 << (dw - 1))
    if q.rounding == "nearest" and frac > 0:
        fxmul_body = [
            "    int64_t product = sc_wrap((int64_t)((uint64_t)a * (uint64_t)b), WIDE_BITS);",
            "    int64_t half = ((int64_t)1 << (FRAC_BITS - 1));",
            "    int64_t bias = product < 0 ? half - 1 : half;",
            "    product = sc_wrap(product + bias, WIDE_BITS);",
            f"    return ({ctype})sc_wrap(product >> FRAC_BITS, WORD_BITS);",
        ]
    else:
        fxmul_body = [
            f"    return ({ctype})sc_wrap("
            "sc_wrap((int64_t)((uint64_t)a * (uint64_t)b), WIDE_BITS) >> FRAC_BITS, WORD_BITS);"
        ]
    wide_division = (
        [
            "static inline int64_t sc_sdiv64(int64_t dividend, int64_t divisor) {",
            "    if (dividend == INT64_MIN && divisor == -1) { return INT64_MIN; }",
            "    return dividend / divisor;",
            "}",
            "",
        ]
        if 2 * dw == 64
        else []
    )
    return [
        "#include <stdint.h>",
        "",
        f"#define FRAC_BITS {frac}",
        f"#define WIDE_BITS {2 * dw}",
        f"#define WORD_BITS {dw}",
        f"#define MAX_VAL {max_val}",
        f"#define MIN_VAL ({min_val})",
        f"#define HALF_BIAS ((uint64_t){(1 << (frac - 1)) if frac > 0 else 0}u)",
        "",
        "static inline int64_t sc_wrap(int64_t x, int bits) {",
        "    if (bits >= 64) { return x; }",
        "    uint64_t mask = ((uint64_t)1 << bits) - 1u;",
        "    uint64_t v = (uint64_t)x & mask;",
        "    if (v & ((uint64_t)1 << (bits - 1))) { v |= ~mask; }",
        "    return (int64_t)v;",
        "}",
        "",
        *wide_division,
        f"static inline {ctype} sat(int64_t x) {{",
        f"    if (x > MAX_VAL) {{ return ({ctype})MAX_VAL; }}",
        f"    if (x < MIN_VAL) {{ return ({ctype})MIN_VAL; }}",
        f"    return ({ctype})x;",
        "}",
        "",
        f"static inline {ctype} fxmul(int64_t a, int64_t b) {{",
        *fxmul_body,
        "}",
        "",
        "/* An exact product a*b narrowed to the word as the RTL's integrator scalings */",
        "/* narrow it (no 2*WORD wrap): bits [FRAC, FRAC + WORD) of the rounded product, */",
        "/* exact from the product mod 2**64 since FRAC + WORD <= 63. */",
        "static inline int64_t fxmul_exact(int64_t a, int64_t b) {",
        "    uint64_t product = (uint64_t)a * (uint64_t)b;",
        *(
            [
                "    int negative = (a < 0) != (b < 0) && a != 0 && b != 0;",
                "    product += negative ? HALF_BIAS - 1u : HALF_BIAS;",
            ]
            if q.rounding == "nearest" and frac > 0
            else []
        ),
        "    return sc_wrap((int64_t)(product >> FRAC_BITS), WORD_BITS);",
        "}",
        "",
        f"static inline {ctype} fxmod(int64_t value, int64_t period) {{",
        "    int64_t dividend = sc_wrap(value, WORD_BITS);",
        "    int64_t remainder = dividend % period;",
        "    if (remainder < 0) { remainder += period; }",
        f"    return ({ctype})remainder;",
        "}",
        "",
    ]


def _preamble_rust(q: Q88) -> list[str]:
    """Emit the shared Rust helpers: ``sc_wrap``, ``sat``, ``fxmul`` and constants."""
    dw, frac = q.data_width, q.fraction
    rtype = _rtype(dw)
    if dw > 32:
        return wide_rust_preamble(q, rtype)
    max_val = (1 << (dw - 1)) - 1
    min_val = -(1 << (dw - 1))
    if q.rounding == "nearest" and frac > 0:
        fxmul_body = [
            "    let mut product = sc_wrap(a.wrapping_mul(b), WIDE_BITS);",
            "    let half = 1i64 << (FRAC_BITS - 1);",
            "    let bias = if product < 0 { half - 1 } else { half };",
            "    product = sc_wrap(product + bias, WIDE_BITS);",
            f"    sc_wrap(product >> FRAC_BITS, WORD_BITS) as {rtype}",
        ]
    else:
        fxmul_body = [
            f"    sc_wrap(sc_wrap(a.wrapping_mul(b), WIDE_BITS) >> FRAC_BITS, WORD_BITS) as {rtype}"
        ]
    return [
        f"const FRAC_BITS: u32 = {frac};",
        f"const WIDE_BITS: u32 = {2 * dw};",
        f"const WORD_BITS: u32 = {dw};",
        f"const MAX_VAL: i64 = {max_val};",
        f"const MIN_VAL: i64 = {min_val};",
        f"const HALF_BIAS: u64 = {(1 << (frac - 1)) if frac > 0 else 0};",
        "",
        "fn sc_wrap(x: i64, bits: u32) -> i64 {",
        "    if bits >= 64 { return x; }",
        "    let mask: u64 = (1u64 << bits) - 1;",
        "    let mut v: u64 = (x as u64) & mask;",
        "    if v & (1u64 << (bits - 1)) != 0 { v |= !mask; }",
        "    v as i64",
        "}",
        "",
        f"fn sat(x: i64) -> {rtype} {{",
        f"    x.clamp(MIN_VAL, MAX_VAL) as {rtype}",
        "}",
        "",
        f"fn fxmul(a: i64, b: i64) -> {rtype} {{",
        *fxmul_body,
        "}",
        "",
        "fn fxmul_exact(a: i64, b: i64) -> i64 {",
        "    let mut product: u64 = (a as u64).wrapping_mul(b as u64);",
        *(
            [
                "    let negative = (a < 0) != (b < 0) && a != 0 && b != 0;",
                "    product = product.wrapping_add(if negative { HALF_BIAS - 1 } else { HALF_BIAS });",
            ]
            if q.rounding == "nearest" and frac > 0
            else []
        ),
        "    sc_wrap((product >> FRAC_BITS) as i64, WORD_BITS)",
        "}",
        "",
        f"fn fxmod(value: i64, period: i64) -> {rtype} {{",
        "    let dividend = sc_wrap(value, WORD_BITS);",
        "    let mut remainder = dividend % period;",
        "    if remainder < 0 { remainder += period; }",
        f"    remainder as {rtype}",
        "}",
        "",
    ]


def _format_tables_c(tables: dict[str, list[int]], data_width: int) -> list[str]:
    """Declare each accumulated LUT as a ``static const`` C array.

    v2 function-unit coefficients (names starting with ``TABLE_PREFIX``) are 64-bit.
    """
    ctype = _ctype(data_width)
    lines: list[str] = []
    for name, entries in tables.items():
        if name.startswith(TABLE_PREFIX):
            body = ", ".join(f"{v}LL" for v in entries)
            lines.append(f"static const int64_t {name}[{len(entries)}] = {{{body}}};")
            continue
        body = ", ".join(str(v) for v in entries)
        lines.append(f"static const {ctype} {name}[{len(entries)}] = {{{body}}};")
    if lines:
        lines.append("")
    return lines


def _format_tables_rust(tables: dict[str, list[int]], data_width: int) -> list[str]:
    """Declare each accumulated LUT as a Rust ``const`` array.

    v2 function-unit coefficients (names starting with ``TABLE_PREFIX``) are ``i64``.
    """
    rtype = _rtype(data_width)
    lines: list[str] = []
    for name, entries in tables.items():
        body = ", ".join(str(v) for v in entries)
        element = "i64" if name.startswith(TABLE_PREFIX) else rtype
        lines.append(f"const {name}: [{element}; {len(entries)}] = [{body}];")
    if lines:
        lines.append("")
    return lines


def _accumulate_bias(x: str, overflow: str, rust_type: str | None = None) -> str:
    """Wrap a raw ``reg + d`` accumulate expression per the overflow mode.

    ``sc_wrap`` returns a 64-bit value; Rust, unlike C, needs it cast to the
    word type named by ``rust_type``.
    """
    if overflow == "wrap":
        wrapped = f"sc_wrap({x}, WORD_BITS)"
        return wrapped if rust_type is None else f"({wrapped} as {rust_type})"
    return f"sat({x})"


def generate_bittrue_kernel(
    module_name: str,
    equations: dict[str, str],
    *,
    data_width: int = 16,
    fraction: int = 8,
    language: str = "c",
    function_lowering: str = "v2",
) -> str:
    """Generate a bit-true fixed-point kernel from a ``{var: derivative}`` mapping.

    Each state variable advances by one unit-``dt`` explicit-Euler step using the
    same wrap-truncate multiply and saturating accumulate as the RTL datapath.
    Identifiers in the derivatives that are not state variables become step
    arguments (the input current ``I`` maps to ``I_t`` when referenced), so the
    kernel exercises the bit-true primitives without a per-instance I/O contract.
    For a whole-neuron kernel that mirrors the generated Verilog, use
    :func:`generate_bittrue_kernel_from_neuron`.

    Parameters
    ----------
    module_name : str
        Base name for the generated struct / functions.
    equations : dict
        Mapping from state-variable name to its derivative expression string.
    data_width : int
        Fixed-point total width (default 16 → Q8.8).
    fraction : int
        Fractional bits (default 8).
    language : str
        ``"c"`` (default) or ``"rust"``.
    function_lowering : str
        ``"v2"`` (default) or ``"lut-v1"``; must match the RTL it mirrors.

    Returns
    -------
    str
        Bit-true kernel source code.

    """
    module_name = sanitize_ident(module_name, "module name")
    if language not in {"c", "rust"}:
        raise ValueError(f"language must be 'c' or 'rust', got {language!r}")
    # Imported here: the neurons package imports the compiler at load time.
    from sc_neurocore.neurons.equation_random import draws_in

    if draws_in(list(equations.values())):
        # This kernel has no step counter, seed or stream; the whole-neuron kernel has.
        raise ValueError(
            "generate_bittrue_kernel has no step counter for rand(), randn() or poisson(); "
            "use generate_bittrue_kernel_from_neuron"
        )
    q = Q88(data_width=data_width, fraction=fraction, function_lowering=function_lowering)
    _validate_modes(q)

    safe = {v: _kernel_state(v, language) for v in equations}
    ref = "self." if language == "rust" else "s->"
    state_map = {v: f"{ref}{safe[v]}" for v in equations}
    q.require_in_range(1.0, "dt")  # this form steps by dt = 1.0, outside a Q1.f word
    dt_q = signed_q(q, 1.0)

    tables: dict[str, list[int]] = {}
    free_vars: list[str] = []
    input_used = False
    lut = 0
    derivs: dict[str, str] = {}
    stmts: list[str] = []
    for var, expr in equations.items():
        result, s, t, fv, lut, used = emit_c_fixed_expr(
            expr, state_map, {}, q, lang=language, lut_start=lut
        )
        derivs[var] = result
        stmts.extend(s)
        tables.update(t)
        for name in fv:
            if name not in free_vars:
                free_vars.append(name)
        input_used = input_used or used

    if language == "c":
        return _emit_simple_c(
            module_name, equations, safe, q, dt_q, derivs, stmts, tables, free_vars, input_used
        )
    return _emit_simple_rust(
        module_name, equations, safe, q, dt_q, derivs, stmts, tables, free_vars, input_used
    )


def _step_args_c(input_used: bool, free_vars: list[str], data_width: int) -> str:
    """Comma-joined C parameter list for a simple kernel's extra inputs."""
    ctype = _ctype(data_width)
    args = ""
    if input_used:
        args += f", {ctype} I_t"
    for name in free_vars:
        args += f", {ctype} {sanitize_ident(name, context='free identifier')}"
    return args


def _emit_simple_c(
    module_name: str,
    equations: dict[str, str],
    safe: dict[str, str],
    q: Q88,
    dt_q: int,
    derivs: dict[str, str],
    stmts: list[str],
    tables: dict[str, list[int]],
    free_vars: list[str],
    input_used: bool,
) -> str:
    """Render the simple mapping kernel as C."""
    ctype = _ctype(q.data_width)
    int_bits = q.data_width - q.fraction - 1
    lines = [
        f"/* Bit-true simulation kernel for {module_name} */",
        f"/* SC-NeuroCore — Q{int_bits}.{q.fraction} ({q.data_width}-bit), "
        f"{q.overflow} overflow, {q.rounding} rounding */",
        "/* Wrap-truncate fixed-point multiply + saturating unit-dt Euler accumulate, */",
        "/* matching the RTL datapath primitives of compile_to_verilog. */",
        "",
    ]
    lines.extend(_preamble_c(q))
    lines.extend(_format_tables_c(tables, q.data_width))
    lines.append("typedef struct {")
    for var in equations:
        lines.append(f"    {ctype} {safe[var]};")
    lines.append(f"}} {module_name}_state_t;")
    lines.append("")
    args = _step_args_c(input_used, free_vars, q.data_width)
    lines.append(f"void {module_name}_step({module_name}_state_t *s{args}) {{")
    for stmt in stmts:
        lines.append(f"    {stmt}")
    for var in equations:
        acc = _accumulate_bias(
            f"((int64_t)s->{safe[var]}) + fxmul({derivs[var]}, {dt_q})", q.overflow
        )
        lines.append(f"    {ctype} _next_{safe[var]} = {acc};")
    for var in equations:
        lines.append(f"    s->{safe[var]} = _next_{safe[var]};")
    lines.append("}")
    return "\n".join(lines)


def _emit_simple_rust(
    module_name: str,
    equations: dict[str, str],
    safe: dict[str, str],
    q: Q88,
    dt_q: int,
    derivs: dict[str, str],
    stmts: list[str],
    tables: dict[str, list[int]],
    free_vars: list[str],
    input_used: bool,
) -> str:
    """Render the simple mapping kernel as Rust."""
    rtype = _rtype(q.data_width)
    int_bits = q.data_width - q.fraction - 1
    lines = [
        f"// Bit-true simulation kernel for {module_name}",
        f"// SC-NeuroCore — Q{int_bits}.{q.fraction} ({q.data_width}-bit), "
        f"{q.overflow} overflow, {q.rounding} rounding",
        "",
    ]
    lines.extend(_preamble_rust(q))
    lines.extend(_format_tables_rust(tables, q.data_width))
    struct = f"{module_name.capitalize()}State"
    lines.append(f"pub struct {struct} {{")
    for var in equations:
        lines.append(f"    pub {safe[var]}: {rtype},")
    lines.append("}")
    lines.append("")
    lines.append(f"impl {struct} {{")
    args = ""
    if input_used:
        args += f", I_t: {rtype}"
    for name in free_vars:
        args += f", {sanitize_ident(name, context='free identifier')}: {rtype}"
    lines.append(f"    pub fn step(&mut self{args}) {{")
    for stmt in stmts:
        lines.append(f"        {stmt}")
    for var in equations:
        acc = _accumulate_bias(
            f"(self.{safe[var]} as i64) + (fxmul({derivs[var]}, {dt_q}) as i64)", q.overflow
        )
        lines.append(f"        let _next_{safe[var]}: {rtype} = {acc};")
    for var in equations:
        lines.append(f"        self.{safe[var]} = _next_{safe[var]};")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


def generate_bittrue_kernel_from_neuron(
    neuron: EquationNeuron,
    module_name: str = "sc_neuron",
    *,
    data_width: int = 16,
    fraction: int = 8,
    signed: bool = True,
    overflow: str = "saturate",
    rounding: str = "truncate",
    language: str = "c",
    function_lowering: str = "v2",
    random_precision: str = "standard",
) -> str:
    """Generate a whole-neuron kernel bit-identical to the compiled Verilog.

    Mirrors :func:`sc_neurocore.compiler.verilog_compiler.compile_to_verilog`
    for the methods in :data:`KERNEL_METHODS` — explicit Euler, discrete maps,
    RK4, exponential Euler and Gauss–Seidel — with the parameter/constant
    Q-encoding, the products under the rounding mode, the same overflow
    handling, and the threshold / reset / spike sequencing of the RTL ``always``
    block. Threshold, reset and graded-value expressions may read
    ``<state>_prev`` aliases for the state before the step (the macro step's
    entry state when ``substeps > 1``, as ``EquationNeuron.step`` reads it),
    while ordinary state names resolve to the integrated candidate. Reset and
    graded-value expressions are evaluated only on a spike. Both state and
    output fields take the same post-reset value on a spike. The resulting
    ``<module>_step`` therefore produces the identical per-step state trace as
    the RTL, which the iverilog co-simulation checks on the stimuli it runs.

    Parameters
    ----------
    neuron : EquationNeuron
        The neuron whose ODEs, parameters, threshold and reset rules are lowered.
    module_name : str
        Base name for the generated struct / functions.
    data_width, fraction : int
        Fixed-point format (default Q8.8).
    signed : bool
        Signed two's complement (only ``True`` is supported; unsigned neuron state
        is not part of the RTL contract).
    overflow : str
        ``"saturate"`` (default) or ``"wrap"``.
    rounding : str
        ``"truncate"`` (default) or ``"nearest"``.
    language : str
        ``"c"`` (default) or ``"rust"``.
    function_lowering : str
        ``"v2"`` (default) or ``"lut-v1"``; must match the RTL it mirrors.
    random_precision : str
        ``"standard"`` (default) or ``"exact"`` ``randn()``; must match the RTL.

    Returns
    -------
    str
        Bit-true whole-neuron kernel source code.

    """
    module_name = sanitize_ident(module_name, "module name")
    if language not in {"c", "rust"}:
        raise ValueError(f"language must be 'c' or 'rust', got {language!r}")
    if not signed:
        raise ValueError("bit-true neuron kernel requires signed=True (the RTL neuron contract)")
    q = Q88(
        data_width=data_width,
        fraction=fraction,
        signed=True,
        overflow=overflow,
        rounding=rounding,
        function_lowering=function_lowering,
        random_precision=random_precision,
    )
    _validate_modes(q)
    validate_kernel_geometry(q)
    if neuron.method not in KERNEL_METHODS:
        raise ValueError(
            "bit-true neuron kernel currently supports method "
            f"{', '.join(repr(m) for m in KERNEL_METHODS)}, got {neuron.method!r}"
        )

    # Counter-based draws: xi and a Philox threshold become ordinary rand()/randn().
    neuron = prepare_neuron(neuron, q=q)
    if neuron.substeps > 1 and not (
        neuron.threshold_expr and getattr(neuron, "_edge_detection", False)
    ):
        # The RTL lowers sub-steps only for crossing, non-resetting models.
        raise ValueError(
            "bit-true neuron kernel mirrors substeps > 1 only for edge-crossing "
            "(non-resetting) models, as the RTL does"
        )

    if neuron.uses_random_draws and "rng_step" in {*neuron.equations, *neuron.parameters}:
        # The draws' step counter is the struct field ``rng_step``.
        raise ValueError(
            "a state or parameter named 'rng_step' collides with the step counter of the "
            "random draws in the bit-true kernel; rename it"
        )
    # A state v owns the struct fields v and v_out; the kernel's own fields must differ.
    own_fields = {"spike_out"}
    if neuron._stochastic_threshold_enabled:
        if neuron.stochastic_rng_initial_seed is None:
            raise ValueError("stochastic threshold has no initial RNG seed")
        own_fields.add("threshold_lfsr")
    if neuron.threshold_expr and getattr(neuron, "_edge_detection", False):
        own_fields.add("thr_prev")
    safe = {v: _kernel_state(v, language) for v in neuron.equations}
    state_fields = {field for stem in safe.values() for field in (stem, f"{stem}_out")}
    clashes = sorted(state_fields & own_fields)
    if clashes:
        raise ValueError(
            f"state fields {clashes} collide with the bit-true kernel's own fields "
            "for this model; rename the state"
        )

    q.check_time_step(neuron.dt, neuron.method)  # a wrapped dt integrates another step
    dt_q = 0 if neuron.method == "map" else signed_q(q, neuron.dt)
    if neuron.method != "map" and neuron.dt != 0.0 and q.exact_code(neuron.dt) == 0:
        raise ValueError(
            f"dt={neuron.dt} underflows in Q{data_width - fraction}.{fraction}; "
            "increase fraction or dt."
        )

    ref = "self." if language == "rust" else "s->"
    state_map = {v: f"{ref}{safe[v]}" for v in neuron.equations}
    param_map = {p: signed_q(q, v) for p, v in {**neuron.parameters, **neuron.constants}.items()}

    tables: dict[str, list[int]] = {}
    lut = 0
    deriv_stmts: list[str] = []
    derivs: dict[str, str] = {}
    increments: dict[str, str] | None = None
    if neuron.method == "rk4":
        deriv_stmts, increments, lut = _rk4_statements(
            neuron, safe, state_map, param_map, q, language, tables
        )
    elif neuron.method in {"exp_euler", "gauss_seidel"}:
        deriv_stmts, increments, lut = _sequential_statements(
            neuron, safe, state_map, param_map, q, language, tables, dt_q
        )
    else:
        for var, expr in neuron.equations.items():
            result, s, t, lut = _emit_neuron_expr(
                expr, state_map, param_map, q, lang=language, lut_start=lut
            )
            derivs[var] = result
            deriv_stmts.extend(s)
            tables.update(t)

    next_map = {v: f"_next_{safe[v]}" for v in neuron.equations}
    candidate_map = dict(next_map)
    # ``<var>_prev`` is the state before the step: the struct field with one sub-step,
    # the macro step's entry state (saved before the sub-step loop) with several, as
    # EquationNeuron.step keeps ``previous_state`` and the RTL ``<var>_mprev``.
    prev_names = (
        {v: f"_macro_{safe[v]}" for v in neuron.equations} if neuron.substeps > 1 else state_map
    )
    candidate_map.update({f"{v}_prev": prev_names[v] for v in neuron.equations})
    threshold_expr, threshold_stmts, lut = _lower_threshold(
        neuron, candidate_map, param_map, q, language, tables, lut
    )

    reset_exprs: dict[str, str] = {}
    reset_stmts: list[str] = []
    for var, expr in neuron.reset_rules.items():
        result, s, t, lut = _emit_neuron_expr(
            expr, candidate_map, param_map, q, lang=language, lut_start=lut
        )
        reset_exprs[var] = result
        reset_stmts.extend(s)
        tables.update(t)
    # A graded spike's value reads the reset rules' environment (candidate, before reset).
    spike_value_expr = ""
    spike_value_source = neuron.spike_value_expr
    if spike_value_source:
        spike_value_expr, s, t, lut = _emit_neuron_expr(
            spike_value_source, candidate_map, param_map, q, lang=language, lut_start=lut
        )
        reset_stmts.extend(s)
        tables.update(t)

    init_q = {v: signed_q(q, neuron.initial_state.get(v, 0.0)) for v in neuron.equations}
    read_text = "\n".join([threshold_expr, *threshold_stmts, spike_value_expr, *reset_stmts])
    macro_prev = [
        safe[v]
        for v in neuron.equations
        if neuron.substeps > 1 and re.search(rf"\b_macro_{safe[v]}\b", read_text)
    ]
    ctx = _KernelContext(
        module_name=module_name,
        neuron=neuron,
        q=q,
        safe=safe,
        dt_q=dt_q,
        derivs=derivs,
        deriv_stmts=deriv_stmts,
        threshold_expr=threshold_expr,
        threshold_stmts=threshold_stmts,
        reset_exprs=reset_exprs,
        reset_stmts=reset_stmts,
        tables=tables,
        init_q=init_q,
        spike_value_expr=spike_value_expr,
        increments=increments,
        macro_prev=macro_prev,
    )
    source = _emit_neuron_c(ctx) if language == "c" else _emit_neuron_rust(ctx)
    if neuron.uses_random_draws:
        source = _with_random_state(source, neuron, language)
    return source


def _with_random_state(source: str, neuron: EquationNeuron, language: str) -> str:
    """Add the step counter, its reset and advance, and the seed/stream constants of rand()/randn().

    The counter is reset to 0 and advanced once at the end of every step, after all
    draws of that step, as the RTL's ``rng_step`` register advances once per clock.

    Parameters
    ----------
    source : str
        The generated kernel, which reads ``rng_step`` in its draws.
    neuron : EquationNeuron
        The neuron, for its ``random_seed`` and ``random_stream``.
    language : str
        ``"c"`` or ``"rust"``.

    Returns
    -------
    str
        The kernel with the counter declared, reset, and advanced before each return.

    """
    seed = int(neuron.random_seed)
    stream = int(neuron.random_stream)
    rust = language == "rust"
    out: list[str] = []
    for line in source.split("\n"):
        stripped = line.strip()
        if not rust and stripped == "typedef struct {":
            out.append(f"static const int64_t SC_RNG_SEED = (int64_t){seed}ULL;")
            out.append(f"static const int64_t SC_RNG_STREAM = (int64_t){stream}LL;")
            out.extend([line, "    int64_t rng_step;"])
            continue
        if rust and stripped.startswith("pub struct "):
            out.append(f"const SC_RNG_SEED: i64 = {seed}u64 as i64;")
            out.append(f"const SC_RNG_STREAM: i64 = {stream};")
            out.extend([line, "    pub rng_step: i64,"])
            continue
        if not rust and line in ("    return 0;", "    return _spk;"):
            out.append("    s->rng_step += 1;")
        if rust and line in ("        return 0;", "        _spk"):
            out.append("        self.rng_step += 1;")
        out.append(line)
        if not rust and stripped.startswith("static void ") and "_reset(" in stripped:
            out.append("    s->rng_step = 0;")
        if rust and stripped == "pub fn reset(&mut self) {":
            out.append("        self.rng_step = 0;")
    return "\n".join(out)


KERNEL_METHODS: tuple[str, ...] = ("euler", "map", "rk4", "exp_euler", "gauss_seidel")


def _rk4_statements(
    neuron: EquationNeuron,
    safe: dict[str, str],
    state_map: dict[str, str],
    param_map: dict[str, int],
    q: Q88,
    language: str,
    tables: dict[str, list[int]],
) -> tuple[list[str], dict[str, str], int]:
    """Emit one classical RK4 step as the RTL's ``_emit_rk4_deriv_wires`` computes it.

    Each stage derivative is wrapped to the word (the RTL's ``_k`` wires), each stage
    state is ``wrap(reg + narrow(k * c))`` with ``c`` the encoded ``dt/2`` or ``dt``,
    and the increment is ``narrow((k1 + 2 k2 + 2 k3 + k4) * enc(dt/6))``; ``narrow``
    is the exact product shifted under the rounding mode and wrapped to the word, as
    the RTL's ``_round_shift``.

    Returns
    -------
    tuple
        The statements, the increment name per variable and the next table number.
    """
    accumulator = kernel_accumulator_type(q.data_width, language)
    rust = language == "rust"
    lut = 0
    stmts: list[str] = []

    def declare(name: str, value: str) -> str:
        return (
            f"let {name}: {accumulator} = {value};" if rust else f"{accumulator} {name} = {value};"
        )

    def register(var: str) -> str:
        return (
            f"(self.{safe[var]} as {accumulator})" if rust else f"(({accumulator})s->{safe[var]})"
        )

    def stage(stage_map: dict[str, str], tag: str) -> dict[str, str]:
        nonlocal lut
        names: dict[str, str] = {}
        for var, expr in neuron.equations.items():
            result, s, t, lut = _emit_neuron_expr(
                expr, stage_map, param_map, q, lang=language, lut_start=lut
            )
            stmts.extend(s)
            tables.update(t)
            name = f"_k{tag}_{safe[var]}"
            stmts.append(declare(name, f"sc_wrap({result}, WORD_BITS)"))
            names[var] = name
        return names

    def advance(k: dict[str, str], scale: int, tag: str) -> dict[str, str]:
        stage_map = dict(state_map)
        for var in neuron.equations:
            name = f"_s{tag}_{safe[var]}"
            stmts.append(
                declare(
                    name,
                    f"sc_wrap({register(var)} + fxmul_exact({k[var]}, {scale}), WORD_BITS)",
                )
            )
            stage_map[var] = name
        return stage_map

    half = signed_q(q, neuron.dt / 2.0)
    whole = signed_q(q, neuron.dt)
    sixth = signed_q(q, neuron.dt / 6.0)
    k1 = stage(state_map, "1")
    k2 = stage(advance(k1, half, "1"), "2")
    k3 = stage(advance(k2, half, "2"), "3")
    k4 = stage(advance(k3, whole, "3"), "4")
    increments: dict[str, str] = {}
    for var in neuron.equations:
        weighted = f"({k1[var]} + 2 * {k2[var]} + 2 * {k3[var]} + {k4[var]})"
        name = f"_d_{safe[var]}"
        stmts.append(declare(name, f"fxmul_exact({weighted}, {sixth})"))
        increments[var] = name
    return stmts, increments, lut


def _sequential_statements(
    neuron: EquationNeuron,
    safe: dict[str, str],
    state_map: dict[str, str],
    param_map: dict[str, int],
    q: Q88,
    language: str,
    tables: dict[str, list[int]],
    dt_q: int,
) -> tuple[list[str], dict[str, str], int]:
    """Emit the ``exp_euler`` or ``gauss_seidel`` increments as the RTL computes them.

    ``exp_euler``: ``d = wrap((f * dt) * exprel(A * dt))``, the composed expression the
    RTL's ``_emit_exp_euler_deriv_wires`` lowers, with ``A`` the neuron's Jacobian
    string. ``gauss_seidel``: ``d = fxmul(f, dt)`` with the earlier-declared variables
    read at their committed next value, as ``_emit_gauss_seidel_deriv_wires`` does.

    Returns
    -------
    tuple
        The statements, the increment name per variable and the next table number.
    """
    accumulator = kernel_accumulator_type(q.data_width, language)
    rust = language == "rust"
    lut = 0
    stmts: list[str] = []
    increments: dict[str, str] = {}
    render = dict(state_map)
    for var, f_expr in neuron.equations.items():
        if neuron.method == "exp_euler":
            a_expr = neuron.jacobian_expressions[var]
            dt = repr(neuron.dt)
            expression = f"(({f_expr}) * {dt}) * exprel((({a_expr})) * {dt})"
        else:
            expression = f_expr
        result, s, tbl, lut = _emit_neuron_expr(
            expression, render, param_map, q, lang=language, lut_start=lut
        )
        stmts.extend(s)
        tables.update(tbl)
        name = f"_d_{safe[var]}"
        value = (
            f"sc_wrap({result}, WORD_BITS)"
            if neuron.method == "exp_euler"
            else f"(fxmul({result}, {dt_q}) as {accumulator})"
            if rust
            else f"({accumulator})fxmul({result}, {dt_q})"
        )
        stmts.append(
            f"let {name}: {accumulator} = {value};" if rust else f"{accumulator} {name} = {value};"
        )
        increments[var] = name
        if neuron.method == "gauss_seidel":
            # Later variables read this one's committed next value, as the RTL's
            # <var>_next wire in their derivative.
            committed = f"_gs_{safe[var]}"
            register = (
                f"(self.{safe[var]} as {accumulator})"
                if rust
                else f"(({accumulator})s->{safe[var]})"
            )
            if rust:
                commit = _accumulate_bias(f"{register} + {name}", q.overflow, _rtype(q.data_width))
                stmts.append(f"let {committed}: {accumulator} = ({commit}) as {accumulator};")
            else:
                commit = _accumulate_bias(f"{register} + {name}", q.overflow)
                stmts.append(f"{accumulator} {committed} = {commit};")
            render[var] = committed
    return stmts, increments, lut


class _KernelContext:
    """Everything the neuron-kernel renderers need, assembled once per generation."""

    def __init__(
        self,
        *,
        module_name: str,
        neuron: EquationNeuron,
        q: Q88,
        safe: dict[str, str],
        dt_q: int,
        derivs: dict[str, str],
        deriv_stmts: list[str],
        threshold_expr: str,
        threshold_stmts: list[str],
        reset_exprs: dict[str, str],
        reset_stmts: list[str],
        tables: dict[str, list[int]],
        init_q: dict[str, int],
        spike_value_expr: str = "",
        increments: dict[str, str] | None = None,
        macro_prev: list[str] | None = None,
    ) -> None:
        self.module_name = module_name
        self.neuron = neuron
        self.q = q
        self.safe = safe
        self.dt_q = dt_q
        self.derivs = derivs
        self.deriv_stmts = deriv_stmts
        self.threshold_expr = threshold_expr
        self.threshold_stmts = threshold_stmts
        self.reset_exprs = reset_exprs
        self.reset_stmts = reset_stmts
        self.tables = tables
        self.init_q = init_q
        self.spike_value_expr = spike_value_expr
        # The RTL's d<var> wire per variable when the method computes it in statements
        # (rk4); next = commit(reg + d). None for euler (fxmul(f, dt)) and map.
        self.increments = increments
        # States whose macro-step entry value ``_macro_<var>`` the expressions read.
        self.macro_prev = macro_prev or []


def _emit_neuron_c(ctx: _KernelContext) -> str:
    """Render the whole-neuron kernel as C, mirroring the RTL always block."""
    q = ctx.q
    ctype = _ctype(q.data_width)
    m = ctx.module_name
    int_bits = q.data_width - q.fraction - 1
    lines = [
        f"/* Bit-true neuron kernel for {m} */",
        f"/* SC-NeuroCore — Q{int_bits}.{q.fraction} ({q.data_width}-bit), "
        f"{q.overflow} overflow, {q.rounding} rounding */",
        "/* Bit-identical to compile_to_verilog (checked by iverilog co-simulation). */",
        "",
    ]
    lines.extend(_preamble_c(q))
    lines.extend(_format_tables_c(ctx.tables, q.data_width))
    lines.append("typedef struct {")
    for var in ctx.neuron.equations:
        lines.append(f"    {ctype} {ctx.safe[var]};")
        lines.append(f"    {ctype} {ctx.safe[var]}_out;")
    if ctx.neuron._stochastic_threshold_enabled:
        lines.append("    uint16_t threshold_lfsr;")
    lines.append("    int spike_out;")
    if ctx.spike_value_expr:
        lines.append(f"    {ctype} spike_value_out;")
    if _edge(ctx):
        lines.append("    int thr_prev;")
    lines.append(f"}} {m}_state_t;")
    lines.append("")
    lines.append(f"static void {m}_reset({m}_state_t *s) {{")
    for var in ctx.neuron.equations:
        initial = kernel_integer_literal(ctx.init_q[var], "c")
        lines.append(f"    s->{ctx.safe[var]} = {initial};")
        lines.append(f"    s->{ctx.safe[var]}_out = {initial};")
    if ctx.neuron._stochastic_threshold_enabled:
        lines.append(f"    s->threshold_lfsr = {ctx.neuron.stochastic_rng_initial_seed};")
    lines.append("    s->spike_out = 0;")
    if ctx.spike_value_expr:
        lines.append("    s->spike_value_out = 0;")
    if _edge(ctx):
        lines.append(f"    s->thr_prev = {_initial_edge_state(ctx)};")
    lines.append("}")
    lines.append("")
    lines.append(f"int {m}_step({m}_state_t *s, {ctype} I_t) {{")
    for field in ctx.macro_prev:
        lines.append(f"    {ctype} _macro_{field} = s->{field};")
    if ctx.neuron.substeps > 1:
        # Every sub-step but the last advances the state, as the RTL's clock does
        # inside a macro step; the last one goes through the spike decision below.
        lines.append(f"    for (int _ss = 1; _ss < {ctx.neuron.substeps}; _ss++) {{")
        body = _neuron_update_c(ctx)
        lines.extend(f"    {line}" for line in body)
        for var in ctx.neuron.equations:
            lines.append(f"        s->{ctx.safe[var]} = _next_{ctx.safe[var]};")
            lines.append(f"        s->{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
        lines.append("    }")
    lines.extend(_neuron_update_c(ctx))
    lines.extend(_neuron_commit_c(ctx))
    lines.append("}")
    return "\n".join(lines)


def _neuron_update_c(ctx: _KernelContext) -> list[str]:
    """Emit the derivative statements and the committed next state of one (sub-)step."""
    q = ctx.q
    ctype = _ctype(q.data_width)
    lines: list[str] = []
    for stmt in ctx.deriv_stmts:
        lines.append(f"    {stmt}")
    for var in ctx.neuron.equations:
        if ctx.increments is not None:
            acc = _accumulate_bias(
                f"(({kernel_accumulator_type(q.data_width, 'c')})s->{ctx.safe[var]}) + {ctx.increments[var]}",
                q.overflow,
            )
        elif ctx.neuron.method == "map":
            acc = _accumulate_bias(ctx.derivs[var], q.overflow)
        else:
            acc = _accumulate_bias(
                f"(({kernel_accumulator_type(q.data_width, 'c')})s->{ctx.safe[var]}) + fxmul({ctx.derivs[var]}, {ctx.dt_q})",
                q.overflow,
            )
        lines.append(f"    {ctype} _next_{ctx.safe[var]} = {acc};")
    return lines


def _edge(ctx: _KernelContext) -> bool:
    """Return whether the neuron fires on the rising edge of its condition."""
    return bool(ctx.threshold_expr) and bool(getattr(ctx.neuron, "_edge_detection", False))


def _initial_edge_state(ctx: _KernelContext) -> int:
    """Return the edge tracker's reset value, as the RTL seeds ``_thr_prev``.

    Before the first step the previously committed state is the initial state,
    so the tracker starts at whether the condition holds there.
    """
    return 1 if ctx.neuron.initial_threshold_active() else 0


def _neuron_commit_c(ctx: _KernelContext) -> list[str]:
    """Emit the threshold / reset / spike commit block for the C kernel."""
    lines: list[str] = []
    eqs = ctx.neuron.equations
    if not ctx.threshold_expr:
        for var in eqs:
            lines.append(f"    s->{ctx.safe[var]} = _next_{ctx.safe[var]};")
            lines.append(f"    s->{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
        lines.append("    s->spike_out = 0;")
        lines.append("    return 0;")
        return lines
    for stmt in ctx.threshold_stmts:
        lines.append(f"    {stmt}")
    if _edge(ctx):
        # Crossing detection fires on the rising edge of the condition, as the
        # RTL's _thr_prev register does; the condition is tracked before reset.
        lines.append(f"    int _cond = ({ctx.threshold_expr}) ? 1 : 0;")
        lines.append("    int _spk = (_cond && !s->thr_prev) ? 1 : 0;")
        lines.append("    s->thr_prev = _cond;")
    else:
        lines.append(f"    int _spk = ({ctx.threshold_expr}) ? 1 : 0;")
    if ctx.spike_value_expr:
        lines.append("    s->spike_value_out = 0;")
    lines.append("    if (_spk) {")
    # The reset and graded-value expressions are evaluated only on a spike, as the
    # model evaluates them: an expression undefined off the spike (a reciprocal of a
    # zero state) must not trap the kernel on a step that does not use it.
    for stmt in ctx.reset_stmts:
        lines.append(f"        {stmt}")
    for var, expr in ctx.reset_exprs.items():
        # A reset value is committed like a next state, under the overflow policy.
        reset = _accumulate_bias(expr, ctx.q.overflow)
        lines.append(f"        {_ctype(ctx.q.data_width)} _rst_{ctx.safe[var]} = {reset};")
    if ctx.spike_value_expr:
        value = _accumulate_bias(ctx.spike_value_expr, ctx.q.overflow)
        lines.append(f"        s->spike_value_out = {value};")
    for var in eqs:
        rhs = f"_rst_{ctx.safe[var]}" if var in ctx.reset_exprs else f"_next_{ctx.safe[var]}"
        lines.append(f"        s->{ctx.safe[var]} = {rhs};")
        lines.append(f"        s->{ctx.safe[var]}_out = {rhs};")
    lines.append("    } else {")
    for var in eqs:
        lines.append(f"        s->{ctx.safe[var]} = _next_{ctx.safe[var]};")
        lines.append(f"        s->{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
    lines.append("    }")
    lines.append("    s->spike_out = _spk;")
    lines.append("    return _spk;")
    return lines


def _emit_neuron_rust(ctx: _KernelContext) -> str:
    """Render the whole-neuron kernel as Rust, mirroring the RTL always block."""
    q = ctx.q
    rtype = _rtype(q.data_width)
    m = ctx.module_name
    struct = f"{m.capitalize()}State"
    int_bits = q.data_width - q.fraction - 1
    lines = [
        f"// Bit-true neuron kernel for {m}",
        f"// SC-NeuroCore — Q{int_bits}.{q.fraction} ({q.data_width}-bit), "
        f"{q.overflow} overflow, {q.rounding} rounding",
        "",
    ]
    lines.extend(_preamble_rust(q))
    lines.extend(_format_tables_rust(ctx.tables, q.data_width))
    lines.append(f"pub struct {struct} {{")
    for var in ctx.neuron.equations:
        lines.append(f"    pub {ctx.safe[var]}: {rtype},")
        lines.append(f"    pub {ctx.safe[var]}_out: {rtype},")
    if ctx.neuron._stochastic_threshold_enabled:
        lines.append("    pub threshold_lfsr: u16,")
    lines.append("    pub spike_out: i32,")
    if ctx.spike_value_expr:
        lines.append(f"    pub spike_value_out: {rtype},")
    if _edge(ctx):
        lines.append("    pub thr_prev: i32,")
    lines.append("}")
    lines.append("")
    lines.append(f"impl {struct} {{")
    lines.append("    pub fn reset(&mut self) {")
    for var in ctx.neuron.equations:
        lines.append(f"        self.{ctx.safe[var]} = {ctx.init_q[var]};")
        lines.append(f"        self.{ctx.safe[var]}_out = {ctx.init_q[var]};")
    if ctx.neuron._stochastic_threshold_enabled:
        lines.append(f"        self.threshold_lfsr = {ctx.neuron.stochastic_rng_initial_seed};")
    lines.append("        self.spike_out = 0;")
    if ctx.spike_value_expr:
        lines.append("        self.spike_value_out = 0;")
    if _edge(ctx):
        lines.append(f"        self.thr_prev = {_initial_edge_state(ctx)};")
    lines.append("    }")
    lines.append("")
    lines.append(f"    pub fn step(&mut self, I_t: {rtype}) -> i32 {{")
    for field in ctx.macro_prev:
        lines.append(f"        let _macro_{field}: {rtype} = self.{field};")
    if ctx.neuron.substeps > 1:
        lines.append(f"        for _ss in 1..{ctx.neuron.substeps} {{")
        lines.extend(f"    {line}" for line in _neuron_update_rust(ctx))
        for var in ctx.neuron.equations:
            lines.append(f"            self.{ctx.safe[var]} = _next_{ctx.safe[var]};")
            lines.append(f"            self.{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
        lines.append("        }")
    lines.extend(_neuron_update_rust(ctx))
    lines.extend(_neuron_commit_rust(ctx))
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


def _neuron_update_rust(ctx: _KernelContext) -> list[str]:
    """Emit the derivative statements and the committed next state of one (sub-)step."""
    q = ctx.q
    rtype = _rtype(q.data_width)
    lines: list[str] = []
    for stmt in ctx.deriv_stmts:
        lines.append(f"        {stmt}")
    for var in ctx.neuron.equations:
        if ctx.increments is not None:
            acc = _accumulate_bias(
                f"(self.{ctx.safe[var]} as {kernel_accumulator_type(q.data_width, 'rust')}) + {ctx.increments[var]}",
                q.overflow,
                rtype,
            )
        elif ctx.neuron.method == "map":
            acc = _accumulate_bias(ctx.derivs[var], q.overflow, rtype)
        else:
            acc = _accumulate_bias(
                f"(self.{ctx.safe[var]} as {kernel_accumulator_type(q.data_width, 'rust')}) + (fxmul({ctx.derivs[var]}, {ctx.dt_q}) as {kernel_accumulator_type(q.data_width, 'rust')})",
                q.overflow,
                rtype,
            )
        lines.append(f"        let _next_{ctx.safe[var]}: {rtype} = {acc};")
    return lines


def _neuron_commit_rust(ctx: _KernelContext) -> list[str]:
    """Emit the threshold / reset / spike commit block for the Rust kernel."""
    lines: list[str] = []
    eqs = ctx.neuron.equations
    if not ctx.threshold_expr:
        for var in eqs:
            lines.append(f"        self.{ctx.safe[var]} = _next_{ctx.safe[var]};")
            lines.append(f"        self.{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
        lines.append("        self.spike_out = 0;")
        lines.append("        return 0;")
        return lines
    for stmt in ctx.threshold_stmts:
        lines.append(f"        {stmt}")
    if _edge(ctx):
        lines.append(f"        let _cond: i32 = if ({ctx.threshold_expr}) {{ 1 }} else {{ 0 }};")
        lines.append(
            "        let _spk: i32 = if _cond != 0 && self.thr_prev == 0 { 1 } else { 0 };"
        )
        lines.append("        self.thr_prev = _cond;")
    else:
        lines.append(f"        let _spk: i32 = if ({ctx.threshold_expr}) {{ 1 }} else {{ 0 }};")
    if ctx.spike_value_expr:
        lines.append("        self.spike_value_out = 0;")
    lines.append("        if _spk != 0 {")
    # Evaluated only on a spike, as in the C kernel and the model.
    for stmt in ctx.reset_stmts:
        lines.append(f"            {stmt}")
    for var, expr in ctx.reset_exprs.items():
        reset = _accumulate_bias(expr, ctx.q.overflow, _rtype(ctx.q.data_width))
        lines.append(f"            let _rst_{ctx.safe[var]}: {_rtype(ctx.q.data_width)} = {reset};")
    if ctx.spike_value_expr:
        rtype = _rtype(ctx.q.data_width)
        value = _accumulate_bias(ctx.spike_value_expr, ctx.q.overflow, rtype)
        lines.append(f"            self.spike_value_out = {value};")
    for var in eqs:
        rhs = f"_rst_{ctx.safe[var]}" if var in ctx.reset_exprs else f"_next_{ctx.safe[var]}"
        lines.append(f"            self.{ctx.safe[var]} = {rhs};")
        lines.append(f"            self.{ctx.safe[var]}_out = {rhs};")
    lines.append("        } else {")
    for var in eqs:
        lines.append(f"            self.{ctx.safe[var]} = _next_{ctx.safe[var]};")
        lines.append(f"            self.{ctx.safe[var]}_out = _next_{ctx.safe[var]};")
    lines.append("        }")
    lines.append("        self.spike_out = _spk;")
    lines.append("        _spk")
    return lines
