# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — bit-exact integer fixed-point expression emitter

"""Lower an ODE expression to integer C/Rust that matches the Verilog RTL bit-for-bit.

Unlike :mod:`sc_neurocore.compiler.c_expr_emitter` — which targets Vitis
``ap_fixed`` and lets the HLS type carry the Q-format scaling — this emitter
reproduces the *exact* two's-complement arithmetic of
:mod:`sc_neurocore.compiler.verilog_expr_emitter`. Values use signed 64-bit or 128-bit
accumulators. The emitted expression mirrors the RTL width-collapse points:

* a multiply wraps its product to the ``2*data_width``-bit intermediate wire and
  then arithmetic-right-shifts by ``fraction`` and wraps to ``data_width`` bits —
  i.e. it *wraps*, it does not saturate (this is emitted as the ``fxmul`` helper);
* transcendental look-up tables replicate the RTL index arithmetic of
  :meth:`_VerilogExprEmitter._emit_lut_call` (argument truncated to ``data_width``,
  offset, power-of-two shift, then a saturating clamp to ``[0, N-1]``).

Each accumulator can hold a ``2*data_width``-bit product for word widths
through 64. The kernel generator in
:mod:`sc_neurocore.compiler.intelligence.bit_true_kernel` adds the saturating
Euler accumulation and the reset and threshold logic. Co-simulation tests
compare generated kernels against Verilog at both accumulator widths.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Sequence
from fractions import Fraction

from . import expr_lut_tables
from .signed_literals import signed_numeric_literal
from .function_unit_ir import Program, emit_c
from .power_unit_programs import power_program
from .function_unit_programs import program
from .random_unit_programs import program as random_program
from .expr_lut_tables import SUPPORTED_FUNCTIONS
from .verilog_compiler_config import Q88

# Per-function LUT geometry, matching the calls in
# ``_VerilogExprEmitter.visit_Call`` / ``visit_BinOp`` exactly. ``sqrt`` uses
# the shared non-negative half-unit grid, ``log`` uses the shared strictly
# positive grid, and every other transcendental uses [-16, 16).
_SYMMETRIC_MIN = -16.0
_SYMMETRIC_STEP = 0.125


def signed_q(q: Q88, value: float) -> int:
    """Encode ``value`` as the signed integer its Verilog ``'sd`` literal denotes.

    This is the two's-complement bit pattern of ``round(value * 2**fraction)``
    truncated to ``data_width`` bits, reinterpreted as a signed integer — exactly
    what :meth:`Q88.encode_signed_literal` writes into the RTL, but as a Python
    ``int`` suitable for a C/Rust literal.
    """
    raw = round(Fraction(value) * (1 << q.fraction))  # exact; no float overflow
    mask = (1 << q.data_width) - 1
    raw &= mask
    if raw >= (1 << (q.data_width - 1)):
        raw -= 1 << q.data_width
    return int(raw)


_LUT_GEOMETRY: dict[str, tuple[float, float]] = {
    "exp": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "log": (expr_lut_tables.LOG_LUT_MIN, expr_lut_tables.LOG_LUT_STEP),
    "sqrt": (expr_lut_tables.SQRT_LUT_MIN, expr_lut_tables.SQRT_LUT_STEP),
    "tanh": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "cosh": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "exprel": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "sigmoid": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "sin": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "cos": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
    "cbrt": (_SYMMETRIC_MIN, _SYMMETRIC_STEP),
}


def kernel_accumulator_type(data_width: int, language: str) -> str:
    """Return the target type used to hold an expression's signed intermediate."""
    if language == "rust":
        return "i128" if data_width > 32 else "i64"
    return "__int128" if data_width > 32 else "int64_t"


def validate_kernel_geometry(q: Q88) -> None:
    """Reject formats wider than the target accumulator or its word storage."""
    if q.data_width > 32 and q.function_lowering != "v2":
        raise ValueError(
            f"data_width={q.data_width} needs a {2 * q.data_width}-bit intermediate; "
            "the bit-exact integer emitter supports 2*data_width <= 64 "
            "(i.e. data_width <= 32, covering Q8.8 and Q16.16)."
        )
    if q.data_width > 64 or (q.data_width > 32 and q.fraction == q.data_width):
        raise ValueError("wide bit-true kernels require data_width <= 64 and fraction < data_width")


def kernel_integer_literal(value: int, language: str) -> str:
    """Emit an integer without C interpreting the signed minimum as unsigned."""
    if language == "c" and value == -(1 << 63):
        return "(-9223372036854775807LL - 1)"
    return str(value)


class _CFixedExprEmitter(ast.NodeVisitor):
    """Walk a Python AST and emit a bit-exact integer C/Rust expression.

    Every ``visit_*`` returns a source string that evaluates to a signed accumulator
    holding a Q-format value. Multiplies, divisions, powers and LUT calls
    collapse to the word width through the generated ``fxmul`` / ``sc_wrap``
    helpers, so the composed expression reproduces the RTL datapath verbatim.

    Parameters
    ----------
    state_map : dict
        Maps ODE variable names to the source lvalue that reads their current
        register value (e.g. ``"s->v"`` in C, ``"self.v"`` in Rust).
    param_map : dict
        Maps parameter names to their already-Q-encoded *signed* integer value.
    q : Q88
        Fixed-point configuration (width, fraction, rounding).
    lang : str
        ``"c"`` or ``"rust"`` — selects the small syntactic differences (cast,
        conditional expression, array index).
    input_ref : str
        Source expression that reads the input current ``I`` (default ``"I_t"``).

    Attributes
    ----------
    statements : list of str
        Helper statements (LUT argument/index locals) that must be emitted before
        the returned expression is used, in order.
    tables : dict
        LUT variable name to its integer entries, for the generator to declare.
    free_vars : list of str
        Identifiers that are neither state, parameter nor input, in first-seen
        order — the generator declares them as extra function arguments.

    """

    def __init__(
        self,
        state_map: dict[str, str],
        param_map: dict[str, int],
        q: Q88,
        *,
        lang: str = "c",
        input_ref: str = "I_t",
        lut_start: int = 0,
    ) -> None:
        if lang not in {"c", "rust"}:
            raise ValueError(f"lang must be 'c' or 'rust', got {lang!r}")
        validate_kernel_geometry(q)
        self.state_map = state_map
        self.param_map = param_map
        self.q = q
        self.lang = lang
        self.accumulator = kernel_accumulator_type(q.data_width, lang)
        self.input_ref = input_ref
        self.statements: list[str] = []
        self.tables: dict[str, list[int]] = {}
        self.free_vars: list[str] = []
        self.input_used = False
        self._lut_count = lut_start

    # ── small language-dependent building blocks ──────────────────────────

    def _wide(self, expr: str) -> str:
        """Cast a source expression to the signed accumulator type."""
        if self.lang == "rust":
            return f"(({expr}) as {self.accumulator})"
        return f"(({self.accumulator})({expr}))"

    def _value(self, node: ast.AST) -> str:
        """Emit ``node`` where a number is expected; a comparison becomes 1.0 or 0.0."""
        text: str = self.visit(node)
        if not isinstance(node, (ast.Compare, ast.BoolOp)):
            return text
        if self.q.fraction >= self.q.data_width - 1:
            raise ValueError(
                "A comparison used as a number needs 1.0, which "
                f"Q{self.q.data_width - self.q.fraction}.{self.q.fraction} cannot hold."
            )
        one = str(1 << self.q.fraction)
        if self.lang == "rust":
            one = f"{one}_{self.accumulator}"
        return self._wide(self._tern(text, one, "0"))

    def _condition(self, node: ast.AST) -> str:
        """Emit ``node`` where a truth value is expected (non-zero is true)."""
        if isinstance(node, ast.IfExp):
            return self._tern(
                self._condition(node.test), self._condition(node.body), self._condition(node.orelse)
            )
        text: str = self.visit(node)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return text
        return f"({text} != 0)"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        """Emit ``body if test else orelse`` as a select, like the RTL ``?:``."""
        return self._wide(
            self._tern(self._condition(node.test), self._value(node.body), self._value(node.orelse))
        )

    def visit_BoolOp(self, node: ast.BoolOp) -> str:
        """Emit ``and`` / ``or`` over comparisons, as the RTL does."""
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        parts = []
        for value in node.values:
            if not isinstance(value, (ast.Compare, ast.BoolOp)):
                raise ValueError(
                    "'and' / 'or' operands must be comparisons in bit-exact compilation"
                )
            parts.append(f"({self.visit(value)})")
        return f"({joiner.join(parts)})"

    def _tern(self, cond: str, when_true: str, when_false: str) -> str:
        """Emit a conditional expression (C ``?:`` / Rust ``if``-expression)."""
        if self.lang == "rust":
            return f"(if ({cond}) {{ {when_true} }} else {{ {when_false} }})"
        return f"(({cond}) ? ({when_true}) : ({when_false}))"

    def _index(self, table: str, idx: str) -> str:
        """Index a LUT table (Rust needs a ``usize`` cast)."""
        if self.lang == "rust":
            return f"{table}[({idx}) as usize]"
        return f"{table}[{idx}]"

    def _local(self, name: str, expr: str) -> str:
        """Declare an accumulator-width local holding ``expr``."""
        if self.lang == "rust":
            return f"let {name}: {self.accumulator} = {expr};"
        return f"{self.accumulator} {name} = {expr};"

    # ── Q-format helpers ──────────────────────────────────────────────────

    def _q_signed(self, value: float) -> int:
        """Encode ``value`` as the signed integer its Verilog ``'sd`` literal denotes."""
        return signed_q(self.q, value)

    def _fxmul(self, left: str, right: str) -> str:
        """Multiply two wide operands with RTL wrap-truncate semantics."""
        return self._wide(f"fxmul({left}, {right})")

    # ── AST visitors ──────────────────────────────────────────────────────

    def visit_BinOp(self, node: ast.BinOp) -> str:
        """Emit a binary op (add, sub, mul, div, positive modulo, pow)."""
        left: str = self._value(node.left)
        if isinstance(node.op, ast.Add):
            return f"({left} + {self._value(node.right)})"
        if isinstance(node.op, ast.Sub):
            return f"({left} - {self._value(node.right)})"
        if isinstance(node.op, ast.Mult):
            return self._fxmul(left, self._value(node.right))
        if isinstance(node.op, ast.Div):
            return self._emit_div(node, left)
        if isinstance(node.op, ast.Mod):
            return self._emit_mod(node, left)
        if isinstance(node.op, ast.Pow):
            return self._emit_pow(node, left)
        if isinstance(node.op, ast.FloorDiv):
            return self._emit_floordiv(node, left)
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")

    def _emit_floordiv(self, node: ast.BinOp, left: str) -> str:
        """Emit ``x // 2**k`` as the RTL does: floor to a whole number, keep the scale.

        The dividend is wrapped to the word, arithmetically shifted right by
        ``fraction + k`` (a signed floor) and shifted back by ``fraction``, the
        result wrapped to the word.
        """
        right = node.right
        if (
            not isinstance(right, ast.Constant)
            or isinstance(right.value, bool)
            or not isinstance(right.value, int)
        ):
            raise ValueError("Floor divisor must be a positive integer power-of-two literal")
        divisor = right.value
        if divisor <= 0 or divisor & (divisor - 1):
            raise ValueError("Floor divisor must be a positive integer power-of-two literal")
        if divisor > self.q.max_value:
            raise ValueError(
                f"Floor divisor {divisor} exceeds fixed-point maximum {self.q.max_value}"
            )
        dw, frac = self.q.data_width, self.q.fraction
        shift = frac + divisor.bit_length() - 1
        floored = f"(sc_wrap({left}, {dw}) >> {shift})"
        return self._wide(f"sc_wrap({floored} * {1 << frac}, {dw})")

    def _emit_div(self, node: ast.BinOp, left: str) -> str:
        """Emit division: by a constant it becomes a reciprocal multiply, else a shift-divide."""
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
            recip = self._q_signed(1.0 / float(node.right.value))
            return self._fxmul(left, kernel_integer_literal(recip, self.lang))
        right: str = self._value(node.right)
        dw = self.q.data_width
        wide = 2 * dw
        # num << fraction (wrapped to the 2*dw intermediate), integer-divided by
        # den, then the quotient truncated to dw bits — matching the RTL wires.
        fraction = self.q.fraction
        if wide > 64:
            if self.lang == "rust":
                shifted = f"(({left}) as i128).wrapping_shl({fraction})"
                quotient = f"sc_wrap({shifted}, {wide}).wrapping_div({right})"
            else:
                shifted = f"sc_signed((uword)({left}) << {fraction})"
                quotient = f"sc_sdiv128(sc_wrap({shifted}, {wide}), {right})"
        elif wide == 64:
            if self.lang == "rust":
                quotient = f"(({left}) as i64).wrapping_shl({fraction}).wrapping_div({right})"
            else:
                # Shift the unsigned representation to keep the low 64 bits.
                quotient = f"sc_sdiv64((int64_t)((uint64_t)({left}) << {fraction}), {right})"
        else:
            shifted = f"sc_wrap(({left}) * {1 << fraction}, {wide})"
            quotient = f"({shifted} / ({right}))"
        return self._wide(f"sc_wrap({quotient}, {dw})")

    def _emit_mod(self, node: ast.BinOp, left: str) -> str:
        """Emit Python-compatible modulo by one positive numeric literal.

        The generated ``fxmod`` helper first collapses the dividend to the RTL
        word width, takes the C/Rust signed remainder, then adds one positive
        period when that remainder is negative. This is exactly the correction
        used by the Verilog emitter to reproduce Python's floored ``x % p``.
        """
        if (
            not isinstance(node.right, ast.Constant)
            or isinstance(node.right.value, bool)
            or not isinstance(node.right.value, (int, float))
        ):
            raise ValueError("Modulo divisor must be a positive numeric literal")
        period = float(node.right.value)
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError("Modulo divisor must be a finite positive numeric literal")
        if period > self.q.max_value:
            raise ValueError(
                f"Modulo divisor {period} exceeds fixed-point maximum {self.q.max_value}"
            )
        period_q = int(round(period * (1 << self.q.fraction)))
        if period_q <= 0:
            raise ValueError(f"Modulo divisor {period} underflows at fraction={self.q.fraction}")
        return self._wide(f"fxmod({left}, {period_q})")

    def _emit_pow(self, node: ast.BinOp, left: str) -> str:
        """Emit preserved multiply/roots or a general independently coded v2 power."""
        kind, exponent = expr_lut_tables.classify_power(
            node.right, self.q.function_lowering, set(self.state_map) | set(self.param_map)
        )
        if kind == "multiply":
            assert exponent is not None
            result = left
            for _ in range(int(exponent) - 1):
                result = self._fxmul(result, left)
            return result
        if kind in {"sqrt", "cbrt"}:
            return (
                self._emit_unit(kind, left)
                if self.q.function_lowering == "v2"
                else self._emit_lut(kind, left)
            )
        return self._emit_unit(
            power_program(self.q.data_width, self.q.fraction, exponent),
            left,
            additional=(self._value(node.right),) if exponent is None else (),
        )

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        """Encode a signed source literal, or apply a unary operation to a value."""
        literal = signed_numeric_literal(node)
        if literal is not None:
            return self._wide(kernel_integer_literal(self._q_signed(float(literal)), self.lang))
        operand: str = self._value(node.operand)
        if isinstance(node.op, ast.USub):
            return f"(-({operand}))"
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")

    def visit_Name(self, node: ast.Name) -> str:
        """Resolve a name to a wide read expression, recording free variables."""
        name = node.id
        if name in self.state_map:
            return self._wide(self.state_map[name])
        if name in self.param_map:
            return self._wide(kernel_integer_literal(self.param_map[name], self.lang))
        if name == "I":
            self.input_used = True
            return self._wide(self.input_ref)
        if name in expr_lut_tables.NAMED_CONSTANTS:
            return self._wide(
                kernel_integer_literal(
                    self._q_signed(expr_lut_tables.NAMED_CONSTANTS[name]), self.lang
                )
            )
        if name not in self.free_vars:
            self.free_vars.append(name)
        return self._wide(name)

    def visit_Constant(self, node: ast.Constant) -> str:
        """Emit a numeric constant as its signed Q-format integer."""
        val = float(node.value) if isinstance(node.value, (int, float)) else 0.0
        return self._wide(kernel_integer_literal(self._q_signed(val), self.lang))

    def visit_Compare(self, node: ast.Compare) -> str:
        """Emit comparison operators (>, >=, <, <=), chained with logical AND."""
        # A nested comparison is a number here: 1.0 or 0.0, as in the model.
        left: str = self._value(node.left)
        results: list[str] = []
        for op, comp in zip(node.ops, node.comparators):
            right: str = self._value(comp)
            if isinstance(op, ast.Gt):
                results.append(f"({left} > {right})")
            elif isinstance(op, ast.GtE):
                results.append(f"({left} >= {right})")
            elif isinstance(op, ast.Lt):
                results.append(f"({left} < {right})")
            elif isinstance(op, ast.LtE):
                results.append(f"({left} <= {right})")
            else:
                raise ValueError(f"Unsupported comparison: {type(op).__name__}")
            left = right
        return " && ".join(results)

    def visit_Call(self, node: ast.Call) -> str:
        """Emit a supported function call (transcendental LUT, abs, clip, max/min)."""
        if not isinstance(node.func, ast.Name):
            raise ValueError(f"Only named function calls supported, got {ast.dump(node.func)}")
        fname = node.func.id
        if fname not in SUPPORTED_FUNCTIONS and fname not in {"abs", "clip", "max", "min"}:
            raise ValueError(f"Unsupported function '{fname}' in bit-exact compilation.")
        if not node.args:
            raise ValueError(f"Function {fname} requires at least 1 argument")
        expr_lut_tables.check_call_arguments(fname, node)
        if fname in expr_lut_tables.RANDOM_FUNCTIONS:
            return self._emit_random(fname, node)
        arg: str = self._value(node.args[0])

        unit = expr_lut_tables.V2_UNIT_FOR.get(fname)
        if unit is not None and (
            self.q.function_lowering == "v2" or fname in expr_lut_tables.EXACT_FUNCTIONS
        ):
            return self._emit_unit(
                unit, arg, additional=[self._value(value) for value in node.args[1:]]
            )
        if fname in expr_lut_tables.V2_ONLY_FUNCTIONS:
            raise ValueError(f"Function '{fname}' needs function_lowering='v2'.")
        lut_name = {"sigmoid": "sigmoid", "expit": "sigmoid"}.get(fname, fname)
        if lut_name in _LUT_GEOMETRY:
            return self._emit_lut(lut_name, arg)
        if fname == "abs":
            return self._tern(f"{arg} < 0", f"-({arg})", arg)
        if fname == "clip":
            lo: str = self._value(node.args[1])
            hi: str = self._value(node.args[2])
            # numpy.clip is minimum(maximum(x, lo), hi): with lo > hi the result is hi.
            raised = self._tern(f"{arg} < {lo}", lo, arg)
            return self._tern(f"{raised} > {hi}", hi, raised)
        # max / min over every argument, folded left as in the Verilog emitter.
        cmp = ">" if fname == "max" else "<"
        result = arg
        for extra in node.args[1:]:
            other: str = self._value(extra)
            result = self._tern(f"{result} {cmp} {other}", result, other)
        return result

    def _lut_entries(self, name: str) -> list[int]:
        """Return the quantised LUT entries for ``name`` at this word/fraction."""
        dw, frac = self.q.data_width, self.q.fraction
        generators: dict[str, Callable[[], list[int]]] = {
            "exp": lambda: expr_lut_tables.exp_lut_entries(dw, frac),
            "log": lambda: expr_lut_tables.log_lut_entries(frac),
            "sqrt": lambda: expr_lut_tables.sqrt_lut_entries(frac),
            "tanh": lambda: expr_lut_tables.tanh_lut_entries(frac),
            "cosh": lambda: expr_lut_tables.cosh_lut_entries(dw, frac),
            "exprel": lambda: expr_lut_tables.exprel_lut_entries(dw, frac),
            "sigmoid": lambda: expr_lut_tables.sigmoid_lut_entries(frac),
            "sin": lambda: expr_lut_tables.sin_lut_entries(frac),
            "cos": lambda: expr_lut_tables.cos_lut_entries(frac),
            "cbrt": lambda: expr_lut_tables.cbrt_lut_entries(frac),
        }
        return generators[name]()

    def _emit_random(self, kind: str, node: ast.Call) -> str:
        """Emit one ``rand``/``randn``/``poisson`` draw mirroring the RTL unit; return its result.

        The kernel declares ``rng_step`` in its state and the ``SC_RNG_SEED`` and
        ``SC_RNG_STREAM`` constants when any expression draws.
        """
        prefix = f"_rnd{self._lut_count}"
        self._lut_count += 1
        step = "self.rng_step" if self.lang == "rust" else "s->rng_step"
        externs = {"step": step, "seed": "SC_RNG_SEED", "stream": "SC_RNG_STREAM"}
        site = expr_lut_tables.random_site(kind, node)
        lam = expr_lut_tables.poisson_mean(node) if kind == "poisson" else None
        argument = "0"
        if kind == "poisson_grid":
            # The mean truncated to the word, as the RTL hoists it to a word wire.
            argument = f"{prefix}_arg"
            mean = self._value(node.args[0])
            self.statements.append(self._local(argument, f"sc_wrap({mean}, {self.q.data_width})"))
        unit_kind = (
            "randn_exact" if kind == "randn" and self.q.random_precision == "exact" else kind
        )
        unit = random_program(unit_kind, site, self.q.data_width, self.q.fraction, lam)
        statements, arrays, out = emit_c(unit, prefix, argument, self.lang, externs)
        self.statements.extend(statements)
        self.tables.update(arrays)
        return self._wide(out)

    def _emit_unit(
        self, function: str | Program, arg: str, *, additional: Sequence[str] = ()
    ) -> str:
        """Emit one ``v2`` function unit as statements mirroring the RTL unit; return its result.

        The argument is first truncated to the word, as the RTL hoists it to a
        ``data_width``-bit wire. Coefficient tables are shared by every call
        (``_fu_<table>``, declared ``int64_t``/``i64`` by the kernel).
        """
        prefix = f"_fu{self._lut_count}"
        self._lut_count += 1
        argument = f"{prefix}_arg"
        self.statements.append(self._local(argument, f"sc_wrap({arg}, {self.q.data_width})"))
        extra_args = []
        for index, value in enumerate(additional, 1):
            name = f"{prefix}_arg{index}"
            self.statements.append(self._local(name, f"sc_wrap({value}, {self.q.data_width})"))
            extra_args.append(name)
        statements, arrays, out = emit_c(
            program(function, self.q.data_width, self.q.fraction)
            if isinstance(function, str)
            else function,
            prefix,
            argument,
            self.lang,
            additional_arguments=extra_args,
        )
        self.statements.extend(statements)
        self.tables.update(arrays)
        return self._wide(out)

    def _emit_lut(self, name: str, arg: str) -> str:
        """Emit a LUT lookup mirroring ``_VerilogExprEmitter._emit_lut_call``."""
        # Saturated to the word, as the RTL's signed literals must be.
        entries = expr_lut_tables.saturate_entries(self._lut_entries(name), self.q.data_width)
        lut_min, lut_step = _LUT_GEOMETRY[name]
        n = len(entries)
        dw, frac = self.q.data_width, self.q.fraction
        shift = frac - round(-math.log2(lut_step))
        min_q = round(lut_min * (1 << frac))
        # The RTL offset sum is ``lut_offset_width`` bits wide (dw+1 unless the offset or
        # the left shift of a low-fraction format needs more).
        dwp1 = expr_lut_tables.lut_offset_width(dw, min_q, max(0, -shift))
        table = f"_{name}_lut{self._lut_count}"
        argv = f"{table}_arg"
        raw = f"{table}_raw"
        idx = f"{table}_idx"
        self._lut_count += 1
        self.tables[table] = entries

        # Argument first truncated to the word width (RTL hoists it to a dw wire).
        self.statements.append(self._local(argv, f"sc_wrap({arg}, {dw})"))
        op = "-" if min_q >= 0 else "+"
        offset = f"sc_wrap(({argv} {op} {abs(min_q)}), {dwp1})"
        # A left shift of a negative offset is undefined in C; multiply instead.
        shifted = f"{offset} >> {shift}" if shift >= 0 else f"{offset} * {1 << -shift}"
        # Offset+shift both happen in the (dw+1)-bit domain of the RTL raw wire.
        self.statements.append(self._local(raw, f"sc_wrap({shifted}, {dwp1})"))
        clamp = self._tern(f"{raw} < 0", "0", self._tern(f"{raw} > {n - 1}", str(n - 1), raw))
        self.statements.append(self._local(idx, clamp))
        return self._wide(self._index(table, idx))

    def generic_visit(self, node: ast.AST) -> str:
        """Raise for any unsupported AST node type."""
        raise ValueError(f"Unsupported AST node for bit-exact C/Rust: {type(node).__name__}")


def emit_c_fixed_expr(
    expr_str: str,
    state_map: dict[str, str],
    param_map: dict[str, int],
    q: Q88,
    *,
    lang: str = "c",
    input_ref: str = "I_t",
    lut_start: int = 0,
) -> tuple[str, list[str], dict[str, list[int]], list[str], int, bool]:
    """Lower an ODE expression to a bit-exact integer C/Rust expression.

    Parameters
    ----------
    expr_str : str
        Python-syntax ODE right-hand-side expression.
    state_map : dict
        ODE variable name to its register-read source lvalue.
    param_map : dict
        Parameter name to its signed Q-format integer value.
    q : Q88
        Fixed-point configuration.
    lang : str
        ``"c"`` or ``"rust"``.
    input_ref : str
        Source expression reading the input current ``I``.
    lut_start : int
        Starting index for LUT table naming, so several expressions of one kernel
        get unique table names.

    Returns
    -------
    tuple
        ``(expr, statements, tables, free_vars, lut_count, input_used)`` — the
        signed integer expression string, the helper statements it depends on, the
        LUT tables it references, the free identifiers it introduced (first-seen
        order), the next free LUT index, and whether the input current was read.

    Notes
    -----
    C uses the generated kernel's signed division helper for the selected
    accumulator width. Rust uses wrapping integer division.

    """
    tree = ast.parse(expr_str, mode="eval")
    expr_lut_tables.check_call_bindings(tree, {*state_map, *param_map})
    return _emit_c_fixed_expr(
        expr_str, state_map, param_map, q, lang=lang, input_ref=input_ref, lut_start=lut_start
    )


def _emit_c_fixed_expr(
    expr_str: str,
    state_map: dict[str, str],
    param_map: dict[str, int],
    q: Q88,
    *,
    lang: str = "c",
    input_ref: str = "I_t",
    lut_start: int = 0,
    condition: bool = False,
) -> tuple[str, list[str], dict[str, list[int]], list[str], int, bool]:
    """Emit a prepared numeric expression or a nonzero predicate."""
    tree = ast.parse(expr_str, mode="eval")
    emitter = _CFixedExprEmitter(
        state_map, param_map, q, lang=lang, input_ref=input_ref, lut_start=lut_start
    )
    result: str = emitter._condition(tree.body) if condition else emitter.visit(tree.body)
    return (
        result,
        emitter.statements,
        emitter.tables,
        emitter.free_vars,
        emitter._lut_count,
        emitter.input_used,
    )
