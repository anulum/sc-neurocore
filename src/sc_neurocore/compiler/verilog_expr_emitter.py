# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verilog expression emitter

"""Walk a Python AST and emit equivalent Verilog fixed-point expressions."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence

from . import expr_lut_tables
from .signed_literals import signed_numeric_literal
from .function_unit_ir import Program, emit_verilog
from .power_unit_programs import power_program
from .function_unit_programs import program
from .random_unit_programs import program as random_program
from .rtl_refusals import RtlCompileRefusal
from .verilog_compiler_config import Q88


class _VerilogExprEmitter(ast.NodeVisitor):
    """Walk a Python AST and emit equivalent Verilog fixed-point expressions.

    Handles: +, -, *, /, signed floor division by a positive integer
    power-of-two literal, positive-literal %, **, unary minus, comparisons,
    names, constants.
    Multiplications emit a wide product and deterministic signed narrowing:
    arithmetic-shift truncation, nearest with half-way cases away from zero, or
    bankers' half-to-even rounding. Stochastic product rounding fails closed
    because the public compiler does not own a rounding LFSR.
    """

    def __init__(
        self,
        state_vars: dict[str, str],
        param_map: dict[str, str],
        q: Q88,
        *,
        mul_start: int = 0,
        trunc_start: int = 0,
    ):
        """Initialise the Verilog expression emitter.

        Parameters
        ----------
        state_vars : dict
            Mapping from ODE variable names to sanitised Verilog identifiers.
        param_map : dict
            Mapping from parameter names to Verilog parameter identifiers.
        q : Q88
            Fixed-point format configuration (width, fraction, rounding, overflow).
        mul_start : int
            Starting counter for multiply wire naming (for chaining emitters).
        trunc_start : int
            Starting counter for truncation wire naming.

        """
        self.state_vars = state_vars
        self.param_map = param_map
        self.q = q
        self._mul_count = mul_start
        self._trunc_count = trunc_start
        self.intermediates: list[str] = []
        self._pipeline = False
        self._pipeline_points: set[str] = set()  # user-specified insertion points
        self._pipeline_regs: list[str] = []  # registered intermediates

    @staticmethod
    def _const_float(node: ast.AST) -> float | None:
        """Constant-fold a literal or simple literal arithmetic node to a float.

        Delegates to the shared :func:`expr_lut_tables.const_float` so every
        backend recognises the same compile-time constants (e.g. ``1.0 / 3.0``).
        """
        return expr_lut_tables.const_float(node)

    def _trunc(self, wide_name: str) -> str:
        """Emit an intermediate wire for fixed-point truncation with rounding."""
        trunc_name = f"_t{self._trunc_count}"
        self._trunc_count += 1
        dw = self.q.data_width
        frac = self.q.fraction
        sign = "signed " if self.q.signed else ""
        rounding = self.q.rounding

        if rounding == "stochastic":
            raise NotImplementedError(
                "stochastic product rounding requires a caller-owned LFSR, which the "
                "equation-to-Verilog emitters do not provide"
            )
        if rounding not in {"truncate", "nearest", "bankers"}:
            raise ValueError(f"Unknown rounding mode: {rounding!r}")
        if frac == 0:
            self.intermediates.append(f"wire {sign}[{dw - 1}:0] {trunc_name} = {wide_name};")
        elif rounding == "truncate":
            self.intermediates.append(
                f"wire {sign}[{dw - 1}:0] {trunc_name} = ({wide_name} >>> {frac});"
            )
        elif rounding == "nearest":
            bias = f"_rnd_bias{self._trunc_count}"
            half = f"_rnd_half{self._trunc_count}"
            positive_bias = 1 << (frac - 1)
            negative_bias = positive_bias - 1
            self.intermediates.append(
                f"wire {sign}[{2 * dw - 1}:0] {bias} = "
                f"{wide_name}[{2 * dw - 1}] ? "
                f"{2 * dw}'sd{negative_bias} : {2 * dw}'sd{positive_bias};"
            )
            self.intermediates.append(f"wire {sign}[{2 * dw - 1}:0] {half} = {wide_name} + {bias};")
            self.intermediates.append(
                f"wire {sign}[{dw - 1}:0] {trunc_name} = ({half} >>> {frac});"
            )
        elif rounding == "bankers":
            biased = f"_rnd_biased{self._trunc_count}"
            guard = f"_rnd_guard{self._trunc_count}"
            self.intermediates.append(
                f"wire {sign}[{2 * dw - 1}:0] {biased} = {wide_name} + {1 << (frac - 1)};"
            )
            self.intermediates.append(
                f"wire {guard} = ({wide_name}[{frac - 1}:0] == {1 << (frac - 1)});"
            )
            self.intermediates.append(
                f"wire {sign}[{dw - 1}:0] {trunc_name} = "
                f"({biased} >>> {frac}) & "
                f"(({guard}) ? ~{dw}'d1 : {{{dw}{{1'b1}}}});"
            )

        return trunc_name

    def _value(self, node: ast.AST) -> str:
        """Emit ``node`` where a number is expected.

        A comparison is a truth value; used as a number it is ``1.0`` or ``0.0``
        in the Q-format, as ``w * (u > 0)`` means in the model, not one
        least-significant bit.
        """
        text: str = self.visit(node)
        if not isinstance(node, (ast.Compare, ast.BoolOp)):
            return text
        dw, frac = self.q.data_width, self.q.fraction
        if frac >= dw - 1:
            raise ValueError(
                f"A comparison used as a number needs 1.0, which Q{dw - frac}.{frac} cannot hold."
            )
        return f"(({text}) ? {dw}'sd{1 << frac} : {dw}'sd0)"

    def _condition(self, node: ast.AST) -> str:
        """Emit a Boolean test, preserving the truth of a nonzero numeric word."""
        if isinstance(node, ast.IfExp):
            test = self._condition(node.test)
            body = self._condition(node.body)
            orelse = self._condition(node.orelse)
            return f"(({test}) ? ({body}) : ({orelse}))"
        text: str = self.visit(node)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return text
        return f"({self._wide(text)} != 0)"

    def _wide(self, expr: str) -> str:
        """Evaluate ``expr`` at ``2*data_width`` bits where Verilog would size it itself.

        A comparison sizes its operands to the wider of the two, so a sum compared
        with a word would wrap at the word width; the bit-true kernel compares the
        unwrapped values. Adding a ``2*data_width``-bit zero widens the context.
        """
        return f"(({expr}) + {2 * self.q.data_width}'sd0)"

    def visit_BinOp(self, node: ast.BinOp) -> str:
        """Emit Verilog for a binary operation, including narrow floor division."""
        if isinstance(node.op, ast.FloorDiv) and not self.q.signed:
            raise ValueError("Floor divisor requires signed fixed-point state")
        left: str = self._value(node.left)
        right: str = self._value(node.right)

        if isinstance(node.op, ast.Add):
            return f"({left} + {right})"
        elif isinstance(node.op, ast.Sub):
            return f"({left} - {right})"
        elif isinstance(node.op, ast.Mult):
            tmp = f"_mul{self._mul_count}"
            self._mul_count += 1
            should_pipe = (
                self._pipeline
                or tmp in self._pipeline_points
                or f"mul{self._mul_count - 1}" in self._pipeline_points
            )
            if should_pipe:
                self._pipeline_regs.append(f"reg signed [{2 * self.q.data_width - 1}:0] {tmp}_r;")
                self.intermediates.append(
                    f"wire signed [{2 * self.q.data_width - 1}:0] {tmp} = {left} * {right};"
                )
                return self._trunc(f"{tmp}_r")
            else:
                self.intermediates.append(
                    f"wire signed [{2 * self.q.data_width - 1}:0] {tmp} = {left} * {right};"
                )
                return self._trunc(tmp)
        elif isinstance(node.op, ast.Div):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                recip = 1.0 / float(node.right.value)
                recip_q = self.q.encode_signed_literal(recip)
                tmp = f"_mul{self._mul_count}"
                self._mul_count += 1
                self.intermediates.append(
                    f"wire signed [{2 * self.q.data_width - 1}:0] {tmp} = {left} * {recip_q};"
                )
                return self._trunc(tmp)
            dw = self.q.data_width
            frac = self.q.fraction
            wide = 2 * dw
            num_wire = f"_dop{self._mul_count}"
            den_wire = f"_dden{self._mul_count}"
            ext_name = f"_dnum{self._mul_count}"
            div_tmp = f"_div{self._mul_count}"
            self._mul_count += 1
            # Hoist both operands to named wires: a bit-select (msb for sign
            # extension) is only valid on a net/reg, not on a compound expression
            # such as ``(a - b)``, so ``right`` must be assigned before extension.
            # Both operands keep 2*dw bits, as the bit-true kernel carries them:
            # a numerator or divisor outside the word is not wrapped before the divide.
            self.intermediates.append(f"wire signed [{wide - 1}:0] {num_wire} = {left};")
            self.intermediates.append(f"wire signed [{wide - 1}:0] {den_wire} = {right};")
            self.intermediates.append(
                f"wire signed [{wide - 1}:0] {ext_name} = {num_wire} <<< {frac};"
            )
            res_name = f"_dres{self._mul_count - 1}"
            self.intermediates.append(
                f"wire signed [{wide - 1}:0] {div_tmp} = {ext_name} / {den_wire};"
            )
            self.intermediates.append(
                f"wire signed [{dw - 1}:0] {res_name} = {div_tmp}[{dw - 1}:0];"
            )
            return res_name
        elif isinstance(node.op, ast.FloorDiv):
            if (
                not isinstance(node.right, ast.Constant)
                or isinstance(node.right.value, bool)
                or not isinstance(node.right.value, int)
            ):
                raise ValueError("Floor divisor must be a positive integer power-of-two literal")
            divisor = node.right.value
            if divisor <= 0 or divisor & (divisor - 1):
                raise ValueError("Floor divisor must be a positive integer power-of-two literal")
            if divisor > self.q.max_value:
                raise ValueError(
                    f"Floor divisor {divisor} exceeds fixed-point maximum {self.q.max_value}"
                )

            op_index = self._mul_count
            self._mul_count += 1
            dw = self.q.data_width
            frac = self.q.fraction
            shift = frac + divisor.bit_length() - 1
            dividend = f"_floordiv{op_index}_dividend"
            quotient = f"_floordiv{op_index}_integer"
            result = f"_floordiv{op_index}"
            # A Q-format dividend stores x*2**frac. Python ``x // 2**k``
            # first floors to a whole integer and then represents that integer
            # in the same Q format. An arithmetic shift by frac+k performs the
            # signed floor; shifting back by frac restores the scale.
            self.intermediates.append(f"wire signed [{dw - 1}:0] {dividend} = {left};")
            self.intermediates.append(
                f"wire signed [{dw - 1}:0] {quotient} = $signed({dividend}) >>> {shift};"
            )
            if frac == 0:
                self.intermediates.append(f"wire signed [{dw - 1}:0] {result} = {quotient};")
            else:
                self.intermediates.append(
                    f"wire signed [{dw - 1}:0] {result} = {quotient} <<< {frac};"
                )
            return result
        elif isinstance(node.op, ast.Mod):
            if not self.q.signed:
                raise ValueError("Positive-literal modulo requires signed fixed-point state")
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
                raise ValueError(
                    f"Modulo divisor {period} underflows at fraction={self.q.fraction}"
                )

            op_index = self._mul_count
            self._mul_count += 1
            dw = self.q.data_width
            dividend = f"_mod{op_index}_dividend"
            remainder = f"_mod{op_index}_remainder"
            result = f"_mod{op_index}"
            period_literal = f"{dw}'sd{period_q}"
            # Python's ``x % p`` with p > 0 is a floored remainder in [0, p),
            # whereas Verilog's remainder keeps the dividend's sign. Hoist the
            # compound dividend to one data-width word, take the hardware
            # remainder, then correct its negative branch by one period.
            self.intermediates.append(f"wire signed [{dw - 1}:0] {dividend} = {left};")
            self.intermediates.append(
                f"wire signed [{dw - 1}:0] {remainder} = "
                f"$signed({dividend}) % $signed({period_literal});"
            )
            self.intermediates.append(
                f"wire signed [{dw - 1}:0] {result} = "
                f"({remainder} < 0) ? ({remainder} + {period_literal}) : {remainder};"
            )
            return result
        elif isinstance(node.op, ast.Pow):
            kind, exponent = expr_lut_tables.classify_power(
                node.right, self.q.function_lowering, set(self.state_vars) | set(self.param_map)
            )
            if kind == "multiply":
                assert exponent is not None
                previous = left
                for _ in range(int(exponent) - 1):
                    temporary = f"_mul{self._mul_count}"
                    self._mul_count += 1
                    self.intermediates.append(
                        f"wire signed [{2 * self.q.data_width - 1}:0] {temporary} = {previous} * {left};"
                    )
                    previous = self._trunc(temporary)
                return previous
            if kind in {"sqrt", "cbrt"}:
                if self.q.function_lowering == "v2":
                    return self._emit_unit(kind, left)
                if kind == "cbrt":
                    return self._emit_lut_call("_cbrt_lut", left, self._cbrt_lut_entries())
                return self._emit_lut_call(
                    "_sqrt_lut",
                    left,
                    self._sqrt_lut_entries(),
                    lut_min=expr_lut_tables.SQRT_LUT_MIN,
                    lut_step=expr_lut_tables.SQRT_LUT_STEP,
                )
            return self._emit_unit(
                power_program(self.q.data_width, self.q.fraction, exponent),
                left,
                additional=(right,) if exponent is None else (),
            )
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        """Encode a signed source literal, or apply a unary operation to a value."""
        literal = signed_numeric_literal(node)
        if literal is not None:
            value = float(literal)
            if self.q.signed and value == self.q.min_value:
                # Carry the exact negative word into wide arithmetic without an
                # implicit widening of the signed-minimum bit pattern.
                width = 2 * self.q.data_width
                minimum_word = (1 << width) - (1 << (self.q.data_width - 1))
                return f"{width}'sh{minimum_word:x}"
            return self.q.encode_signed_literal(value)
        operand: str = self._value(node.operand)
        if isinstance(node.op, ast.USub):
            return f"(-{operand})"
        if isinstance(node.op, ast.UAdd):
            return str(operand)
        raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")

    def visit_Name(self, node: ast.Name) -> str:
        """Resolve a Python name to its Verilog equivalent."""
        name = node.id
        if name in self.state_vars:
            return f"{self.state_vars[name]}_reg"
        if name in self.param_map:
            return self.param_map[name]
        if name == "I":
            return "I_t"
        if name in expr_lut_tables.NAMED_CONSTANTS:
            # The Python model binds ``pi``; an undeclared ``pi`` net would not elaborate.
            return str(self.q.encode_signed_literal(expr_lut_tables.NAMED_CONSTANTS[name]))
        # Any other name would be a net declared nowhere, which the RTL does not
        # elaborate; the Python model may read it from its step's inputs instead.
        raise RtlCompileRefusal(
            f"the equation reads {name!r}, which is not a state, a parameter or a constant "
            "of this neuron; the RTL has no signal for it"
        )

    def visit_Constant(self, node: ast.Constant) -> str:
        """Encode a numeric constant as a Verilog signed literal in Q-format."""
        val: float = float(node.value) if isinstance(node.value, (int, float)) else 0.0
        return str(self.q.encode_signed_literal(val))

    def visit_Compare(self, node: ast.Compare) -> str:
        """Emit Verilog for comparison operators (>, >=, <, <=)."""
        # A nested comparison is a number here: 1.0 or 0.0, as in the model.
        left: str = self._value(node.left)
        results: list[str] = []
        for op, comp in zip(node.ops, node.comparators):
            right: str = self._value(comp)
            a, b = self._wide(left), self._wide(right)
            if isinstance(op, ast.Gt):
                results.append(f"({a} > {b})")
            elif isinstance(op, ast.GtE):
                results.append(f"({a} >= {b})")
            elif isinstance(op, ast.Lt):
                results.append(f"({a} < {b})")
            elif isinstance(op, ast.LtE):
                results.append(f"({a} <= {b})")
            else:
                raise ValueError(f"Unsupported comparison: {type(op).__name__}")
            left = right
        return " && ".join(results)

    def visit_IfExp(self, node: ast.IfExp) -> str:
        """Emit Verilog for a conditional expression ``body if test else orelse``.

        Lowers a Python piecewise/ternary expression to a Verilog ``?:`` select,
        reusing :meth:`visit_Compare` for the boolean test. This lets a schema
        express a piecewise map branch (for example the Rulkov 2002 fast map) in the
        same combinational datapath the arithmetic nodes already use.
        """
        test = self._condition(node.test)
        body: str = self._value(node.body)
        orelse: str = self._value(node.orelse)
        return f"(({test}) ? ({body}) : ({orelse}))"

    def visit_BoolOp(self, node: ast.BoolOp) -> str:
        """Emit ``and`` / ``or`` over comparisons as a one-bit condition.

        Only comparisons and nested boolean operations are accepted: Python's
        ``and``/``or`` return an operand, which for numbers is not a truth value.
        """
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        parts = []
        for value in node.values:
            if not isinstance(value, (ast.Compare, ast.BoolOp)):
                raise ValueError("'and' / 'or' operands must be comparisons in Verilog compilation")
            parts.append(f"({self.visit(value)})")
        return f"({joiner.join(parts)})"

    def visit_Call(self, node: ast.Call) -> str:
        """Emit Verilog for function calls."""
        if not isinstance(node.func, ast.Name):
            raise ValueError(f"Only named function calls supported, got {ast.dump(node.func)}")
        fname = node.func.id
        if len(node.args) < 1:
            raise ValueError(f"Function {fname} requires at least 1 argument")
        if fname not in expr_lut_tables.SUPPORTED_FUNCTIONS:
            raise RtlCompileRefusal(f"Unsupported function '{fname}' in Verilog compilation.")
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
        if fname == "exp":
            return self._emit_lut_call("_exp_lut", arg, self._exp_lut_entries())
        elif fname == "log":
            return self._emit_lut_call(
                "_log_lut",
                arg,
                self._log_lut_entries(),
                lut_min=expr_lut_tables.LOG_LUT_MIN,
                lut_step=expr_lut_tables.LOG_LUT_STEP,
            )
        elif fname == "sqrt":
            return self._emit_lut_call(
                "_sqrt_lut",
                arg,
                self._sqrt_lut_entries(),
                lut_min=expr_lut_tables.SQRT_LUT_MIN,
                lut_step=expr_lut_tables.SQRT_LUT_STEP,
            )
        elif fname == "tanh":
            return self._emit_lut_call("_tanh_lut", arg, self._tanh_lut_entries())
        elif fname == "cosh":
            return self._emit_lut_call("_cosh_lut", arg, self._cosh_lut_entries())
        elif fname == "exprel":
            return self._emit_lut_call("_exprel_lut", arg, self._exprel_lut_entries())
        elif fname in ("sigmoid", "expit"):
            return self._emit_lut_call("_sigmoid_lut", arg, self._sigmoid_lut_entries())
        elif fname == "sin":
            return self._emit_lut_call("_sin_lut", arg, self._sin_lut_entries())
        elif fname == "cos":
            return self._emit_lut_call("_cos_lut", arg, self._cos_lut_entries())
        elif fname == "abs":
            return f"(({self._wide(arg)} < 0) ? (-{arg}) : {arg})"
        elif fname == "clip":
            lo: str = self._value(node.args[1])
            hi: str = self._value(node.args[2])
            # numpy.clip is minimum(maximum(x, lo), hi): with lo > hi the result is hi.
            raised = f"(({self._wide(arg)} < {self._wide(lo)}) ? {lo} : {arg})"
            return f"(({self._wide(raised)} > {self._wide(hi)}) ? {hi} : {raised})"
        # max / min over every argument, folded left as Python's builtin compares them.
        cmp = ">" if fname == "max" else "<"
        result = arg
        for extra in node.args[1:]:
            b: str = self._value(extra)
            result = f"(({self._wide(result)} {cmp} {self._wide(b)}) ? {result} : {b})"
        return result

    def _emit_unit(
        self, function: str | Program, arg: str, *, additional: Sequence[str] = ()
    ) -> str:
        """Emit one ``v2`` function unit inline; return the ``data_width``-bit result wire.

        The unit's 64-bit integer program
        (:func:`sc_neurocore.compiler.function_unit_programs.program`) becomes uniquely
        named wires and table cases; its result is already saturated to the word,
        so taking the low ``data_width`` bits is exact.
        """
        prefix = f"_fu{self._mul_count}"
        self._mul_count += 1
        dw = self.q.data_width
        arg_w = f"{prefix}_arg"
        label = function if isinstance(function, str) else "power"
        self.intermediates.append(f"// v2 function unit: {label}")
        self.intermediates.append(f"wire signed [{dw - 1}:0] {arg_w} = {arg};")
        extra_args = []
        for index, value in enumerate(additional, 1):
            name = f"{prefix}_arg{index}"
            self.intermediates.append(f"wire signed [{dw - 1}:0] {name} = {value};")
            extra_args.append(name)
        lines, out = emit_verilog(
            program(function, dw, self.q.fraction) if isinstance(function, str) else function,
            prefix,
            arg_w,
            additional_arguments=extra_args,
        )
        self.intermediates.extend(lines)
        result = f"{prefix}_out"
        self.intermediates.append(f"wire signed [{dw - 1}:0] {result} = {out}[{dw - 1}:0];")
        return result

    def _emit_random(self, kind: str, node: ast.Call) -> str:
        """Emit one ``rand``/``randn``/``poisson`` draw; return the ``data_width``-bit result wire.

        The unit reads the module's ``rng_step`` register and its ``P_RNG_SEED`` and
        ``P_RNG_STREAM`` parameters, which the module emitter declares when any
        expression draws (:mod:`sc_neurocore.compiler.random_unit_programs`).
        """
        prefix = f"_rnd{self._mul_count}"
        self._mul_count += 1
        dw = self.q.data_width
        externs = {"step": "rng_step", "seed": "P_RNG_SEED", "stream": "P_RNG_STREAM"}
        site = expr_lut_tables.random_site(kind, node)
        lam = expr_lut_tables.poisson_mean(node) if kind == "poisson" else None
        argument = "1'b0"
        if kind == "poisson_grid":
            # The mean, evaluated like any expression and hoisted to a word.
            argument = f"{prefix}_arg"
            self.intermediates.append(
                f"wire signed [{dw - 1}:0] {argument} = {self._value(node.args[0])};"
            )
        unit_kind = (
            "randn_exact" if kind == "randn" and self.q.random_precision == "exact" else kind
        )
        unit = random_program(unit_kind, site, dw, self.q.fraction, lam)
        self.intermediates.append(f"// {kind}() draw, call site {site}")
        if unit_kind != kind:
            self.intermediates.append("// exact mode: 60-bit internals (exact_normal)")
        lines, out = emit_verilog(unit, prefix, argument, externs)
        self.intermediates.extend(lines)
        result = f"{prefix}_out"
        self.intermediates.append(f"wire signed [{dw - 1}:0] {result} = {out}[{dw - 1}:0];")
        return result

    def _emit_lut_call(
        self,
        lut_name: str,
        arg: str,
        entries: list[int],
        *,
        lut_min: float = -16.0,
        lut_step: float = 0.125,
    ) -> str:
        """Emit an ``len(entries)``-entry LUT over ``[lut_min, lut_min + N*step)``.

        ``lut_step`` must be a power of two so the index reduces to a shift. The
        index saturates to ``[0, N-1]``, so arguments outside the table clamp to its
        endpoints instead of wrapping (essential for steep functions whose argument
        leaves the tabulated range, e.g. Hodgkin-Huxley gating).
        """
        import math

        n = len(entries)
        idx_bits = max(1, (n - 1).bit_length())
        lut_id = f"{lut_name}{self._mul_count}"
        self._mul_count += 1
        dw = self.q.data_width
        frac = self.q.fraction
        s = round(-math.log2(lut_step))  # lut_step == 2**(-s)
        shift = frac - s
        min_q = round(lut_min * (1 << frac))
        # Hold the offset sum, any left shift, and the positive signed table bound;
        # narrow inputs still need idx_bits+1 bits to represent the last entry.
        ow = max(expr_lut_tables.lut_offset_width(dw, min_q, max(0, -shift)), idx_bits + 1)
        # Entries a word of this width cannot hold are saturated, not wrapped.
        entries = expr_lut_tables.saturate_entries(entries, dw)
        self.intermediates.append(
            f"// {lut_name} lookup table ({n} entries over "
            f"[{lut_min}, {lut_min + n * lut_step}), step {lut_step})"
        )
        # Hoist the argument to a wire so the sign-extension bit-select is valid even
        # when the argument is a compound expression.
        arg_w = f"{lut_id}_arg"
        self.intermediates.append(f"wire signed [{dw - 1}:0] {arg_w} = {arg};")
        ext = (
            f"{{{ow - dw}{{{arg_w}[{dw - 1}]}}}}, {arg_w}"
            if ow > dw + 1
            else f"{{{arg_w}[{dw - 1}]}}, {arg_w}"
        )
        op = "-" if min_q >= 0 else "+"
        shift_op = f">>> {shift}" if shift >= 0 else f"<<< {-shift}"
        raw = f"{lut_id}_raw"
        self.intermediates.append(
            # A concatenation is unsigned in Verilog: without $signed the offset sum
            # and the shift are unsigned, and an argument below the table's first
            # point indexes its last entry instead of clamping to the first.
            f"wire signed [{ow - 1}:0] {raw} = ($signed({{{ext}}}) {op} {ow}'sd{abs(min_q)}) "
            f"{shift_op};"
        )
        idx_wire = f"{lut_id}_idx"
        self.intermediates.append(
            f"wire [{idx_bits - 1}:0] {idx_wire} = "
            f"({raw} < 0) ? {idx_bits}'d0 : "
            f"(({raw} > {ow}'sd{n - 1}) ? {idx_bits}'d{n - 1} : {raw}[{idx_bits - 1}:0]);"
        )
        result_wire = f"{lut_id}_out"
        lines = [f"reg signed [{dw - 1}:0] {result_wire};"]
        lines.append(f"always @(*) case ({idx_wire})")
        for i, val in enumerate(entries):
            # A negative value must be written -W'sdN, not W'sd-N (malformed Verilog).
            literal = f"-{dw}'sd{-val}" if val < 0 else f"{dw}'sd{val}"
            lines.append(f"    {idx_bits}'d{i}: {result_wire} = {literal};")
        lines.append(f"    default: {result_wire} = {dw}'sd0;")
        lines.append("endcase")
        for line in lines:
            self.intermediates.append(line)
        return result_wire

    def _sym_points(self) -> list[float]:
        """Return the shared 256-point symmetric sample grid over [-16, 16)."""
        return expr_lut_tables.symmetric_sample_points()

    def _exp_lut_entries(self) -> list[int]:
        """Quantised ``exp`` LUT for this word's width and fraction."""
        return expr_lut_tables.exp_lut_entries(self.q.data_width, self.q.fraction)

    def _log_lut_entries(self) -> list[int]:
        """Quantised ``log`` LUT for this word's fraction."""
        return expr_lut_tables.log_lut_entries(self.q.fraction)

    def _sqrt_lut_entries(self) -> list[int]:
        """Quantised ``sqrt`` LUT for this word's fraction."""
        return expr_lut_tables.sqrt_lut_entries(self.q.fraction)

    def _tanh_lut_entries(self) -> list[int]:
        """Quantised ``tanh`` LUT for this word's fraction."""
        return expr_lut_tables.tanh_lut_entries(self.q.fraction)

    def _cosh_lut_entries(self) -> list[int]:
        """Quantised ``cosh`` LUT for this word's width and fraction."""
        return expr_lut_tables.cosh_lut_entries(self.q.data_width, self.q.fraction)

    def _cbrt_lut_entries(self) -> list[int]:
        """Quantised cube-root LUT for this word's fraction."""
        return expr_lut_tables.cbrt_lut_entries(self.q.fraction)

    def _exprel_lut_entries(self) -> list[int]:
        """Quantised ``exprel`` LUT for this word's width and fraction."""
        return expr_lut_tables.exprel_lut_entries(self.q.data_width, self.q.fraction)

    def _sigmoid_lut_entries(self) -> list[int]:
        """Quantised logistic-sigmoid LUT for this word's fraction."""
        return expr_lut_tables.sigmoid_lut_entries(self.q.fraction)

    def _sin_lut_entries(self) -> list[int]:
        """Quantised ``sin`` LUT for this word's fraction."""
        return expr_lut_tables.sin_lut_entries(self.q.fraction)

    def _cos_lut_entries(self) -> list[int]:
        """Quantised ``cos`` LUT for this word's fraction."""
        return expr_lut_tables.cos_lut_entries(self.q.fraction)

    def generic_visit(self, node: ast.AST) -> str:
        """Raise an error for any unsupported AST node type."""
        raise ValueError(f"Unsupported AST node for Verilog: {type(node).__name__}")


_COLLAPSING = (ast.Mult, ast.Div, ast.Mod, ast.Pow, ast.FloorDiv)


def _word_terms(node: ast.AST) -> int:
    """Return how many word-sized addends an expression's value can sum.

    Products, quotients, powers, remainders and look-up tables are narrowed to
    the word, so each counts once; sums and differences add their terms, and a
    select or clamp is as large as its largest branch.
    """
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, _COLLAPSING):
            return 1
        return _word_terms(node.left) + _word_terms(node.right)
    if isinstance(node, ast.UnaryOp):
        return _word_terms(node.operand)
    if isinstance(node, ast.IfExp):
        return max(_word_terms(node.body), _word_terms(node.orelse))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"abs", "clip", "max", "min"}:
            return max(_word_terms(arg) for arg in node.args)
    return 1


def _require_wide_headroom(root: ast.AST, q: Q88) -> None:
    """Refuse an expression whose unwrapped value could exceed ``2*data_width`` bits.

    Sums, divide operands and comparisons are carried at ``2*data_width`` bits
    so they match the bit-true kernel, which carries them at 64. That is exact
    only while no sum of word-sized terms can leave ``2*data_width`` bits.
    """
    limit = (1 << q.data_width) - 1
    for node in ast.walk(root):
        terms = _word_terms(node)
        if terms > limit:
            raise ValueError(
                f"An expression sums {terms} word-sized terms; at {q.data_width} bits "
                f"the {2 * q.data_width}-bit datapath holds at most {limit} exactly."
            )


def _emit_expr(
    expr_str: str,
    state_vars: dict[str, str],
    param_map: dict[str, str],
    q: Q88,
    *,
    mul_start: int = 0,
    trunc_start: int = 0,
    pipeline: bool = False,
    pipeline_points: set[str] | None = None,
    condition: bool = False,
) -> tuple[str, list[str], int, int, list[str]]:
    """Emit a numeric equation expression or a one-bit condition."""
    tree = ast.parse(expr_str, mode="eval")
    _require_wide_headroom(tree.body, q)
    emitter = _VerilogExprEmitter(
        state_vars,
        param_map,
        q,
        mul_start=mul_start,
        trunc_start=trunc_start,
    )
    emitter._pipeline = pipeline
    if pipeline_points:
        emitter._pipeline_points = pipeline_points
    result = emitter._condition(tree.body) if condition else emitter._value(tree.body)
    return (
        result,
        emitter.intermediates,
        emitter._mul_count,
        emitter._trunc_count,
        emitter._pipeline_regs,
    )
