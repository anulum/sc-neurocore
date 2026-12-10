# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — function lowering v2: one integer program per unit, emitted to Verilog, C and Rust

"""Emit one straight-line signed integer program for every target.

Each ``v2`` function unit (:mod:`sc_neurocore.compiler.function_unit_programs`) is
built as a list of :class:`Step` values over signed 64- or 128-bit integers.
The same list is

* evaluated in Python (:meth:`Program.evaluate`), so the program can be checked
  against the independent reference :mod:`sc_neurocore.compiler.function_units`;
* emitted as signed Verilog wires and ``case`` tables;
* emitted as C ``int64_t`` or ``__int128`` and Rust ``i64`` or ``i128`` locals.

The function builders bound every value to the chosen signed program width.
Left shifts are emitted as multiplications in C and Rust (a left shift of a
negative value is undefined in C); right shifts are arithmetic and floor;
division truncates towards zero; variable shift amounts are clamped to
``[0, word_bits - 1]`` before use, and both sides of a select are always computed, so no
shift amount is ever negative.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class Step:
    """One assignment ``name = op(args)`` of a program.

    Parameters
    ----------
    name : str
        Local name, unique within the program.
    op : str
        Operation, one of ``const, add, sub, mul, div, neg, shl, shr, shl_var,
        shr_var, mask, xor, lt, le, eq, select, table, input, extern``.
    args : tuple[str, ...]
        Operand names, in operation order.
    value : int
        Constant value (``const``), constant shift (``shl``, ``shr``), mask bits
        (``mask``), operand index (``input``), or coefficient position 0–2 (``table``).
    table : str
        Table name for ``table``; input name for ``extern``.

    """

    name: str
    op: str
    args: tuple[str, ...] = ()
    value: int = 0
    table: str = ""


@dataclass(slots=True)
class Program:
    """A straight-line program with indexed inputs and one output.

    Parameters
    ----------
    tables : dict[str, tuple[tuple[int, int, int], ...]]
        Coefficient tables referenced by ``table`` steps.
    word_bits : {64, 128}, optional
        Signed intermediate width. Wide exponential and trigonometric units use 128 bits.

    """

    tables: dict[str, tuple[tuple[int, int, int], ...]] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    output: str = ""
    _count: int = 0
    word_bits: Literal[64, 128] = 64

    def _add(self, op: str, args: Sequence[str] = (), value: int = 0, table: str = "") -> str:
        """Append an instruction from the fixed opcode vocabulary of the public builders."""
        name = f"t{self._count}"
        self._count += 1
        self.steps.append(Step(name, op, tuple(args), value, table))
        return name

    # -- construction -------------------------------------------------------------------------
    def input(self, index: int = 0) -> str:
        """Return a reference to a signed input code.

        Parameters
        ----------
        index : int, optional
            Zero-based operand index. Repeated references read the same operand.

        Returns
        -------
        str
            The input step's local name.

        Raises
        ------
        ValueError
            If the index is not a non-negative integer (booleans excluded).
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("input index must be a non-negative integer")
        return self._add("input", value=index)

    def _check_input_count(self, count: int) -> None:
        required = 1 + max((step.value for step in self.steps if step.op == "input"), default=0)
        if count != required:
            raise ValueError(f"program needs exactly {required} input code(s), got {count}")

    def const(self, value: int) -> str:
        """Return a constant whose magnitude fits the signed intermediate width."""
        limit = 1 << (self.word_bits - 1)
        if not -limit < value < limit:
            raise ValueError(f"constant {value} does not fit {self.word_bits} bits")
        return self._add("const", value=value)

    def add(self, a: str, b: str) -> str:
        """Return the name of the signed sum ``a + b``."""
        return self._add("add", (a, b))

    def sub(self, a: str, b: str) -> str:
        """Return the name of the signed difference ``a - b``."""
        return self._add("sub", (a, b))

    def mul(self, a: str, b: str) -> str:
        """Return the name of the signed product ``a · b``."""
        return self._add("mul", (a, b))

    def div(self, a: str, b: str) -> str:
        """Return ``a / b`` truncated towards zero; ``b`` must not be zero where selected."""
        return self._add("div", (a, b))

    def neg(self, a: str) -> str:
        """Return the name of the signed negation ``-a``."""
        return self._add("neg", (a,))

    def shl(self, a: str, amount: int) -> str:
        """Return ``a · 2**amount`` for a constant ``amount >= 0``."""
        return self._add("shl", (a,), amount)

    def shr(self, a: str, amount: int) -> str:
        """Return ``floor(a / 2**amount)`` for a constant ``amount >= 0``."""
        return self._add("shr", (a,), amount)

    def shl_var(self, a: str, amount: str) -> str:
        """Return ``a · 2**clamp(amount, 0, 63)``."""
        return self._add("shl_var", (a, amount))

    def shr_var(self, a: str, amount: str) -> str:
        """Return ``floor(a / 2**clamp(amount, 0, 63))``."""
        return self._add("shr_var", (a, amount))

    def xor(self, a: str, b: str) -> str:
        """Return the bitwise exclusive or of ``a`` and ``b``."""
        return self._add("xor", (a, b))

    def extern(self, name: str) -> str:
        """Return a named external input (a step counter, a seed), bound at emission or evaluation."""
        return self._add("extern", table=name)

    def mask(self, a: str, bits: int) -> str:
        """Return the low ``bits`` bits of ``a`` (non-negative)."""
        return self._add("mask", (a,), bits)

    def lt(self, a: str, b: str) -> str:
        """Return 1 if ``a < b`` else 0."""
        return self._add("lt", (a, b))

    def le(self, a: str, b: str) -> str:
        """Return 1 if ``a <= b`` else 0."""
        return self._add("le", (a, b))

    def eq(self, a: str, b: str) -> str:
        """Return 1 if ``a == b`` else 0."""
        return self._add("eq", (a, b))

    def select(self, condition: str, when_true: str, when_false: str) -> str:
        """Return ``when_true`` if ``condition`` is non-zero, else ``when_false``."""
        return self._add("select", (condition, when_true, when_false))

    def lookup(self, table: str, index: str, coefficient: int) -> str:
        """Return coefficient ``0``, ``1`` or ``2`` of ``tables[table][index]``."""
        if table not in self.tables:
            raise ValueError(f"unknown table {table!r}")
        return self._add("table", (index,), coefficient, table)

    # -- evaluation ---------------------------------------------------------------------------
    def evaluate(
        self,
        code: int,
        externs: dict[str, int] | None = None,
        *,
        additional_inputs: Sequence[int] = (),
    ) -> int:
        """Evaluate signed input codes and check each step against the program width.

        Parameters
        ----------
        code : int
            Signed input code at index zero; retained for constant programs too.
        externs : dict[str, int], optional
            Values of the program's named external inputs.
        additional_inputs : sequence of int, optional
            Codes at indices one onwards, in order. The highest referenced index
            determines the exact number required, including intervening indices.
            These operands are separate from the named seed/step inputs.

        Returns
        -------
        int
            The output value.

        Raises
        ------
        OverflowError
            If any intermediate leaves the selected signed range.
        ValueError
            If any required operand is missing or extra operands are supplied.

        """
        inputs = (code, *additional_inputs)
        self._check_input_count(len(inputs))
        values: dict[str, int] = {}
        bound = externs or {}
        for step in self.steps:
            if step.op == "extern":
                values[step.name] = _check(step, bound[step.table], self.word_bits)
                continue
            values[step.name] = _check(
                step, _apply(step, values, inputs, self.tables, self.word_bits), self.word_bits
            )
        return values[self.output]


def _clamp_shift(amount: int, word_bits: int) -> int:
    return max(0, min(word_bits - 1, amount))


def _apply(
    step: Step,
    values: dict[str, int],
    inputs: Sequence[int],
    tables: dict[str, tuple[tuple[int, int, int], ...]],
    word_bits: int,
) -> int:
    a = [values[name] for name in step.args]
    op = step.op
    if op == "input":
        return inputs[step.value]
    if op == "const":
        return step.value
    if op in ("add", "sub", "mul"):
        return a[0] + a[1] if op == "add" else a[0] - a[1] if op == "sub" else a[0] * a[1]
    if op == "div":
        if a[1] == 0:
            return 0  # an unselected branch: both sides of a select are computed
        quotient = abs(a[0]) // abs(a[1])
        return -quotient if (a[0] < 0) != (a[1] < 0) else quotient
    if op == "neg":
        return -a[0]
    if op == "shl":
        return a[0] << step.value
    if op == "shr":
        return a[0] >> step.value
    if op == "shl_var":
        return a[0] << _clamp_shift(a[1], word_bits)
    if op == "shr_var":
        return a[0] >> _clamp_shift(a[1], word_bits)
    if op == "mask":
        return a[0] & ((1 << step.value) - 1)
    if op == "xor":
        return a[0] ^ a[1]
    if op in ("lt", "le", "eq"):
        return int(a[0] < a[1] if op == "lt" else a[0] <= a[1] if op == "le" else a[0] == a[1])
    if op == "select":
        return a[1] if a[0] else a[2]
    rows = tables[step.table]
    return rows[max(0, min(len(rows) - 1, a[0]))][step.value]


def _check(step: Step, value: int, word_bits: int) -> int:
    limit = 1 << (word_bits - 1)
    if not -limit < value < limit:
        raise OverflowError(f"step {step.name} ({step.op}) leaves {word_bits} bits: {value}")
    return value


# -- emission ---------------------------------------------------------------------------------
# C/Rust coefficient arrays carry this prefix; kernels declare them as 64-bit.
TABLE_PREFIX = "_fu_"
_BINARY = {"add": "+", "sub": "-", "mul": "*", "xor": "^"}
_COMPARE = {"lt": "<", "le": "<=", "eq": "=="}


def _v_const(value: int, word_bits: int) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{word_bits}'sd{abs(value)}"


def _v_clamp(amount: str, word_bits: int) -> str:
    zero = _v_const(0, word_bits)
    limit = _v_const(word_bits - 1, word_bits)
    return f"(({amount} < {zero}) ? {zero} : (({amount} > {limit}) ? {limit} : {amount}))"


def _verilog_expression(
    step: Step, a: list[str], arguments: Sequence[str], externs: dict[str, str], word_bits: int
) -> str:
    op = step.op
    zero = _v_const(0, word_bits)
    if op == "input":
        return f"$signed({arguments[step.value]})"
    if op == "extern":
        return f"$signed({externs[step.table]})"
    if op == "const":
        return _v_const(step.value, word_bits)
    if op in _BINARY:
        return f"{a[0]} {_BINARY[op]} {a[1]}"
    if op == "div":
        return f"({a[1]} == {zero}) ? {zero} : ({a[0]} / {a[1]})"
    if op == "neg":
        return f"-{a[0]}"
    if op == "shl":
        return f"{a[0]} <<< {step.value}"
    if op == "shr":
        return f"{a[0]} >>> {step.value}"
    if op == "shl_var":
        return f"{a[0]} <<< {_v_clamp(a[1], word_bits)}"
    if op == "shr_var":
        return f"{a[0]} >>> {_v_clamp(a[1], word_bits)}"
    if op == "mask":
        return f"{a[0]} & {_v_const((1 << step.value) - 1, word_bits)}"
    if op in _COMPARE:
        return f"({a[0]} {_COMPARE[op]} {a[1]}) ? {_v_const(1, word_bits)} : {zero}"
    return f"({a[0]} != {zero}) ? {a[1]} : {a[2]}"  # select


def emit_verilog(
    program: Program,
    prefix: str,
    argument: str,
    externs: dict[str, str] | None = None,
    *,
    additional_arguments: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Emit the program as Verilog module items.

    Parameters
    ----------
    program : Program
        The unit.
    prefix : str
        Unique wire prefix for this call site.
    argument : str
        Verilog expression of the signed input code at index zero.
    externs : dict[str, str], optional
        Verilog expression of each named external input (64 bits).
    additional_arguments : sequence of str, optional
        Signed input expressions at indices one onwards, in order.

    Returns
    -------
    tuple[list[str], str]
        Module items (wire declarations and ``always @(*)`` table cases) and the
        name of the signed output wire.

    Raises
    ------
    ValueError
        If the supplied operand count differs from the program's requirement.

    """
    arguments = (argument, *additional_arguments)
    program._check_input_count(len(arguments))
    lines: list[str] = []
    word_bits = program.word_bits
    zero = _v_const(0, word_bits)
    name = {step.name: f"{prefix}_{step.name}" for step in program.steps}
    for step in program.steps:
        target = name[step.name]
        a = [name[arg] for arg in step.args]
        if step.op == "table":
            rows = program.tables[step.table]
            lines.append(f"reg signed [{word_bits - 1}:0] {target};")
            lines.append(f"always @(*) case (({a[0]} < {zero}) ? {zero} : {a[0]})")
            for index, row in enumerate(rows):
                lines.append(f"    {index}: {target} = {_v_const(row[step.value], word_bits)};")
            lines.append(f"    default: {target} = {_v_const(rows[-1][step.value], word_bits)};")
            lines.append("endcase")
        else:
            expression = _verilog_expression(step, a, arguments, externs or {}, word_bits)
            lines.append(f"wire signed [{word_bits - 1}:0] {target} = {expression};")
    return lines, name[program.output]


def _c_wide_const(value: int) -> str:
    high, low = divmod(abs(value), 1 << 64)
    literal = f"(((__int128){high}ULL << 64) | (__int128){low}ULL)"
    return f"(-{literal})" if value < 0 else literal


def _c_expression(
    step: Step,
    a: list[str],
    arguments: Sequence[str],
    rust: bool,
    externs: dict[str, str],
    word_bits: int,
) -> str:
    op = step.op
    rust_word = f"i{word_bits}"
    c_word = "int64_t" if word_bits == 64 else "__int128"
    one = f"1{rust_word}" if rust else f"({c_word})1"
    limit = word_bits - 1

    def clamp(x: str) -> str:
        if rust:
            return f"(if {x} < 0 {{ 0 }} else if {x} > {limit} {{ {limit} }} else {{ {x} }})"
        return f"(({x}) < 0 ? 0 : (({x}) > {limit} ? {limit} : ({x})))"

    if op == "input":
        argument = arguments[step.value]
        return f"({argument}) as {rust_word}" if rust else f"({c_word})({argument})"
    if op == "extern":
        return (
            f"({externs[step.table]}) as {rust_word}"
            if rust
            else f"({c_word})({externs[step.table]})"
        )
    if op == "const":
        if rust:
            return f"{step.value}{rust_word}"
        if word_bits == 128:
            return _c_wide_const(step.value)
        return f"(int64_t){step.value}LL" if step.value >= 0 else f"(-(int64_t){-step.value}LL)"
    if op in _BINARY:
        return f"{a[0]} {_BINARY[op]} {a[1]}"
    if op == "div":
        if rust:
            return f"if {a[1]} == 0 {{ 0 }} else {{ {a[0]} / {a[1]} }}"
        return f"(({a[1]}) == 0 ? 0 : ({a[0]} / {a[1]}))"
    if op == "neg":
        return f"-{a[0]}"
    # A left shift of a negative value is undefined in C: multiply by the power of two.
    if op == "shl":
        return f"{a[0]} * ({one} << {step.value})"
    if op == "shr":
        return f"{a[0]} >> {step.value}"
    if op == "shl_var":
        return f"{a[0]} * ({one} << {clamp(a[1])})"
    if op == "shr_var":
        return f"{a[0]} >> {clamp(a[1])}"
    if op == "mask":
        mask = (1 << step.value) - 1
        constant = (
            _c_wide_const(mask)
            if not rust and word_bits == 128
            else f"{mask}{rust_word if rust else 'LL'}"
        )
        return f"{a[0]} & {constant}"
    if op in _COMPARE:
        return (
            f"({a[0]} {_COMPARE[op]} {a[1]}) as {rust_word}"
            if rust
            else f"({c_word})({a[0]} {_COMPARE[op]} {a[1]})"
        )
    if rust:
        return f"if {a[0]} != 0 {{ {a[1]} }} else {{ {a[2]} }}"
    return f"(({a[0]}) != 0 ? ({a[1]}) : ({a[2]}))"  # select


def emit_c(
    program: Program,
    prefix: str,
    argument: str,
    lang: str = "c",
    externs: dict[str, str] | None = None,
    *,
    additional_arguments: Sequence[str] = (),
) -> tuple[list[str], dict[str, list[int]], str]:
    """Emit the program as C or Rust statements.

    Parameters
    ----------
    program : Program
        The unit.
    prefix : str
        Unique local-name prefix for this call site.
    argument : str
        C/Rust expression of the signed input code at index zero.
    lang : str
        ``"c"`` or ``"rust"``.
    externs : dict[str, str], optional
        C/Rust expression of each named external input (64-bit).
    additional_arguments : sequence of str, optional
        Signed input expressions at indices one onwards, in order.

    Returns
    -------
    tuple[list[str], dict[str, list[int]], str]
        Statements, the tables to declare (flattened ``a, b, c`` triples keyed by
        array name ``TABLE_PREFIX + table``, the same for every call site) and the
        output local's name.

    Raises
    ------
    ValueError
        For a language other than ``"c"`` or ``"rust"``, or a supplied operand
        count different from the program's requirement.

    """
    if lang not in ("c", "rust"):
        raise ValueError(f"unknown language {lang!r}")
    arguments = (argument, *additional_arguments)
    program._check_input_count(len(arguments))
    rust = lang == "rust"
    statements: list[str] = []
    word_bits = program.word_bits
    c_word = "int64_t" if word_bits == 64 else "__int128"
    arrays: dict[str, list[int]] = {}
    name = {step.name: f"{prefix}_{step.name}" for step in program.steps}
    for step in program.steps:
        a = [name[arg] for arg in step.args]
        if step.op == "table":
            array = f"{TABLE_PREFIX}{step.table}"  # shared by every call site
            arrays.setdefault(array, [v for row in program.tables[step.table] for v in row])
            last = len(program.tables[step.table]) - 1
            if rust:
                index = (
                    f"if {a[0]} < 0 {{ 0 }} else if {a[0]} > {last} {{ {last} }} else {{ {a[0]} }}"
                )
                expression = f"{array}[({index}) as usize * 3 + {step.value}]"
                if word_bits == 128:
                    expression += " as i128"
            else:
                index = f"(({a[0]}) < 0 ? 0 : (({a[0]}) > {last} ? {last} : ({a[0]})))"
                expression = f"{array}[({index}) * 3 + {step.value}]"
        else:
            expression = _c_expression(step, a, arguments, rust, externs or {}, word_bits)
        local = name[step.name]
        statements.append(
            f"let {local}: i{word_bits} = {expression};"
            if rust
            else f"{c_word} {local} = {expression};"
        )
    return statements, arrays, name[program.output]


__all__ = ["TABLE_PREFIX", "Program", "Step", "emit_c", "emit_verilog"]
