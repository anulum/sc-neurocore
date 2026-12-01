# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Independent typed word references

"""Model canonical typed words for bit-true traces and bounded checking."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass

_BINARY: dict[str, tuple[Callable[[int, int], int], str]] = {
    "add": (operator.add, "+"),
    "sub": (operator.sub, "-"),
    "mul": (operator.mul, "*"),
    "and": (operator.and_, "&"),
    "or": (operator.or_, "|"),
    "xor": (operator.xor, "^"),
    "cmp_eq": (operator.eq, "=="),
    "cmp_ne": (operator.ne, "!="),
    "cmp_lt": (operator.lt, "<"),
    "cmp_le": (operator.le, "<="),
    "cmp_gt": (operator.gt, ">"),
    "cmp_ge": (operator.ge, ">="),
}
_SHIFTS = {"shl": "<<", "lshr": ">>", "ashr": ">>>"}
_UNARY: dict[str, tuple[Callable[[int], int], str]] = {
    "neg": (operator.neg, "-"),
    "not": (operator.invert, "~"),
}
_ROUNDINGS = {"floor", "toward_zero", "half_up", "half_away", "half_even"}
_ARITIES = {
    **dict.fromkeys(_BINARY.keys() | _SHIFTS.keys() | {"div", "rem"}, 2),
    **dict.fromkeys(_UNARY.keys() | {"resize", "bitcast", "delay"}, 1),
    "select": 3,
    "round": 3,
    "clamp": 3,
}


@dataclass(frozen=True)
class WordInstruction:
    """Canonical opcode and the explicit result type and literal attributes."""

    opcode: str
    result_type: str
    shift: int = 0
    rounding: str = ""
    bounds: tuple[int, int] = (0, 0)

    def parameters(self) -> dict[str, str | int]:
        """Record the opcode and typed attributes consumed by the references."""
        data: dict[str, str | int] = {"opcode": self.opcode, "result_type": self.result_type}
        if self.opcode == "round":
            data.update(shift=self.shift, rounding=self.rounding)
        if self.opcode == "clamp":
            data.update(min=self.bounds[0], max=self.bounds[1])
        return data


def parse_instruction(text: str) -> tuple[WordInstruction, tuple[str, ...]]:
    """Read the opcode, ordered SSA choices and explicit scalar attributes."""
    body, separator, result_type = text.rpartition(" : ")
    kind, _, raw = body.partition(" ")
    args = tuple(item.strip() for item in raw.split(","))
    if not separator or kind not in _ARITIES or len(args) != _ARITIES[kind]:
        raise ValueError(f"invalid typed word instruction {text!r}")
    if kind == "round":
        if args[2] not in _ROUNDINGS:
            raise ValueError(f"invalid typed word rounding {args[2]!r}")
        return WordInstruction(kind, result_type, int(args[1]), args[2]), args[:1]
    if kind == "clamp":
        bounds = int(args[1]), int(args[2])
        if bounds[0] > bounds[1]:
            raise ValueError("typed word clamp bounds must be ordered")
        return WordInstruction(kind, result_type, bounds=bounds), args[:1]
    return WordInstruction(kind, result_type), args


def _signed(word: int, width: int) -> int:
    """Decode a bounded raw word as a two's-complement integer."""
    return word - (1 << width) if word & (1 << (width - 1)) else word


def _rounded(value: int, instruction: WordInstruction) -> int:
    """Round the mathematical quotient using a nonnegative residual."""
    divisor = 1 << instruction.shift
    lower, residue = divmod(value, divisor)
    mode = instruction.rounding
    if mode == "floor":
        return lower
    if mode == "toward_zero":
        return lower + int(value < 0 and residue != 0)
    halfway = residue * 2 == divisor
    accept_tie = mode == "half_up" or (mode == "half_away" and value >= 0)
    accept_tie |= mode == "half_even" and bool(lower & 1)
    return lower + int(residue * 2 > divisor or (halfway and accept_tie))


def evaluate_word(
    instruction: WordInstruction, words: tuple[int, ...], source_width: int, signed: bool
) -> int:
    """Compute one combinational result as an integer before modular narrowing."""
    kind = instruction.opcode
    raw = words[0]
    if kind == "select":
        return words[1] if raw else words[2]
    if kind == "bitcast":
        return raw
    lhs = _signed(raw, source_width) if signed else raw
    if kind == "resize":
        return lhs
    if kind == "clamp":
        low, high = instruction.bounds
        return min(high, max(low, lhs))
    if kind == "round":
        return _rounded(lhs, instruction)
    if kind in _UNARY:
        return int(_UNARY[kind][0](lhs))
    if kind in _SHIFTS:
        shift = min(words[1], source_width)
        if kind == "shl":
            return raw << shift
        return (lhs if kind == "ashr" else raw) >> shift
    rhs = _signed(words[1], source_width) if signed else words[1]
    if kind in _BINARY:
        return int(_BINARY[kind][0](lhs, rhs))
    if rhs == 0:
        return 0
    quotient = abs(lhs) // abs(rhs)
    if (lhs < 0) != (rhs < 0):
        quotient = -quotient
    return quotient if kind == "div" else lhs - quotient * rhs


def _literal(width: int, number: int) -> str:
    """Represent a raw literal with explicit physical width."""
    return f"{width}'h{number % (1 << width):x}"


def _round_expression(
    name: str, source: str, width: int, signed: bool, instruction: WordInstruction
) -> str:
    """Emit magnitude rounding with a separate result-sign correction."""
    shift = instruction.shift
    if shift == 0:
        return f"wire [{width - 1}:0] {name} = {source};"
    negative = f"{source}[{width - 1}]" if signed else "1'b0"
    magnitude, quotient, residue = f"{name}_magnitude", f"{name}_quotient", f"{name}_residue"
    mode = instruction.rounding
    tie = {
        "half_up": f"!{negative}",
        "half_away": "1'b1",
        "half_even": f"{quotient}[0]",
    }
    if mode in tie:
        half = _literal(shift, 1 << (shift - 1))
        increment = f"({residue} > {half}) || ({residue} == {half} && {tie[mode]})"
    else:
        increment = f"{negative} && ({residue} != 0)" if mode == "floor" else "1'b0"
    rounded = f"{name}_rounded"
    return (
        f"wire [{width - 1}:0] {magnitude} = {negative} ? -{source} : {source};\n"
        f"wire [{width - 1}:0] {quotient} = {magnitude} >> {shift};\n"
        f"wire [{shift - 1}:0] {residue} = {magnitude};\n"
        f"wire [{width - 1}:0] {rounded} = {quotient} + ({increment});\n"
        f"wire [{width - 1}:0] {name} = {negative} ? -{rounded} : {rounded};"
    )


def symbolic_word(
    name: str, instruction: WordInstruction, sources: tuple[str, ...], width: int, signed: bool
) -> str:
    """Build a Verilog reference from the physical operand words."""
    kind = instruction.opcode
    raw = sources[0]
    cast = "$signed" if signed else "$unsigned"
    lhs = f"{cast}({raw})"
    if kind == "round":
        return _round_expression(name, raw, width, signed, instruction)
    if kind == "select":
        expression = f"{raw} ? {sources[1]} : {sources[2]}"
    elif kind == "bitcast":
        expression = raw
    elif kind == "resize":
        expression = lhs
    elif kind == "clamp":
        lo, hi = (f"{cast}({_literal(width, bound)})" for bound in instruction.bounds)
        expression = f"{lhs} < {lo} ? {lo} : {lhs} > {hi} ? {hi} : {lhs}"
    elif kind in _UNARY:
        expression = f"{_UNARY[kind][1]}{lhs}"
    elif kind in _SHIFTS:
        value = lhs if kind == "ashr" else f"$unsigned({raw})"
        expression = f"{value} {_SHIFTS[kind]} $unsigned({sources[1]})"
    else:
        rhs = f"{cast}({sources[1]})"
        if kind in _BINARY:
            expression = f"{lhs} {_BINARY[kind][1]} {rhs}"
        else:
            op = "/" if kind == "div" else "%"
            # Keep both conditional branches signed for signed division and remainder.
            zero = f"{cast}({_literal(width, 0)})"
            expression = f"({rhs} == 0) ? {zero} : {lhs} {op} {rhs}"
    return f"wire [{width - 1}:0] {name} = {expression};"


def register_update(
    name: str, next_word: str, width: int, initial: int, enable: str | None = None
) -> str:
    """Commit the reset word or one pre-edge input to a declared register."""
    update = next_word if enable is None else f"{enable} ? {next_word} : {name}"
    return (
        f"always @(posedge clk or negedge rst_n)\n"
        f"    if (!rst_n) {name} <= {_literal(width, initial)};\n"
        f"    else {name} <= {update};"
    )
