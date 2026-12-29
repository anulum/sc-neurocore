# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What one neuron becomes at one fixed-point format

"""State what a neuron's generated RTL holds at one fixed-point format.

The contract reports the signed word that each source value would occupy,
including the result of wrapping a value outside the format. The equation
emitters reject blocking operands before generation. The report also describes
the look-up tables and whether the bit-true C kernel mirrors the RTL.

A format is *representable* for a neuron when no quantity leaves the format's
range and no parameter, constant, initial state, time step, literal divisor or
modulo period rounds to zero. A plain literal below the resolution, such as a
floating-point round-off guard, is reported but does not make the format
unrepresentable: the fixed-point comparison it guards is exact.

Tables and units retain their whole-format measured error against the Python
model's function (:mod:`sc_neurocore.compiler.lut_accuracy`). ``function_calls``
additionally reports each call's conservative encoded operand intervals and a
separate measurement on their mathematical-domain hull. State and input reads
start at the complete signed-word range. These are not trajectory invariants,
reachable-tuple proofs, propagated model-error bounds, timing closure, place and
route, or board measurements.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from ..neurons.equation_builder import EquationNeuron
from . import expr_lut_tables
from .arithmetic_analysis import ArithmeticAnalysis, analyse_arithmetic
from ._fixed_divisor import _FixedValue
from .signed_literals import literal_reciprocal, signed_numeric_literal
from .equation_lowering import (
    ZeroDivisorError,
    equation_expressions as _expressions,
    prepare_neuron,
)
from .lut_accuracy import LutAccuracy, measure
from .q_format import QFormat
from .verilog_compiler_config import Q88
from .power_accuracy import measure_power
from .function_call_domains import FunctionCallContract, function_call_contracts

HARDWARE_NUMERIC_CONTRACT_SCHEMA_VERSION = "sc-neurocore.hardware-numeric-contract.v1"

QuantityKind = Literal[
    "parameter",
    "constant",
    "initial_state",
    "time_step",
    "literal",
    "literal_divisor",
    "modulo_period",
    "divisor",
]
EncodingStatus = Literal["exact", "rounded", "underflows_to_zero", "out_of_range"]

NOT_STATED: tuple[str, ...] = (
    "the states reached beyond the first zero-drive step, which can still saturate or wrap",
    "the inputs a call actually reaches during a run: per-call argument intervals "
    "are conservative fixed-arithmetic hulls with unconstrained state and inputs; "
    "they do not prove trajectory invariants or operand correlations",
    "how a table's or unit's error propagates through the model to its state and spikes",
    "timing closure, place and route, and board behaviour",
)
"""What a hardware numeric contract does not establish."""

MIRROR_EVIDENCE = (
    "the generated C kernel is compared with the RTL by finite Icarus Verilog "
    "co-simulation on the tested stimuli; this is a check, not a proof"
)
"""What the bit-true mirror of the RTL rests on."""

_LUT_FUNCTIONS: dict[str, str] = {
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "tanh": "tanh",
    "cosh": "cosh",
    "exprel": "exprel",
    "sigmoid": "sigmoid",
    "expit": "sigmoid",
    "sin": "sin",
    "cos": "cos",
}


@dataclass(frozen=True, slots=True)
class EncodedQuantity:
    """One value the RTL encodes, and the value it holds there.

    Attributes
    ----------
    kind : QuantityKind
        Where the value comes from. ``literal_divisor`` is the reciprocal the
        compiler multiplies by when an expression divides by a literal.
    name : str
        The parameter, constant or state name, or where a literal appears.
    value : float
        The value the neuron declares.
    rtl_value : float
        The value the encoded word represents in the RTL.
    status : EncodingStatus
        ``exact``, ``rounded``, ``underflows_to_zero`` or ``out_of_range``.
    blocking : bool
        ``True`` when the status makes the format unrepresentable.

    """

    kind: QuantityKind
    name: str
    value: float
    rtl_value: float
    status: EncodingStatus
    blocking: bool

    @property
    def relative_error(self) -> float | None:
        """Return ``|rtl_value - value| / |value|``, or ``None`` for a zero value."""
        if self.value == 0.0:
            return None
        return abs(self.rtl_value - self.value) / abs(self.value)

    def describe(self) -> str:
        """Return a one-line statement of what the RTL holds."""
        return (
            f"{self.kind.replace('_', ' ')} {self.name}={self.value!r} becomes {self.rtl_value!r}"
        )

    def to_public_dict(self) -> dict[str, object]:
        """Return the JSON projection."""
        return {
            "kind": self.kind,
            "name": self.name,
            "value": self.value,
            "rtl_value": self.rtl_value,
            "status": self.status,
            "relative_error": self.relative_error,
            "blocking": self.blocking,
        }


@dataclass(frozen=True, slots=True)
class LookupTable:
    """One transcendental look-up table the datapath uses.

    Arguments outside ``[domain_min, domain_max)`` are clamped to the first or
    last entry. ``accuracy`` is the table's measured error at the contract's
    format against the Python model's function.
    """

    function: str
    domain_min: float
    domain_max: float
    step: float
    entries: int
    accuracy: LutAccuracy

    def to_public_dict(self) -> dict[str, object]:
        """Return the JSON projection."""
        return {
            "function": self.function,
            "domain_min": self.domain_min,
            "domain_max": self.domain_max,
            "step": self.step,
            "entries": self.entries,
            "outside_domain": "clamped to the first or last entry",
            "accuracy": self.accuracy.to_public_dict(),
        }


@dataclass(frozen=True, slots=True)
class FunctionUnit:
    """One ``v2`` function unit the datapath instantiates, with its measured error.

    Attributes
    ----------
    function : str
        A unary/binary function unit or one ``power`` operator specialization.
    accuracy : LutAccuracy
        Its error at the contract's format against the Python model's function.
        Binary measurements retain both operand ranges, the worst tuple, and
        distinguish a sampled maximum from the declared arithmetic bound.

    """

    function: str
    accuracy: LutAccuracy

    def to_public_dict(self) -> dict[str, object]:
        """Return the JSON projection."""
        return {"function": self.function, "accuracy": self.accuracy.to_public_dict()}


@dataclass(frozen=True, slots=True)
class HardwareNumericContract:
    """What one neuron's generated RTL holds at one fixed-point format.

    Attributes
    ----------
    q_format : str
        Studio label, ``Q<integer bits>.<fraction bits>``.
    data_width : int
        Word width.
    fraction : int
        Fraction bits.
    method : str
        The integration method the RTL realises.
    overflow : str
        Accumulate commit policy.
    rounding : str
        Multiply product policy.
    arithmetic : Mapping[str, object] | None
        The bit-true arithmetic statement when the generated C kernel mirrors
        this neuron, else ``None``.
    mirror_refusal : str
        Why no bit-true C kernel mirrors this neuron, or ``""``.
    quantities : tuple[EncodedQuantity, ...]
        Every encoded value, in declaration order, literals once each.
    lookup_tables : tuple[LookupTable, ...]
        The look-up tables the datapath uses (``lut-v1``).
    function_lowering : str, default='lut-v1'
        ``"lut-v1"`` or ``"v2"``.
    function_units : tuple[FunctionUnit, ...], default=()
        The function units the datapath instantiates (``v2``).
    random_precision : str, default='standard'
        ``"standard"`` or ``"exact"``: how ``randn()`` is lowered.
    function_calls : tuple[FunctionCallContract, ...], default=()
        Source-located approximation calls, conservative encoded argument bounds,
        and separate measurements on each call's mathematical-domain interval hull.
    cycles_per_step : int, default=1
        Clock cycles of one model step: the neuron's inner integration steps.
    divisor_refusal : str, default=""
        A proven zero hardware denominator, even without a finite real reference.
    arithmetic_analysis : ArithmeticAnalysis | None, default=None
        One zero-drive transition from reset for admissible RTL up to 64 bits.

    """

    q_format: str
    data_width: int
    fraction: int
    method: str
    overflow: str
    rounding: str
    arithmetic: Mapping[str, object] | None
    mirror_refusal: str
    quantities: tuple[EncodedQuantity, ...]
    lookup_tables: tuple[LookupTable, ...]
    function_lowering: str = "lut-v1"
    function_units: tuple[FunctionUnit, ...] = ()
    random_precision: str = "standard"
    function_calls: tuple[FunctionCallContract, ...] = ()
    cycles_per_step: int = 1
    divisor_refusal: str = ""
    arithmetic_analysis: ArithmeticAnalysis | None = None

    @property
    def resolution(self) -> float:
        """Return the value of one least-significant bit."""
        return 1.0 / (1 << self.fraction)

    @property
    def min_value(self) -> float:
        """Return the most negative representable value."""
        return -(1 << (self.data_width - 1)) / (1 << self.fraction)

    @property
    def max_value(self) -> float:
        """Return the greatest binary64 input within the signed interval."""
        return Q88(self.data_width, self.fraction).max_value

    @property
    def blocking(self) -> tuple[EncodedQuantity, ...]:
        """Return the quantities that make the format unrepresentable."""
        return tuple(quantity for quantity in self.quantities if quantity.blocking)

    @property
    def representable(self) -> bool:
        """Return whether every blocking check passes."""
        return not self.blocking and not self.divisor_refusal

    def refusal(self) -> str:
        """Return why the format is unrepresentable, or ``""``."""
        blocking = self.blocking
        if not blocking:
            return self.divisor_refusal
        return (
            f"{self.q_format} cannot hold this neuron (range [{self.min_value!r}, "
            f"{self.max_value!r}], resolution {self.resolution!r}): "
            + "; ".join(quantity.describe() for quantity in blocking)
        )

    def to_public_dict(self) -> dict[str, object]:
        """Return the path-free JSON projection."""
        return {
            "schema_version": HARDWARE_NUMERIC_CONTRACT_SCHEMA_VERSION,
            "q_format": self.q_format,
            "data_width": self.data_width,
            "fraction": self.fraction,
            "resolution": self.resolution,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "method": self.method,
            "overflow": self.overflow,
            "rounding": self.rounding,
            "representable": self.representable,
            "refusal": self.refusal(),
            "quantities": [quantity.to_public_dict() for quantity in self.quantities],
            "lookup_tables": [table.to_public_dict() for table in self.lookup_tables],
            "function_lowering": self.function_lowering,
            "function_units": [unit.to_public_dict() for unit in self.function_units],
            "random_precision": self.random_precision,
            "function_calls": [call.to_public_dict(self.fraction) for call in self.function_calls],
            "timing": {
                "cycles_per_step": self.cycles_per_step,
                "pipeline_latency_cycles": 0,
                "basis": (
                    "compiled without pipeline stages: every state register and the "
                    "spike output take their next value on each rising clock edge"
                    if self.cycles_per_step == 1
                    else "compiled without pipeline stages: every state register takes one "
                    f"of the {self.cycles_per_step} inner steps of a model step on each rising "
                    "clock edge, and the spike output is decided on the last of them"
                ),
            },
            "bit_true_mirror": {
                "available": self.arithmetic is not None,
                "refusal": self.mirror_refusal,
                "evidence": MIRROR_EVIDENCE if self.arithmetic is not None else "",
                "arithmetic": None if self.arithmetic is None else dict(self.arithmetic),
            },
            "arithmetic_analysis": (
                self.arithmetic_analysis.to_public_dict() if self.arithmetic_analysis else None
            ),
            "not_stated": list(NOT_STATED),
        }


def hardware_numeric_contract(
    neuron: EquationNeuron,
    q_format: QFormat,
    *,
    overflow: str = "saturate",
    rounding: str = "truncate",
    function_lowering: str = "lut-v1",
    random_precision: str = "standard",
) -> HardwareNumericContract:
    """Return what ``neuron``'s generated RTL holds at ``q_format``.

    Parameters
    ----------
    neuron : EquationNeuron
        The neuron the equation compiler lowers.
    q_format : QFormat
        The signed fixed-point format.
    overflow : str, default='saturate'
        The accumulate policy the RTL is compiled with.
    rounding : str, default='truncate'
        The multiply policy the RTL is compiled with.
    function_lowering : str, default='lut-v1'
        ``"lut-v1"`` (default; tables reported in ``lookup_tables``) or ``"v2"``
        (units reported in ``function_units``).
    random_precision : str, default='standard'
        ``"standard"`` (default) or ``"exact"`` lowering of ``randn()``; stated in
        ``random_precision`` and the arithmetic's ``randomness``.

    Returns
    -------
    HardwareNumericContract
        The encoded quantities, look-up tables or function units with their
        measured error, and bit-true mirror status.

    Raises
    ------
    ValueError
        For an unknown lowering, or a format the ``v2`` units cannot mirror.

    """
    from .intelligence.bit_true_kernel import (
        generate_bittrue_kernel_from_neuron,
        kernel_arithmetic_contract,
    )
    from .intelligence.kernel_threshold import _describe_trial

    if function_lowering not in ("lut-v1", "v2"):
        raise ValueError(f"function_lowering must be 'lut-v1' or 'v2', got {function_lowering!r}")
    data_width, fraction = q_format.total_bits, q_format.fraction_bits
    # Counter-based draws: xi and a Philox threshold become ordinary rand()/randn().
    authored_neuron = neuron
    neuron = prepare_neuron(neuron)
    quantities = _deduplicated(
        _quantities(
            neuron,
            authored=authored_neuron,
            data_width=data_width,
            fraction=fraction,
            rounding=rounding,
            function_lowering=function_lowering,
        )
    )
    divisor_refusal = ""
    try:
        generate_bittrue_kernel_from_neuron(
            authored_neuron,
            data_width=data_width,
            fraction=fraction,
            overflow=overflow,
            rounding=rounding,
            function_lowering=function_lowering,
            random_precision=random_precision,
        )
    except (ValueError, NotImplementedError) as exc:
        arithmetic: dict[str, object] | None = None
        mirror_refusal = str(exc)
        if isinstance(exc, ZeroDivisorError):
            divisor_refusal = mirror_refusal
    else:
        arithmetic = kernel_arithmetic_contract(
            data_width=data_width,
            fraction=fraction,
            overflow=overflow,
            rounding=rounding,
            method=neuron.method,
            function_lowering=function_lowering,
            random_precision=random_precision,
            random_draws=(
                (neuron.random_seed, neuron.random_stream) if neuron.uses_random_draws else None
            ),
        )
        _describe_trial(neuron, arithmetic)
        mirror_refusal = ""
    return HardwareNumericContract(
        q_format=q_format.q_label,
        data_width=data_width,
        fraction=fraction,
        method=neuron.method,
        overflow=overflow,
        rounding=rounding,
        arithmetic=arithmetic,
        mirror_refusal=mirror_refusal,
        divisor_refusal=divisor_refusal,
        quantities=quantities,
        lookup_tables=(
            _lookup_tables(neuron, data_width=data_width, fraction=fraction)
            if function_lowering == "lut-v1"
            else ()
        ),
        function_lowering=function_lowering,
        function_units=(
            _function_units(neuron, data_width=data_width, fraction=fraction)
            if function_lowering == "v2"
            else ()
        ),
        random_precision=random_precision,
        function_calls=function_call_contracts(
            authored_neuron,
            data_width,
            fraction,
            rounding=rounding,
            function_lowering=function_lowering,
        ),
        cycles_per_step=neuron.substeps,
        arithmetic_analysis=(
            _reset_analysis(
                authored_neuron,
                q_format,
                mirrored=arithmetic is not None,
                overflow=overflow,
                rounding=rounding,
                function_lowering=function_lowering,
                random_precision=random_precision,
            )
            if data_width <= 64 and not any(item.blocking for item in quantities)
            else None
        ),
    )


def _reset_analysis(
    neuron: EquationNeuron,
    q_format: QFormat,
    *,
    mirrored: bool,
    overflow: str,
    rounding: str,
    function_lowering: str,
    random_precision: str,
) -> ArithmeticAnalysis | None:
    """Check actual RTL admission when the integer mirror has narrower limits."""
    if not mirrored:
        from .verilog_compiler import compile_to_verilog

        try:
            compile_to_verilog(
                neuron,
                data_width=q_format.total_bits,
                fraction=q_format.fraction_bits,
                overflow=overflow,
                rounding=rounding,
                function_lowering=function_lowering,
                random_precision=random_precision,
            )
        except (ValueError, NotImplementedError):
            return None
    return analyse_arithmetic(
        neuron,
        q_format,
        from_reset=True,
        overflow=overflow,
        rounding=rounding,
        function_lowering=function_lowering,
        random_precision=random_precision,
    )


def _literals(
    node: ast.AST, bound: frozenset[str] = frozenset()
) -> Iterator[tuple[QuantityKind, float]]:
    """Yield each numeric literal the Verilog emitter encodes, as it encodes it.

    A bare literal divisor becomes its encoded reciprocal. A divisor with an
    authored unary sign is encoded directly for quotient arithmetic. A modulo
    period is encoded as it stands, and floor divisors are not encoded.
    A dynamic power's exponent subtree is encoded normally; a constant exponent
    retains the independently declared format in its power-unit contract. A
    named constant such as ``pi`` is encoded as a literal unless a state
    variable, parameter or constant in ``bound`` takes its name.
    """
    value = signed_numeric_literal(node)
    if value is not None:
        yield "literal", float(value)
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in expr_lut_tables.RANDOM_FUNCTIONS
    ):
        # The site is a number, not an encoded value; a constant poisson() mean builds
        # thresholds. Only poisson_grid() encodes its mean expression as a word.
        if node.func.id == "poisson_grid" and node.args:
            yield from _literals(node.args[0], bound)
        return
    if isinstance(node, ast.Name):
        if node.id in expr_lut_tables.NAMED_CONSTANTS and node.id not in bound:
            yield "literal", expr_lut_tables.NAMED_CONSTANTS[node.id]
        return
    if isinstance(node, ast.BinOp):
        yield from _literals(node.left, bound)
        if isinstance(node.op, ast.Pow):
            _, exponent = expr_lut_tables.classify_power(node.right, "v2", bound)
            if exponent is None:
                yield from _literals(node.right, bound)
            return
        if isinstance(node.op, ast.FloorDiv):
            return
        right = signed_numeric_literal(node.right)
        if (
            isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and right is not None
        ):
            yield "literal_divisor", literal_reciprocal(right)
            return
        if (
            isinstance(node.op, ast.Mod)
            and isinstance(node.right, ast.Constant)
            and right is not None
        ):
            yield "modulo_period", float(right)
            return
        yield from _literals(node.right, bound)
        return
    for child in ast.iter_child_nodes(node):
        yield from _literals(child, bound)


def _bound_names(neuron: EquationNeuron) -> frozenset[str]:
    """Identify model names that shadow built-in numeric constants."""
    return frozenset(
        {*neuron.parameters, *neuron.constants, *neuron.initial_state, *neuron.equations}
    )


def _source_quantities(
    neuron: EquationNeuron, *, authored: EquationNeuron, data_width: int, fraction: int
) -> Iterator[EncodedQuantity]:
    """Enumerate stored operands for both emission and preflight diagnostics."""
    for name, value in neuron.parameters.items():
        yield _encoded("parameter", name, float(value), data_width=data_width, fraction=fraction)
    for name, value in neuron.constants.items():
        yield _encoded("constant", name, float(value), data_width=data_width, fraction=fraction)
    for name, value in neuron.initial_state.items():
        yield _encoded(
            "initial_state", name, float(value), data_width=data_width, fraction=fraction
        )
    # A map only stores dt for an escape-rate trial. Philox lowering has
    # already replaced the rate by its probability expression at this point.
    if neuron.dt != 0.0 and (authored.method != "map" or authored.rate_expression is not None):
        # RK4 also scales its stages by dt/2 and its weighted sum by dt/6.
        steps = {"dt": 1.0, "dt/2": 2.0, "dt/6": 6.0} if neuron.method == "rk4" else {"dt": 1.0}
        for name, divisor in steps.items():
            yield _encoded(
                "time_step",
                name,
                float(neuron.dt) / divisor,
                data_width=data_width,
                fraction=fraction,
            )
    bound = _bound_names(neuron)
    for where, expression in _expressions(neuron):
        for kind, value in _literals(ast.parse(expression, mode="eval"), bound):
            yield _encoded(kind, where, value, data_width=data_width, fraction=fraction)


def _operand_format_hint(
    neuron: EquationNeuron, *, authored: EquationNeuron, data_width: int, fraction: int
) -> str:
    """Find the shortest signed word for the stored values, independent of trajectory accuracy.

    A required nonzero word must exceed half an LSB in magnitude, since
    ties round to even. At that minimum fractional precision the two
    rails determine the minimum width. Extra fractional bits cannot
    reduce the required word length. Prefer the coarser split on ties.
    """
    low = high = 0.0
    frac = 0
    for item in _source_quantities(
        neuron, authored=authored, data_width=data_width, fraction=fraction
    ):
        low = min(low, item.value)
        high = max(high, item.value)
        if item.kind != "literal" and item.value != 0.0:
            mantissa, exponent = math.frexp(abs(item.value))
            frac = max(frac, int(mantissa == 0.5) - exponent)

    scale = 1 << frac
    # The negative rail includes -2**(width-1), the positive rail stops one code short.
    largest = max(math.ceil(Fraction(high) * scale), math.ceil(-Fraction(low) * scale) - 1)
    width = max(frac + 1, largest.bit_length() + 1)
    if width > 64:
        return "No signed format up to 64 bits holds all stored operands. Rescale the model."
    return f"Smallest signed format for stored operands: Q{width - frac}.{frac} ({width} bits)."


def _quantities(
    neuron: EquationNeuron,
    *,
    authored: EquationNeuron,
    data_width: int,
    fraction: int,
    rounding: str,
    function_lowering: str,
    param_ports: tuple[str, ...] = (),
) -> Iterator[EncodedQuantity]:
    """Check stored defaults but never fold a runtime port into a fixed divisor."""
    yield from _source_quantities(
        neuron, authored=authored, data_width=data_width, fraction=fraction
    )
    values = {**neuron.parameters, **neuron.constants}
    for name in param_ports:
        values.pop(name)
    fixed = _FixedValue(
        values,
        bound=_bound_names(neuron),
        data_width=data_width,
        fraction=fraction,
        rounding=rounding,
        function_lowering=function_lowering,
    )
    for where, expression in _expressions(neuron):
        for node in ast.walk(ast.parse(expression, mode="eval")):
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
                continue
            denominator = node.right
            # A bare parameter or literal divisor is already checked above.
            if isinstance(denominator, (ast.Name, ast.Constant)):
                continue
            evaluated = fixed.evaluate(denominator)
            if evaluated is None or evaluated[0] != 0 or evaluated[1] is None:
                continue
            try:
                real = float(evaluated[1])
            except OverflowError:
                # Only an out-of-range operand folds past the float range, and that
                # operand is already reported (and blocking) on its own.
                continue
            yield EncodedQuantity(
                kind="divisor",
                name=f"{where}: {ast.unparse(denominator)}",
                value=real,
                rtl_value=0.0,
                status="underflows_to_zero",
                blocking=True,
            )


def _encoded(
    kind: QuantityKind, name: str, value: float, *, data_width: int, fraction: int
) -> EncodedQuantity:
    """Encode ``value`` as the compiler does and classify the result."""
    if not math.isfinite(value):
        raise ValueError(f"{kind.replace('_', ' ')} {name} is not finite: {value!r}")
    scale = 1 << fraction
    # Exact: value * scale is a float product that overflows to inf for a large
    # finite value (1e308 at fraction 8); the rational product rounds the same way.
    scaled = Fraction(value) * scale
    raw = round(scaled)
    limit = 1 << (data_width - 1)
    word = raw & ((1 << data_width) - 1)
    if word >= limit:
        word -= 1 << data_width
    rtl_value = word / scale
    status: EncodingStatus
    # An input just beyond either endpoint can still round to the endpoint.
    # Keep the projected word for diagnostics, but check the authored value.
    if not -limit <= scaled <= limit - 1:
        status = "out_of_range"
    elif raw == 0 and value != 0.0:
        status = "underflows_to_zero"
    elif rtl_value == value:
        status = "exact"
    else:
        status = "rounded"
    blocking = status == "out_of_range" or (status == "underflows_to_zero" and kind != "literal")
    return EncodedQuantity(
        kind=kind,
        name=name,
        value=value,
        rtl_value=rtl_value,
        status=status,
        blocking=blocking,
    )


def _deduplicated(quantities: Iterator[EncodedQuantity]) -> tuple[EncodedQuantity, ...]:
    """Keep each literal once, at its first appearance; keep every named value."""
    seen: set[tuple[str, float]] = set()
    kept: list[EncodedQuantity] = []
    for quantity in quantities:
        if quantity.kind in {"literal", "literal_divisor", "modulo_period"}:
            key = (quantity.kind, quantity.value)
            if key in seen:
                continue
            seen.add(key)
        kept.append(quantity)
    return tuple(kept)


def _lookup_tables(
    neuron: EquationNeuron, *, data_width: int, fraction: int
) -> tuple[LookupTable, ...]:
    """Return the look-up tables the Verilog emitter builds for ``neuron``, measured at the format."""
    # The exponential-Euler increment is f * dt * exprel(A * dt).
    functions: set[str] = {"exprel"} if neuron.method == "exp_euler" else set()
    for _where, expression in _expressions(neuron):
        for node in ast.walk(ast.parse(expression, mode="eval")):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                function = _LUT_FUNCTIONS.get(node.func.id)
                if function is not None:
                    functions.add(function)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                exponent = expr_lut_tables.const_float(node.right)
                if exponent is not None and abs(exponent - 1.0 / 3.0) < 1e-6:
                    functions.add("cbrt")
                elif exponent is not None and abs(exponent - 0.5) < 1e-6:
                    functions.add("sqrt")
    return tuple(
        _table(function, data_width=data_width, fraction=fraction) for function in sorted(functions)
    )


def _function_units(
    neuron: EquationNeuron, *, data_width: int, fraction: int
) -> tuple[FunctionUnit, ...]:
    """Return the ``v2`` units the Verilog emitter instantiates for ``neuron``, measured at the format."""
    functions: set[str] = {"exprel"} if neuron.method == "exp_euler" else set()
    powers: set[float | None] = set()
    bound = frozenset(
        {*neuron.parameters, *neuron.constants, *neuron.initial_state, *neuron.equations}
    )
    for _where, expression in _expressions(neuron):
        for node in ast.walk(ast.parse(expression, mode="eval")):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                unit = expr_lut_tables.V2_UNIT_FOR.get(node.func.id)
                if unit is not None:
                    functions.add(unit)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                kind, exponent = expr_lut_tables.classify_power(node.right, "v2", bound)
                if kind in {"sqrt", "cbrt"}:
                    functions.add(kind)
                elif kind == "power":
                    powers.add(exponent)
    units = tuple(
        FunctionUnit(function, measure(function, data_width, fraction, "v2"))
        for function in sorted(functions)
    )
    specialized = tuple(
        FunctionUnit("power", measure_power(data_width, fraction, exponent))
        for exponent in sorted(powers, key=repr)
    )
    return tuple(sorted((*units, *specialized), key=lambda unit: unit.function))


def _table(function: str, *, data_width: int, fraction: int) -> LookupTable:
    """Return the sample grid of one look-up table."""
    if function == "log":
        points = expr_lut_tables.log_sample_points()
    elif function == "sqrt":
        points = expr_lut_tables.sqrt_sample_points()
    else:
        points = expr_lut_tables.symmetric_sample_points()
    step = points[1] - points[0]
    return LookupTable(
        function=function,
        domain_min=points[0],
        domain_max=points[-1] + step,
        step=step,
        entries=len(points),
        accuracy=measure(function, data_width, fraction),
    )


__all__ = [
    "HARDWARE_NUMERIC_CONTRACT_SCHEMA_VERSION",
    "MIRROR_EVIDENCE",
    "NOT_STATED",
    "EncodedQuantity",
    "FunctionUnit",
    "HardwareNumericContract",
    "LookupTable",
    "hardware_numeric_contract",
]
