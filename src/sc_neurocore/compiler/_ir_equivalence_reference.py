# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reference module for admitted user IR graphs

"""Build an independent reference from verified canonical IR and its declared ports."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

from . import _ir_equivalence_models as models
from . import _word_equivalence as words
from .equivalence_miter import MiterPort

_ASSIGN = re.compile(r"(%\d+) = sc\.([a-z_]+) (.+)")
_PORT_NAME = re.compile(r'"([A-Za-z_][A-Za-z_0-9]*)"')
_PORT = re.compile(r'"([A-Za-z_][A-Za-z_0-9]*)" (.+)')
_FIXED = re.compile(r"fixed<(\d+),(\d+)>")
_INTEGER = re.compile(r"([iu])(\d+)")
_WORD = re.compile(r"(?:[iu]64\()?(-?\d+)\)?")
_STREAM = re.compile(r"bitstream<(\d+)>")

MODEL_OPERATIONS = frozenset({"sc.encode", "sc.lif_step", "sc.dcls_layer"})
CONSTANT_KERNELS = frozenset({"graph_forward", "kuramoto_step", "softmax_attention"})
BITWISE_OPERATIONS = frozenset({"and", "xor"})
COUNT_OPERATIONS = frozenset({"popcount", "decode"})
BIT_OBSERVATION_OPERATIONS = BITWISE_OPERATIONS | COUNT_OPERATIONS
ARITHMETIC_OPERATIONS = frozenset({"scale", "offset", "reduce", "div_const"})
# The keywords _produce builds; sc.state and sc.word have their own builders. Inputs,
# outputs, stores and checks are records, so an output written as an assignment is refused.
_REFERENCE_OPERATIONS = (
    {"sc.constant"}
    | MODEL_OPERATIONS
    | {"sc.dense_forward"}
    | {
        f"sc.{kind}"
        for kind in CONSTANT_KERNELS | BIT_OBSERVATION_OPERATIONS | ARITHMETIC_OPERATIONS
    }
)
RESET_CYCLES = 2


@dataclass(frozen=True)
class Layout:
    """The scalar element representation and packed arity from an IR type."""

    width: int
    fraction: int = 0
    count: int = 1
    vector: bool = False
    window: int | None = None
    signed: bool = False

    @property
    def bits(self) -> int:
        """Return the width of the packed signal."""
        return self.width * self.count


@dataclass(frozen=True)
class Value:
    """One independent signal and the longest observable delay feeding it."""

    signal: str
    layout: Layout
    delay: int = 0
    observed_width: int | None = None
    computed: bool = False
    words: tuple[int, ...] = ()
    vector_tokens: tuple[str, ...] = ()
    type_name: str | None = None


@dataclass(frozen=True)
class Operation:
    """One canonical operation shared by the formal and cycle references."""

    kind: str
    result: Value
    operands: tuple[Value, ...] = ()
    seed: int | None = None
    parameters: tuple[tuple[str, int], ...] = ()
    offsets: tuple[int, ...] = ()
    reduce_mode: str | None = None
    word: words.WordInstruction | None = None
    state_type: str | None = None


@dataclass(frozen=True)
class RuntimeCheck:
    """One simulation effect with a canonical identity and Boolean controls."""

    id: str
    kind: str
    condition: Value
    enable: Value | None


@dataclass(frozen=True)
class Reference:
    """A reference module and the checked graph boundary it independently declares."""

    top: str
    verilog: str
    ports: tuple[MiterPort, ...]
    delay: int
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    operations: tuple[Operation, ...]
    checks: tuple[RuntimeCheck, ...] = ()

    @property
    def minimum_depth(self) -> int:
        """Return the frame depth needed to reach the first observable result."""
        return RESET_CYCLES + 2 + self.delay


def _layout(text: str) -> Layout:
    """Resolve the canonical signed, unsigned, rate, streaming and packed layouts."""
    if text == "bool":
        return Layout(1)
    stream = _STREAM.fullmatch(text)
    if stream:
        return Layout(1, window=int(stream[1]))
    if text == "rate":
        return Layout(16, 8, signed=True)
    fixed = _FIXED.fullmatch(text)
    if fixed:
        return Layout(int(fixed[1]), int(fixed[2]), signed=True)
    integer = _INTEGER.fullmatch(text)
    if integer:
        return Layout(int(integer[2]), signed=integer[1] == "i")
    if text.startswith("vec<") and text.endswith(">"):
        element, arity = text[4:-1].rsplit(",", 1)
        layout = _layout(element)
        return Layout(
            layout.width,
            layout.fraction,
            layout.count * int(arity),
            vector=True,
            window=layout.window,
            signed=layout.signed,
        )
    raise ValueError(f"unsupported IR equivalence type {text!r}")


def _constant(tokens: list[str], layout: Layout) -> tuple[int, ...]:
    """Decode the canonical constant as raw words, truncating fractional values toward zero."""
    words = []
    for token in tokens:
        integer = _WORD.fullmatch(token)
        if integer:
            words.append(int(integer[1]))
        else:
            words.append(math.trunc(float(token) * (1 << layout.fraction)))
    if len(words) != layout.count:
        raise ValueError("IR equivalence constant does not match its declared shape")
    return tuple(words)


def _field_values(text: str) -> tuple[str, dict[str, str]]:
    """Split a canonical model invocation into the first operand and named fields."""
    operand, *parts = text.split(", ")
    return operand, dict(part.split("=", 1) for part in parts)


def _packed_literal(value: Value) -> str:
    """Declare the independently derived packed words as a sized RTL literal."""
    layout = value.layout
    mask = (1 << layout.width) - 1
    packed = sum((word & mask) << (layout.width * index) for index, word in enumerate(value.words))
    return f"localparam [{layout.bits - 1}:0] {value.signal} = {layout.bits}'h{packed:x};"


def _typed_word(signal: str, payload: str, values: dict[str, Value]) -> tuple[Operation, str]:
    """Resolve one canonically typed instruction and emit its symbolic value."""
    instruction, sources = words.parse_instruction(payload)
    operands = tuple(values[key] for key in sources)
    layout = _layout(instruction.result_type)
    source = operands[0]
    delay = max(operand.delay for operand in operands)
    registered = instruction.opcode == "delay"
    result = Value(
        signal, layout, delay + registered, computed=True, type_name=instruction.result_type
    )
    if layout.vector or layout.window is not None or not 0 <= instruction.shift < layout.width:
        raise ValueError("typed word needs a scalar layout and a shift below the word width")
    if registered:
        model = f"reg [{layout.width - 1}:0] {signal};\n" + words.register_update(
            signal, source.signal, layout.width, 0
        )
    else:
        model = words.symbolic_word(
            signal,
            instruction,
            tuple(value.signal for value in operands),
            layout.width,
            source.layout.signed,
        )
    return Operation("word", result, operands, word=instruction), model


def _state(signal: str, payload: str, values: dict[str, Value]) -> tuple[Operation, str]:
    """Declare a scalar register with a committed constant reset word."""
    initial_id, type_ = payload.rsplit(" : ", 1)
    initial = values[initial_id]
    layout = _layout(type_)
    if (
        layout.vector
        or layout.window is not None
        or initial.type_name != type_
        or len(initial.words) != 1
    ):
        raise ValueError("sc.state needs a scalar constant initialiser matching its layout")
    result = Value(signal, layout, 1, computed=True, type_name=type_)
    return Operation(
        "state", result, (initial,), state_type=type_
    ), f"reg [{layout.width - 1}:0] {signal};"


def _record_store(
    payload: str, values: dict[str, Value], drivers: dict[str, tuple[Value, ...]]
) -> None:
    """Record a register driver without giving the store terminator a value."""
    state_id, next_id, enable_field = payload.split(", ")
    target, upcoming = values[state_id], values[next_id]
    prefix = "enable="
    if not enable_field.startswith(prefix) or target.signal in drivers:
        raise ValueError("sc.store requires an explicit enable and a unique register driver")
    enable = enable_field.removeprefix(prefix)
    drivers[target.signal] = (upcoming,) if enable == "none" else (upcoming, values[enable])


def _bind_stores(
    operations: list[Operation], drivers: dict[str, tuple[Value, ...]], body: list[str]
) -> int:
    """Bind old-state expressions to one atomic edge and report driver warmup."""
    states = {node.result.signal for node in operations if node.kind == "state"}
    if states != drivers.keys():
        raise ValueError("sc.state requires exactly one sc.store per declared register")
    latency = 0
    for index, node in enumerate(operations):
        current = node.result.signal
        if current in drivers:
            initial = node.operands[0]
            layout = node.result.layout
            upcoming, *enables = drivers[current]
            if upcoming.type_name != node.state_type or any(
                enable.type_name != "bool" for enable in enables
            ):
                raise ValueError("sc.store requires a matching next word and a Boolean enable")
            body.append(
                words.register_update(
                    current,
                    upcoming.signal,
                    layout.width,
                    initial.words[0],
                    enables[0].signal if enables else None,
                )
            )
            operations[index] = replace(node, operands=(initial, *drivers[current]))
            latency = max(latency, 1 + max(value.delay for value in drivers[current]))
    return latency


def _produce(
    keyword: str, signal: str, payload: str, values: dict[str, Value]
) -> tuple[Operation, str]:
    """Emit an eligible operation with independent value and latency tracking."""
    text, type_ = payload.rsplit(" : ", 1)
    if keyword == "constant":
        layout = _layout(type_)
        tokens = text[1:-1].split(", ") if layout.vector else [text]
        value = Value(
            signal,
            layout,
            words=_constant(tokens, layout),
            vector_tokens=tuple(tokens) if layout.vector else (),
            type_name=type_,
        )
        return Operation(keyword, value), _packed_literal(value)
    if keyword == "softmax_attention":
        return _softmax_attention(signal, text, values)
    if keyword in BIT_OBSERVATION_OPERATIONS:
        return _bit_observation(keyword, signal, text, values)
    operand, fields = _field_values(text)
    value = values[operand]
    if keyword == "encode":
        seed = int(fields["seed"], 16)
        model = models.encoder(
            signal, value.signal, value.layout.width, value.layout.fraction, seed
        )
        result = Value(signal, _layout(type_), value.delay + 1, computed=True)
        return Operation(keyword, result, (value,), seed=seed), model
    if keyword == "lif_step":
        leak, gain, noise = (values[fields[key]] for key in ("leak", "gain", "noise"))
        parameters = {key: int(fields[key]) for key in ("dw", "frac", "vr", "reset", "vt", "rp")}
        model = models.lif_step(
            signal, value.signal, leak.signal, gain.signal, noise.signal, parameters
        )
        delay = 1 + max(value.delay, leak.delay, gain.delay, noise.delay)
        result = Value(signal, Layout(1), delay, parameters["dw"], computed=True, type_name="bool")
        return Operation(
            keyword, result, (value, leak, gain, noise), parameters=tuple(parameters.items())
        ), model
    if keyword == "dense_forward":
        return _dense_forward(signal, value, fields, values, _layout(type_))
    if keyword == "graph_forward":
        return _graph_forward(signal, value, fields, values)
    if keyword == "kuramoto_step":
        return _kuramoto_step(signal, value, fields, values)
    if keyword in ARITHMETIC_OPERATIONS:
        return _arithmetic(keyword, signal, value, fields)
    return _dcls(signal, value, fields, values)


def _dense_forward(
    signal: str,
    inputs: Value,
    fields: dict[str, str],
    values: dict[str, Value],
    layout: Layout,
) -> tuple[Operation, str]:
    """Attach the signed probability and state operands to a matrix-layer reference."""
    weights, leak, gain = (values[fields[key]] for key in ("weights", "leak", "gain"))
    operands = (inputs, weights, leak, gain)
    parameters = {
        key: int(fields[key])
        for key in ("ni", "nn", "len", "dw", "input_seed", "weight_seed", "y_min", "y_max")
    }
    if layout != Layout(1, count=parameters["nn"], vector=True):
        raise ValueError("sc.dense_forward result must match its neuron count")
    if (
        inputs.layout.count != parameters["ni"]
        or weights.layout.count != parameters["ni"] * parameters["nn"]
    ):
        raise ValueError("sc.dense_forward probability buses must match its matrix geometry")
    sampled_inputs, sampled_weights = (
        (operand.signal, operand.layout.width, operand.layout.fraction)
        for operand in (inputs, weights)
    )
    model = models.dense_forward(
        signal, sampled_inputs, sampled_weights, leak.signal, gain.signal, parameters
    )
    delay = max(inputs.delay + 2, weights.delay + 2, leak.delay + 1, gain.delay + 1)
    result = Value(signal, layout, delay, computed=True)
    return Operation("dense_forward", result, operands, parameters=tuple(parameters.items())), model


def _arithmetic(
    kind: str, name: str, operand: Value, fields: dict[str, str]
) -> tuple[Operation, str]:
    """Bind native arithmetic coefficients, lane formats and 64-bit raw results."""
    layout = operand.layout
    if kind == "reduce":
        mode = fields["mode"]
        if mode not in {"sum", "max"}:
            raise ValueError("sc.reduce mode must be sum or max")
        result_type = "i64" if layout.signed else "u64"
        result = Value(
            name,
            Layout(64, signed=layout.signed),
            operand.delay,
            computed=True,
            type_name=result_type,
        )
        source = models.lane_reduction(
            name, operand.signal, layout.width, layout.count, layout.signed, mode == "max"
        )
        return Operation(kind, result, (operand,), reduce_mode=mode), source
    if kind == "div_const":
        coefficient = int(fields["divisor"])
        if not 0 < coefficient < 1 << 64:
            raise ValueError("sc.div_const needs a positive u64 divisor")
        key = "divisor"
    else:
        field = "factor" if kind == "scale" else "offset"
        raw = float(fields[field]) * 256.0
        if not -(1 << 63) <= raw < 1 << 63:
            raise ValueError(f"sc.{kind} coefficient must fit a finite signed Q8.8 word")
        coefficient = math.trunc(raw)
        key = f"{field}_q88"
    signed = kind != "div_const"
    result = Value(
        name,
        Layout(64, signed=signed),
        operand.delay,
        computed=True,
        type_name="i64" if signed else "u64",
    )
    source = models.scalar_word(name, operand.signal, layout.signed, kind, coefficient)
    return Operation(kind, result, (operand,), parameters=((key, coefficient),)), source


def _bit_observation(
    keyword: str, name: str, text: str, values: dict[str, Value]
) -> tuple[Operation, str]:
    """Preserve packed width and stream window across compiler bit operands."""
    operands = tuple(values[token] for token in text.split(", "))
    if keyword in BITWISE_OPERATIONS:
        lhs, rhs = operands
        if lhs.layout != rhs.layout:
            raise ValueError(f"sc.{keyword} needs matching bit widths and observation windows")
        symbol = "&" if keyword == "and" else "^"
        result = Value(name, lhs.layout, max(lhs.delay, rhs.delay), computed=True)
        source = f"wire [{lhs.layout.bits - 1}:0] {name} = {lhs.signal} {symbol} {rhs.signal};"
        return Operation(keyword, result, operands), source
    (operand,) = operands
    window = operand.layout.window
    decode = keyword == "decode"
    output = Layout(16, 8, signed=True) if decode else Layout(64)
    result = Value(
        name,
        output,
        operand.delay + (window or 0),
        computed=True,
        type_name="rate" if decode else "u64",
    )
    parameters = (
        ("window_cycles", window or 0),
        ("observations", operand.layout.bits * (window or 1)),
    )
    source = models.population(name, operand.signal, operand.layout.bits, window, decode=decode)
    return Operation(keyword, result, operands, parameters=parameters), source


def _constant_kernel(
    kind: str, name: str, operands: tuple[Value, ...], words: tuple[int, ...], **parameters: int
) -> tuple[Operation, str]:
    """Bind independently computed Q8.16 words to the packed graph result."""
    layout = Layout(models.Q816_WIDTH, models.Q816_FRACTION, len(words), vector=True, signed=True)
    result = Value(name, layout, computed=True, words=words)
    return Operation(kind, result, operands, parameters=tuple(parameters.items())), _packed_literal(
        result
    )


def _graph_forward(
    name: str, features: Value, fields: dict[str, str], values: dict[str, Value]
) -> tuple[Operation, str]:
    """Materialise the finite aggregate from the original real-unit constants."""
    adjacency = values[fields["adj"]]
    nodes, channels = int(fields["nodes"]), int(fields["features"])
    if (
        nodes < 1
        or channels < 1
        or len(features.vector_tokens) != nodes * channels
        or len(adjacency.vector_tokens) != nodes * nodes
    ):
        raise ValueError(
            "sc.graph_forward needs constant features and adjacency of the declared shape"
        )
    words = models.graph_aggregate(features.vector_tokens, adjacency.vector_tokens, nodes, channels)
    return _constant_kernel(
        "graph_forward", name, (features, adjacency), words, nodes=nodes, features=channels
    )


def _kuramoto_step(
    name: str, phases: Value, fields: dict[str, str], values: dict[str, Value]
) -> tuple[Operation, str]:
    """Check constant phase and frequency vectors and square coupling before evaluation."""
    omega, coupling = values[fields["omega"]], values[fields["K"]]
    count = len(phases.vector_tokens)
    if not count or len(omega.vector_tokens) != count or len(coupling.vector_tokens) != count**2:
        raise ValueError("sc.kuramoto_step needs matching constant vectors and square coupling")
    step = models.q816_word(float(fields["dt"]))
    words = models.kuramoto_step(
        phases.vector_tokens, omega.vector_tokens, coupling.vector_tokens, step
    )
    return _constant_kernel(
        "kuramoto_step", name, (phases, omega, coupling), words, oscillators=count, dt_q816=step
    )


def _softmax_attention(name: str, text: str, values: dict[str, Value]) -> tuple[Operation, str]:
    """Check nonempty constant matrix rows and retain the native packed output geometry."""
    query_id, key_id, value_id, dim_field = text.split(", ")
    query, key, value = values[query_id], values[key_id], values[value_id]
    q, k, v = query.vector_tokens, key.vector_tokens, value.vector_tokens
    dim = int(dim_field.removeprefix("dim_k="))
    if (
        dim < 1
        or not q
        or not k
        or not v
        or len(q) % dim
        or len(k) % dim
        or len(v) % (len(k) // dim)
    ):
        raise ValueError("sc.softmax_attention needs complete nonempty constant matrix rows")
    words = models.softmax_attention(q, k, v, dim)
    return _constant_kernel("softmax_attention", name, (query, key, value), words, dim_k=dim)


def _dcls(
    name: str, impulse: Value, fields: dict[str, str], values: dict[str, Value]
) -> tuple[Operation, str]:
    """Model delays and the weighted contraction from its declared operands."""
    weights, centre, sigma = (values[fields[key]] for key in ("weights", "centre", "sigma"))
    offsets = tuple(int(index) for index in fields["offsets"][1:-1].split(";"))
    history, taps = models.dcls_history(name, impulse.signal, offsets)
    if weights.words and centre.words and sigma.words:
        model = models.dcls_constant(name, taps, weights.words, centre.words[0], sigma.words[0])
    else:
        model = models.dcls_symbolic(name, taps, weights.signal, centre.signal, sigma.signal)
    delay = max(impulse.delay + max(offsets), weights.delay, centre.delay, sigma.delay)
    result = Value(name, Layout(16, 8, signed=True), delay, computed=True, type_name="fixed<16,8>")
    return Operation(
        "dcls_layer", result, (impulse, weights, centre, sigma), offsets=offsets
    ), history + model


def _parse_port(payload: str) -> tuple[str, str]:
    """Extract a plain Verilog port name and the remainder of the IR port declaration."""
    match = _PORT.fullmatch(payload)
    if not match:
        raise ValueError(f"IR equivalence requires plain SystemVerilog port names: {payload!r}")
    return match[1], match[2]


def _declaration(port: MiterPort) -> str:
    """Render a port with the bit width independently derived from the graph."""
    return f"{port.direction} {port.declaration()}"


def _runtime_check(key: str, payload: str, values: dict[str, Value]) -> RuntimeCheck:
    """Read the native effect grammar without defining a result value."""
    fields = payload.split(", ")
    if len(fields) != 3 or fields[0] not in {"overflow", "domain"}:
        raise ValueError("sc.check requires an overflow or domain kind and two controls")
    kind, condition_id, enable_field = fields
    if not enable_field.startswith("enable="):
        raise ValueError("sc.check requires an explicit enable")
    enable_id = enable_field.removeprefix("enable=")
    try:
        condition = values[condition_id]
        enable = None if enable_id == "none" else values[enable_id]
    except KeyError as error:
        raise ValueError("sc.check control must name an earlier Boolean value") from error
    if condition.type_name != "bool" or (enable is not None and enable.type_name != "bool"):
        raise ValueError("sc.check condition and enable must be Boolean")
    return RuntimeCheck(key, kind, condition, enable)


def build_reference(name: str, text: str) -> Reference:
    """Build the reference and its symbolic interface from native canonical IR."""
    prefix = "_reference_"
    names = _PORT_NAME.findall(text)
    while name.startswith(prefix) or any(port.startswith(prefix) for port in names):
        prefix = "_" + prefix
    top = prefix + "top"
    values: dict[str, Value] = {}
    ports = [MiterPort("clk", 1, False, "input"), MiterPort("rst_n", 1, False, "input")]
    body = []
    inputs: list[Value] = []
    outputs = []
    operations: list[Operation] = []
    checks: list[RuntimeCheck] = []
    stores: dict[str, tuple[Value, ...]] = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("sc.output "):
            port, source = _parse_port(line.removeprefix("sc.output "))
            value = values[source]
            ports.append(
                MiterPort(port, value.observed_width or value.layout.bits, False, "output")
            )
            body.append(f"assign {port} = {value.signal};")
            outputs.append(value)
            continue
        assigned = _ASSIGN.fullmatch(line)
        if not assigned:
            if line.startswith(("sc.graph ", "sc.source ")) or line == "}":
                continue
            raise ValueError(f"cannot read canonical IR equivalence operation {line!r}")
        key, keyword, payload = assigned.groups()
        if keyword == "input":
            port, type_ = _parse_port(payload)
            type_ = type_.removeprefix(": ")
            layout = _layout(type_)
            values[key] = value = Value(port, layout, type_name=type_)
            inputs.append(value)
            ports.append(MiterPort(port, layout.bits, False, "input"))
            continue
        if keyword == "store":
            _record_store(payload, values, stores)
            continue
        if keyword == "check":
            checks.append(_runtime_check(key, payload, values))
            continue
        signal = prefix + key[1:]
        if keyword == "state":
            operation, source = _state(signal, payload, values)
        elif keyword == "word":
            operation, source = _typed_word(signal, payload, values)
        elif f"sc.{keyword}" in _REFERENCE_OPERATIONS:
            operation, source = _produce(keyword, signal, payload, values)
        else:
            raise ValueError(f"sc.{keyword} has no independent IR equivalence reference")
        values[key] = operation.result
        operations.append(operation)
        body.append(source)
    if not checks and not any(value.computed for value in outputs):
        raise ValueError("bounded IR equivalence needs an observable formal operation")
    if len({port.name for port in ports}) != len(ports):
        raise ValueError("bounded IR equivalence needs distinct port names")
    store_latency = _bind_stores(operations, stores, body)
    signature = ",\n".join(_declaration(port) for port in ports)
    source = f"module {top}(\n{signature}\n);\n" + "\n".join(body) + "\nendmodule\n"
    observable = [value.delay for value in outputs]
    observable.extend(
        value.delay
        for check in checks
        for value in (check.condition, check.enable)
        if value is not None
    )
    return Reference(
        top,
        source,
        tuple(ports),
        max(store_latency, max(observable, default=0)),
        tuple(inputs),
        tuple(outputs),
        tuple(operations),
        tuple(checks),
    )
