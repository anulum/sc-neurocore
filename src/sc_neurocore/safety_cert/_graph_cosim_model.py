# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bit-true reference for composed compiler graphs

"""Evaluate packed output words at each clock edge from independent Python models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from sc_neurocore.compiler._word_equivalence import evaluate_word
from sc_neurocore.compiler._ir_equivalence_reference import (
    ARITHMETIC_OPERATIONS,
    BITWISE_OPERATIONS,
    CONSTANT_KERNELS,
    COUNT_OPERATIONS,
    RESET_CYCLES,
    Layout,
    Operation,
    Reference,
    Value,
)
from sc_neurocore.safety_cert._graph_runtime_checks import ExpectedFailure, expected_failure
from sc_neurocore.safety_cert.dense_cosim import (
    ScalarFormat,
    dense_input_seed,
    dense_neuron_edge,
    dense_weight_seed,
    lfsr_step,
    probability_threshold,
)
from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_q88

STIMULUS_SEED = 0xACE1
_LITERAL_RESULTS = {"constant"} | CONSTANT_KERNELS


@dataclass(frozen=True)
class Cycle:
    """Inputs presented before a rising edge and its active-low reset level."""

    rst_n: int
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class DenseRegisters:
    """Matrix-layer state with input encoders followed by row-major weight encoders."""

    rngs: tuple[int, ...]
    bits: tuple[int, ...]
    membranes: tuple[int, ...]


@dataclass(frozen=True)
class State:
    """Python state for a register, delay or temporal observation counter."""

    signal: int = 0
    rng: int = 0
    voltage: int = 0
    hold: int = 0
    history: tuple[int, ...] = ()
    phase: int = 0
    accumulated: int = 0
    dense: DenseRegisters | None = None


def _mask(width: int) -> int:
    """Return a mask for the low bits of a packed word."""
    return (1 << width) - 1


def _signed(value: int, width: int) -> int:
    """Reduce an integer to a signed two's-complement word."""
    sign = 1 << (width - 1)
    return ((value & _mask(width)) ^ sign) - sign


def _pack(words: Sequence[int], width: int) -> int:
    """Pack words in native lane order, with the first word in the low bits."""
    return sum((word & _mask(width)) << (width * index) for index, word in enumerate(words))


def _word_sequence(layout: Layout, index: int, rng: Random) -> int:
    """Exercise zero, sign boundaries, fractional landmarks and interior raw words."""
    if layout.width == 1:
        return int(index % 3 != 0)
    sign = 1 << (layout.width - 1)
    scale = 1 << layout.fraction
    candidates = (0, scale, scale // 2, -scale, sign - 1, -sign, -1)
    word = candidates[index] if index < len(candidates) else rng.getrandbits(layout.width)
    return word & _mask(layout.width)


def stimulus(reference: Reference, cycles: int) -> tuple[Cycle, ...]:
    """Build a repeatable stimulus including both reset edges."""
    rng = Random(STIMULUS_SEED)
    rows = [Cycle(0, (0,) * len(reference.inputs)) for _ in range(RESET_CYCLES)]
    for index in range(cycles - RESET_CYCLES):
        data = tuple(
            _pack(
                [
                    _word_sequence(value.layout, index + port + lane, rng)
                    for lane in range(value.layout.count)
                ],
                value.layout.width,
            )
            for port, value in enumerate(reference.inputs)
        )
        rows.append(Cycle(1, data))
    return tuple(rows)


def _initial(node: Operation) -> State:
    """Return the reset state with the declared seed, rest and delay geometry."""
    if node.kind == "dense_forward":
        parameters = dict(node.parameters)
        fan_in, neurons = parameters["ni"], parameters["nn"]
        rngs = (
            *(dense_input_seed(parameters["input_seed"], lane) for lane in range(fan_in)),
            *(
                dense_weight_seed(parameters["weight_seed"], lane)
                for lane in range(fan_in * neurons)
            ),
        )
        return State(dense=DenseRegisters(rngs, (0,) * len(rngs), (0,) * neurons))
    return State(
        signal=node.operands[0].words[0] if node.kind == "state" else 0,
        rng=node.seed or 0,
        voltage=dict(node.parameters).get("vr", 0),
        history=(0,) * max(node.offsets, default=0),
    )


def _read(value: Value, values: dict[str, int]) -> int:
    """Read a scalar operand as the signed raw word consumed by the operation."""
    return _signed(values[value.signal], value.layout.width)


def _delay_output(node: Operation, state: State, values: dict[str, int]) -> int:
    """Contract the DCLS taps selected from the current event and shifted history."""
    impulse, weights, centre, sigma = node.operands
    width = weights.layout.width
    words = [
        _signed(values[weights.signal] >> (index * width), width)
        for index in range(len(node.offsets))
    ]
    active = [
        values[impulse.signal] if offset == 0 else state.history[offset - 1]
        for offset in node.offsets
    ]
    spread = _read(sigma, values)
    if spread <= 0:
        return 0
    return int(dcls_max_forward_q88(active, words, _read(centre, values), spread).output_q88)


def _graph_values(
    reference: Reference, states: dict[str, State], inputs: tuple[int, ...]
) -> dict[str, int]:
    """Evaluate combinational values with the given registered state and input words."""
    values = {value.signal: raw for value, raw in zip(reference.inputs, inputs, strict=True)}
    for node in reference.operations:
        result = node.result
        state = states[result.signal]
        if node.kind in _LITERAL_RESULTS:
            raw = _pack(result.words, result.layout.width)
        elif node.kind == "dcls_layer":
            raw = _delay_output(node, state, values)
        elif node.kind in BITWISE_OPERATIONS:
            lhs, rhs = (values[operand.signal] for operand in node.operands)
            raw = lhs & rhs if node.kind == "and" else lhs ^ rhs
        elif node.kind in COUNT_OPERATIONS:
            raw = _observation_output(node, state, values)
        elif node.kind in ARITHMETIC_OPERATIONS:
            raw = _arithmetic_output(node, values)
        elif node.word is not None and node.word.opcode != "delay":
            source = node.operands[0].layout
            raw = evaluate_word(
                node.word,
                tuple(values[value.signal] for value in node.operands),
                source.width,
                source.signed,
            )
        else:
            raw = state.signal
        values[result.signal] = raw & _mask(result.layout.bits)
    return values


def _arithmetic_output(node: Operation, values: dict[str, int]) -> int:
    """Compute raw arithmetic with full input precision and the declared lane signs."""
    (operand,) = node.operands
    layout = operand.layout
    raw = values[operand.signal]
    parameters = dict(node.parameters)
    if node.kind == "div_const":
        return raw // parameters["divisor"]
    if node.kind == "reduce":
        lanes = [
            (raw >> (index * layout.width)) & _mask(layout.width) for index in range(layout.count)
        ]
        if layout.signed:
            lanes = [_signed(word, layout.width) for word in lanes]
        return max(lanes) if node.reduce_mode == "max" else sum(lanes)
    value = _signed(raw, layout.width) if layout.signed else raw
    if node.kind == "scale":
        return (value * parameters["factor_q88"]) >> 8
    return value + parameters["offset_q88"]


def _observation_output(node: Operation, state: State, values: dict[str, int]) -> int:
    """Read the current packed population or the last committed temporal count."""
    (operand,) = node.operands
    window = operand.layout.window
    count = values[operand.signal].bit_count() if window is None else state.signal
    if node.kind == "decode":
        return (count << 8) // (operand.layout.bits * (window or 1))
    return count


def _lif_edge(node: Operation, before: State, values: dict[str, int]) -> State:
    """Advance membrane and refractory counter using signed fixed-point products."""
    parameters = dict(node.parameters)
    if before.hold:
        return State(voltage=parameters["vr"], hold=before.hold - 1)
    current, leak, gain, noise = (_read(value, values) for value in node.operands)
    width, fraction = parameters["dw"], parameters["frac"]
    leak_product = _signed((parameters["vr"] - before.voltage) * leak, 2 * width)
    input_product = _signed(current * gain, 2 * width)
    next_voltage = _signed(
        before.voltage + (leak_product >> fraction) + (input_product >> fraction) + noise,
        width,
    )
    if next_voltage >= parameters["vt"]:
        return State(signal=1, voltage=parameters["reset"], hold=parameters["rp"])
    return State(voltage=next_voltage)


def _dense_thresholds(operand: Value, values: dict[str, int]) -> tuple[int, ...]:
    """Decode all probability lanes in the pre-edge bus value."""
    layout = operand.layout
    raw = values[operand.signal]
    scalar = ScalarFormat("fixed", layout.width, layout.fraction, True)
    return tuple(
        probability_threshold(_signed(raw >> (lane * layout.width), layout.width), scalar)
        for lane in range(layout.count)
    )


def _dense_edge(node: Operation, before: DenseRegisters, values: dict[str, int]) -> State:
    """Advance the encoders and cells from the same pre-edge graph values."""
    inputs, weights, leak, gain = node.operands
    parameters = dict(node.parameters)
    fan_in = parameters["ni"]
    spikes, membranes = dense_neuron_edge(
        before.bits[:fan_in],
        before.bits[fan_in:],
        before.membranes,
        _read(leak, values),
        _read(gain, values),
        parameters["y_min"],
        parameters["y_max"],
        parameters["dw"],
    )
    thresholds = _dense_thresholds(inputs, values) + _dense_thresholds(weights, values)
    next_bits = tuple(
        int(rng < threshold) for rng, threshold in zip(before.rngs, thresholds, strict=True)
    )
    next_rngs = tuple(lfsr_step(rng) for rng in before.rngs)
    return State(signal=spikes, dense=DenseRegisters(next_rngs, next_bits, membranes))


def _clock(node: Operation, before: State, values: dict[str, int]) -> State:
    """Advance one register domain from the other domains' pre-edge signals."""
    if node.kind == "state":
        _, upcoming, *enables = node.operands
        if not enables or values[enables[0].signal]:
            return State(signal=values[upcoming.signal])
        return before
    if node.word is not None and node.word.opcode == "delay":
        return State(signal=values[node.operands[0].signal])
    if node.kind == "encode":
        operand = node.operands[0]
        layout = operand.layout
        scalar = ScalarFormat("fixed", layout.width, layout.fraction, True)
        threshold = probability_threshold(_read(operand, values), scalar)
        return State(signal=int(before.rng < threshold), rng=lfsr_step(before.rng))
    if node.kind == "lif_step":
        return _lif_edge(node, before, values)
    if before.dense is not None:
        return _dense_edge(node, before.dense, values)
    if node.kind == "dcls_layer" and before.history:
        return State(history=(values[node.operands[0].signal], *before.history[:-1]))
    if node.kind in COUNT_OPERATIONS:
        (operand,) = node.operands
        window = operand.layout.window
        if window is not None:
            count = before.accumulated + values[operand.signal].bit_count()
            phase = before.phase + 1
            if phase == window:
                return State(signal=count)
            return State(signal=before.signal, phase=phase, accumulated=count)
    return before


def trace(
    reference: Reference, cycles: Sequence[Cycle]
) -> tuple[tuple[tuple[int, ...], ...], ExpectedFailure | None]:
    """Collect observations through the first independently predicted runtime failure."""
    initial = {node.result.signal: _initial(node) for node in reference.operations}
    states = initial
    outputs: list[tuple[int, ...]] = []
    for cycle, row in enumerate(cycles):
        if not row.rst_n:
            states = initial
        before = _graph_values(reference, states, row.inputs)
        failure = expected_failure(reference.checks, before, cycle, "before_edge")
        if failure is not None:
            return tuple(outputs), failure
        if row.rst_n:
            states = {
                node.result.signal: _clock(node, states[node.result.signal], before)
                for node in reference.operations
            }
        after = _graph_values(reference, states, row.inputs)
        failure = expected_failure(reference.checks, after, cycle, "after_edge")
        if failure is not None:
            return tuple(outputs), failure
        outputs.append(tuple(after[value.signal] for value in reference.outputs))
    return tuple(outputs), None
