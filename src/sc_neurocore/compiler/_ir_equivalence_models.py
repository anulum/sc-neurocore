# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Independent fixed-point transitions for IR equivalence

"""Emit symbolic references for the bit-exact Python model transitions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

Q816_WIDTH = 24
Q816_FRACTION = 16
_SCALE = 1 << Q816_FRACTION
_ACC_WIDTH = 2 * Q816_WIDTH + 8
_PHASE_MODULUS = round(math.tau * _SCALE)
_HALF_PHASE_MODULUS = round(math.pi * _SCALE)
_SINE_WORDS = tuple(round(math.sin(math.tau * lane / 64) * _SCALE) for lane in range(64))
_EXP_WORDS = tuple(
    min(round(math.exp(-16 + lane / 8) * _SCALE), (1 << (Q816_WIDTH - 1)) - 1)
    for lane in range(256)
)


def q816_word(value: float) -> int:
    """Quantize a verified real-unit constant to Q8.16, with ties away from zero."""
    scaled = value * _SCALE
    absolute = abs(scaled)
    whole = int(absolute)
    magnitude = whole + (absolute - whole >= 0.5)
    return -magnitude if scaled < 0 else magnitude


def _vector_words(tokens: Sequence[str]) -> tuple[int, ...]:
    """Decode original IR vector literals in their real-unit kernel contract."""
    return tuple(q816_word(float(token)) for token in tokens)


def _signed_width(value: int, width: int) -> int:
    """Reduce a signed accumulator modulo its declared two's-complement width."""
    midpoint = 1 << (width - 1)
    return (value + midpoint) % (2 * midpoint) - midpoint


def _truncating_division(numerator: int, denominator: int) -> int:
    """Divide signed integers toward zero, as in the hardware kernels."""
    magnitude = abs(numerator) // abs(denominator)
    return -magnitude if (numerator < 0) != (denominator < 0) else magnitude


def graph_aggregate(
    features: Sequence[str], adjacency: Sequence[str], nodes: int, channels: int
) -> tuple[int, ...]:
    """Evaluate the bound graph's degree-normalised aggregate in node-major order.

    The canonical literal tokens are in real units. Products accumulate in 56
    bits and row degrees in 32 bits. Divide toward zero for nonzero degrees
    and rescale the unnormalised sum for a cancelling degree.
    """
    feature_words = _vector_words(features)
    adjacency_words = _vector_words(adjacency)
    result = []
    for row in range(nodes):
        weights = adjacency_words[row * nodes : (row + 1) * nodes]
        degree = _signed_width(sum(weights), Q816_WIDTH + 8)
        for channel in range(channels):
            total = sum(
                weight * feature_words[index * channels + channel]
                for index, weight in enumerate(weights)
            )
            total = _signed_width(total, _ACC_WIDTH)
            if degree:
                word = _truncating_division(total, degree)
            else:
                word = total >> Q816_FRACTION
            result.append(_signed_width(word, Q816_WIDTH))
    return tuple(result)


def _wrap_phase(value: int, minimum: int, maximum: int) -> int:
    """Apply the phase kernel's single modulus correction at the packed width."""
    word = _signed_width(value, Q816_WIDTH)
    if word > maximum:
        return word - _PHASE_MODULUS
    if word < minimum:
        return word + _PHASE_MODULUS
    return word


def _phase_sine(delta: int) -> int:
    """Evaluate the quantized phase difference on the 64-bin sine table."""
    symmetric = _wrap_phase(delta, -_HALF_PHASE_MODULUS, _HALF_PHASE_MODULUS)
    phase = _wrap_phase(symmetric, 0, _PHASE_MODULUS - 1)
    return _SINE_WORDS[(phase * 64 // _PHASE_MODULUS) & 63]


def kuramoto_step(
    phases: Sequence[str], omega: Sequence[str], coupling: Sequence[str], dt_word: int
) -> tuple[int, ...]:
    """Evaluate the concrete noiseless Q8.16 Kuramoto Euler step.

    Normalize phase literals in radians before quantization. Accumulate the
    signed interaction terms at full product precision, then wrap the
    packed next phase as in the single-step hardware contract.
    """
    phase_words = tuple(q816_word(float(phase) % math.tau) for phase in phases)
    omega_words = _vector_words(omega)
    coupling_words = _vector_words(coupling)
    count = len(phase_words)
    result = []
    for row, phase in enumerate(phase_words):
        total = sum(
            coupling_words[row * count + column] * _phase_sine(neighbour - phase)
            for column, neighbour in enumerate(phase_words)
        )
        interaction = _signed_width(total, _ACC_WIDTH) >> Q816_FRACTION
        velocity = _signed_width(omega_words[row] + interaction, Q816_WIDTH)
        delta = velocity * dt_word >> Q816_FRACTION
        result.append(_wrap_phase(phase + delta, 0, _PHASE_MODULUS - 1))
    return tuple(result)


def _attention_weights(
    query: Sequence[int], keys: Sequence[int], dim: int, temperature: int
) -> tuple[int, ...]:
    """Compute signed scores and normalize their clipped exp-table weights."""
    scores = []
    for offset in range(0, len(keys), dim):
        dot = sum(word * keys[offset + lane] for lane, word in enumerate(query))
        scaled = _signed_width(dot, _ACC_WIDTH) * temperature
        scores.append(_signed_width(scaled >> (2 * Q816_FRACTION), Q816_WIDTH))
    maximum = max(scores)
    exponentials = []
    for score in scores:
        difference = _signed_width(score - maximum, Q816_WIDTH)
        index = (difference + 16 * _SCALE) >> (Q816_FRACTION - 3)
        exponentials.append(_EXP_WORDS[min(255, max(0, index))])
    denominator = _signed_width(sum(exponentials), Q816_WIDTH + 8)
    if denominator == 0:
        raise ValueError("sc.softmax_attention has a zero fixed-point normalization sum")
    return tuple(
        _signed_width(_truncating_division(word * _SCALE, denominator), Q816_WIDTH)
        for word in exponentials
    )


def softmax_attention(
    query: Sequence[str], key: Sequence[str], value: Sequence[str], dim: int
) -> tuple[int, ...]:
    """Evaluate the concrete Q8.16 scaled-dot-product attention in row order.

    Each query row uses the packed score, max subtraction, clipped exponential
    table and signed normalization of the hardware datapath. Accumulate one
    weighted value for each output column before narrowing to Q8.16.
    """
    query_words, key_words, value_words = map(_vector_words, (query, key, value))
    columns = len(value_words) // (len(key_words) // dim)
    temperature = q816_word(1.0 / math.sqrt(dim))
    result = []
    for offset in range(0, len(query_words), dim):
        weights = _attention_weights(
            query_words[offset : offset + dim], key_words, dim, temperature
        )
        for column in range(columns):
            total = sum(
                weight * value_words[row * columns + column] for row, weight in enumerate(weights)
            )
            result.append(
                _signed_width(_signed_width(total, _ACC_WIDTH) >> Q816_FRACTION, Q816_WIDTH)
            )
    return tuple(result)


from sc_neurocore.neurons.fixed_point_lif import FixedPointLFSR
from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_q88


def scalar_word(name: str, source: str, signed: bool, kind: str, coefficient: int) -> str:
    """Emit an independent raw-word coefficient operation or full-width division."""
    if kind == "div_const":
        return f"wire [63:0] {name} = $unsigned({source}) / 64'd{coefficient};"
    lane = f"$signed({source})" if signed else f"$signed({{1'b0, {source}}})"
    scale = kind == "scale"
    width = 128 if scale else 64
    literal = _signed_literal(coefficient, width)
    if scale:
        return (
            f"wire signed [127:0] {name}_product = {lane} * {literal};\n"
            f"wire [63:0] {name} = {name}_product >>> 8;"
        )
    return f"wire signed [63:0] {name} = {lane} + {literal};"


def lane_reduction(
    name: str, source: str, width: int, count: int, signed: bool, maximum: bool
) -> str:
    """Reduce packed lanes in their declared signedness before narrowing the output."""
    width_acc = max(64, width) if maximum else 64
    sign = "signed " if signed else ""
    cast = "$signed" if signed else "$unsigned"
    packed, accumulator, index = f"{name}_packed", f"{name}_acc", f"{name}_index"
    first = f"{cast}({packed}[0 +: {width}])"
    word = f"{cast}({packed}[{index}*{width} +: {width}])"
    update = (
        f"if ({word} > {accumulator}) {accumulator} = {word};"
        if maximum
        else f"{accumulator} = {accumulator} + {word};"
    )
    return (
        f"wire [{width * count - 1}:0] {packed} = {source};\n"
        f"reg {sign}[{width_acc - 1}:0] {accumulator};\n"
        f"integer {index};\n"
        f"always @* begin\n"
        f"    {accumulator} = {first};\n"
        f"    for ({index} = 1; {index} < {count}; {index} = {index} + 1)\n"
        f"        {update}\n"
        f"end\nwire [63:0] {name} = {accumulator};"
    )


def population(name: str, source: str, width: int, window: int | None, *, decode: bool) -> str:
    """Model packed population or a reset-anchored capture of one temporal window.

    The observable count changes only after the last sample in each window.
    Decoding truncates the exact scaled binary population to Q8.8.
    """
    opportunities = width * (window or 1)
    bits = opportunities.bit_length()
    sample = f"{name}_sample"
    count = f"{name}_count"
    source_text = f"wire [{bits - 1}:0] {sample} = $countones({source});\n"
    if window is None:
        source_text += f"wire [{bits - 1}:0] {count} = {sample};\n"
    else:
        phase_bits = max(1, (window - 1).bit_length())
        source_text += f"""
reg [{bits - 1}:0] {count};
reg [{bits - 1}:0] {name}_partial;
reg [{phase_bits - 1}:0] {name}_phase;
always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
        {count} <= 0;
        {name}_partial <= 0;
        {name}_phase <= 0;
    end else if ({name}_phase == {phase_bits}'d{window - 1}) begin
        {count} <= {name}_partial + {sample};
        {name}_partial <= 0;
        {name}_phase <= 0;
    end else begin
        {name}_partial <= {name}_partial + {sample};
        {name}_phase <= {name}_phase + 1'b1;
    end
"""
    if decode:
        return source_text + f"wire [15:0] {name} = {{{count}, 8'd0}} / 64'd{opportunities};"
    return source_text + f"wire [63:0] {name} = {count};"


def encoder(name: str, source: str, width: int, fraction: int, seed: int) -> str:
    """Render the Python LFSR transition and signed probability comparison."""
    taps = [bit for bit in range(16) if FixedPointLFSR(width=16, seed=1 << bit).step() & 1]
    feedback = " ^ ".join(f"{name}_rng[{bit}]" for bit in taps)
    scale = 1 << fraction
    # For a positive Q-word x, floor(x*65535 / scale) > rng iff
    # x*65535 >= (rng+1)*scale. Clamp x to the model's probability domain.
    return f"""
    reg [15:0] {name}_rng;
    wire signed [{width - 1}:0] {name}_raw = {source};
    wire [{width - 1}:0] {name}_clamped =
        {name}_raw <= 0 ? 0 :
        ($unsigned({name}_raw) > {width}'d{scale} ? {width}'d{scale} : $unsigned({name}_raw));
    wire [{width + 15}:0] {name}_scaled = {name}_clamped * 16'd65535;
    wire [{width + 16}:0] {name}_cutoff = ({{1'b0, {name}_rng}} + 17'd1) << {fraction};
    reg {name};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            {name}_rng <= 16'h{seed:04x};
            {name} <= 0;
        end else begin
            {name}_rng <= {{{name}_rng[14:0], {feedback}}};
            {name} <= {name}_scaled >= {name}_cutoff;
        end
    end
"""


def _signed_literal(value: int, width: int) -> str:
    """Render a signed constant without relying on Verilog's unsized arithmetic."""
    return f"{width}'sh{value & ((1 << width) - 1):x}"


def lif_step(
    name: str, current: str, leak: str, gain: str, noise: str, parameters: dict[str, int]
) -> str:
    """Render the Python fixed-point neuron state transition and spike output."""
    width, fraction = parameters["dw"], parameters["frac"]
    rest, reset, threshold = (
        _signed_literal(parameters[key], width) for key in ("vr", "reset", "vt")
    )
    refractory = parameters["rp"]
    return f"""
    reg {name};
    reg signed [{width - 1}:0] {name}_voltage;
    reg [31:0] {name}_hold;
    wire signed [{width - 1}:0] {name}_rest = {rest};
    wire signed [{2 * width - 1}:0] {name}_leak_product =
        ({name}_rest - {name}_voltage) * $signed({leak});
    wire signed [{2 * width - 1}:0] {name}_input_product =
        $signed({current}) * $signed({gain});
    wire signed [{width - 1}:0] {name}_leak = {name}_leak_product >>> {fraction};
    wire signed [{width - 1}:0] {name}_drive = {name}_input_product >>> {fraction};
    wire signed [{width - 1}:0] {name}_next =
        {name}_voltage + {name}_leak + {name}_drive + $signed({noise});
    wire {name}_fires = {name}_next >= {threshold};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            {name}_voltage <= {rest};
            {name}_hold <= 0;
            {name} <= 0;
        end else begin
            {name} <= {name}_hold == 0 && {name}_fires;
            if ({name}_hold != 0) begin
                {name}_voltage <= {rest};
                {name}_hold <= {name}_hold - 32'd1;
            end else begin
                {name}_voltage <= {name}_fires ? {reset} : {name}_next;
                {name}_hold <= {name}_fires ? 32'd{refractory} : 32'd0;
            end
        end
    end
"""


def _dense_encoders(
    name: str, source: tuple[str, int, int], lanes: int, seed: Callable[[int], int]
) -> tuple[list[str], list[str]]:
    """Render one symbolic encoder per lane in packed bus order."""
    wire, width, fraction = source
    bits = [f"{name}_{index}" for index in range(lanes)]
    source_text = [
        encoder(bit, f"{wire}[{index * width} +: {width}]", width, fraction, seed(index))
        for index, bit in enumerate(bits)
    ]
    return bits, source_text


def dense_forward(
    name: str,
    inputs: tuple[str, int, int],
    weights: tuple[str, int, int],
    leak: str,
    gain: str,
    parameters: dict[str, int],
) -> str:
    """Render a symbolic matrix layer from independent encoder and neuron equations."""
    from sc_neurocore.safety_cert.dense_cosim import dense_input_seed, dense_weight_seed

    fan_in, neurons, width = (parameters[key] for key in ("ni", "nn", "dw"))
    input_bits, input_source = _dense_encoders(
        f"{name}_input",
        inputs,
        fan_in,
        lambda lane: dense_input_seed(parameters["input_seed"], lane),
    )
    weight_bits, weight_source = _dense_encoders(
        f"{name}_weight",
        weights,
        fan_in * neurons,
        lambda lane: dense_weight_seed(parameters["weight_seed"], lane),
    )
    body = input_source + weight_source
    count_width = fan_in.bit_length()
    product_width = width + count_width + 1
    ymin = _signed_literal(parameters["y_min"], product_width)
    span = _signed_literal(parameters["y_max"] - parameters["y_min"], product_width)
    lif_parameters = {"dw": width, "frac": 8, "vr": 0, "reset": 0, "vt": 256, "rp": 0}
    spikes = [f"{name}_spike_{index}" for index in range(neurons)]
    for neuron, spike in enumerate(spikes):
        count, current = f"{name}_count_{neuron}", f"{name}_current_{neuron}"
        terms = " + ".join(
            f"({bit} & {weight_bits[neuron * fan_in + lane]})"
            for lane, bit in enumerate(input_bits)
        )
        body.append(f"wire [{count_width - 1}:0] {count} = {terms};")
        body.append(
            f"wire signed [{product_width - 1}:0] {current}_wide = "
            f"{ymin} + ({span} * $signed({{1'b0, {count}}})) / {product_width}'sd{fan_in};\n"
            f"wire signed [{width - 1}:0] {current} = {current}_wide[{width - 1}:0];"
        )
        body.append(lif_step(spike, current, leak, gain, f"{width}'sd0", lif_parameters))
    body.append(f"wire [{neurons - 1}:0] {name} = {{{', '.join(reversed(spikes))}}};")
    return "\n".join(body)


def dcls_history(name: str, spike: str, offsets: tuple[int, ...]) -> tuple[str, list[str]]:
    """Encode the delayed events as a shift history, independent of the device ring buffer."""
    history_length = max(offsets)
    if history_length == 0:
        return "", [spike] * len(offsets)
    next_history = (
        spike if history_length == 1 else f"{{{name}_history[{history_length - 2}:0], {spike}}}"
    )
    source = f"""
    reg [{history_length - 1}:0] {name}_history;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) {name}_history <= 0;
        else {name}_history <= {next_history};
"""
    signals = [spike if offset == 0 else f"{name}_history[{offset - 1}]" for offset in offsets]
    return source, signals


def dcls_constant(
    name: str, taps: list[str], weights: tuple[int, ...], centre: int, sigma: int
) -> str:
    """Render the Python contraction output for each symbolic tap-activity pattern."""
    cases = []
    for pattern in range(1 << len(taps)):
        active = [(pattern >> index) & 1 for index in range(len(taps))]
        # Non-positive sigma is rejected by the Python contraction and the HDL
        # exposes a zero weighted output for that invalid-domain input.
        value = dcls_max_forward_q88(active, weights, centre, sigma).output_q88 if sigma > 0 else 0
        cases.append(f"            {len(taps)}'d{pattern}: {name} = {_signed_literal(value, 16)};")
    rows = "\n".join(cases)
    signals = ", ".join(reversed(taps))
    return f"""
    reg signed [15:0] {name};
    always @* begin
        case ({{{signals}}})
{rows}
            default: {name} = 0;
        endcase
    end
"""


def dcls_symbolic(name: str, taps: list[str], weights: str, centre: str, sigma: str) -> str:
    """Lift the Q8.8 Python tent contraction to signed symbolic input words."""
    lines = [
        f"wire signed [31:0] {name}_centre = $signed({centre});",
        f"wire signed [31:0] {name}_sigma = $signed({sigma});",
        f"wire signed [31:0] {name}_divisor = {name}_sigma > 0 ? {name}_sigma : 32'sd1;",
    ]
    terms = []
    for index, active in enumerate(taps):
        tap = f"{name}_tap{index}"
        term = f"{tap}_term"
        lines.extend(
            (
                f"wire signed [31:0] {tap}_delta = 32'sd{index * 256} - {name}_centre;",
                f"wire signed [31:0] {tap}_distance = {tap}_delta < 0 ? -{tap}_delta : {tap}_delta;",
                f"wire signed [31:0] {tap}_gate = {tap}_distance < {name}_sigma ? "
                f"(({name}_sigma - {tap}_distance) <<< 8) / {name}_divisor : 32'sd0;",
                f"wire signed [15:0] {tap}_weight = {weights}[{index * 16} +: 16];",
                f"wire signed [31:0] {term} = {active} ? {tap}_weight * {tap}_gate : 32'sd0;",
            )
        )
        terms.append(term)
    lines.extend(
        (
            f"wire signed [31:0] {name}_sum = {' + '.join(terms)};",
            f"wire signed [15:0] {name} = {name}_sum > 32'sd8388352 ? 16'sh7fff : "
            f"{name}_sum < -32'sd8388608 ? 16'sh8000 : {name}_sum[23:8];",
        )
    )
    # Three products of a signed 16-bit weight and a gate <= 256 fit in i32.
    return "\n".join(lines)
