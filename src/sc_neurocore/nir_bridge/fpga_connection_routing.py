# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR/ONNX → FPGA network compiler
"""Connection layout, delay validation, and fixed-point RTL literals."""

import math
from typing import Any

import numpy as np

from .fpga_compilation_result import SCNIRExternalInputManifestEntry
from .neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec
from .neuron_graph_contracts import DelaySteps
from .quantise_params import QuantisedGraph
from .refusals import NirRefusal

DelayVector = tuple[int, ...]
_MAX_SYNTHESISABLE_DELAY_STEPS = 1024


def validate_connection_routing(graph: NeuronGraph) -> None:
    """Validate connection shapes, external lanes, and delay vectors before lowering.

    The SC-NIR conversion and all three interconnect emitters index connection
    matrices by source column. Validating the matrix rank first converts malformed
    direct ``NeuronGraph`` input into a stable ``ValueError`` instead of leaking an
    ``IndexError`` from a downstream conversion step.

    Parameters
    ----------
    graph : NeuronGraph
        Network graph whose connection layout will be lowered to RTL.

    Raises
    ------
    NirRefusal
        If a connection matrix, endpoint width, bias, threshold, or delay is
        inconsistent with its source and destination populations.
    """
    pop_by_name = {pop.name: pop for pop in graph.populations}
    for conn in graph.connections:
        weights = np.asarray(conn.weights)
        if weights.ndim != 2:
            raise NirRefusal(f"Connection {conn.src}->{conn.dst} weights must be a 2-D matrix")
    _, _, external_widths = _external_input_layout(
        graph.connections,
        pop_by_name,
        graph.populations,
    )
    for conn in graph.connections:
        weights = np.asarray(conn.weights)
        dst_pop = pop_by_name.get(conn.dst)
        if dst_pop is None:
            raise NirRefusal(f"Connection destination {conn.dst!r} is not a neuron population")
        if weights.shape[0] != dst_pop.n_neurons:
            raise NirRefusal(
                f"Connection {conn.src}->{conn.dst} has {weights.shape[0]} "
                f"destination rows for {dst_pop.n_neurons} destination neurons"
            )
        src_pop = pop_by_name.get(conn.src)
        expected_src = src_pop.n_neurons if src_pop is not None else external_widths[conn.src]
        if weights.shape[1] != expected_src:
            raise NirRefusal(
                f"Connection {conn.src}->{conn.dst} has {weights.shape[1]} "
                f"source columns for {expected_src} source signals"
            )
        _normalise_connection_delay_steps(
            conn.delay_steps,
            expected_src,
            f"Connection {conn.src}->{conn.dst}",
        )
        if conn.bias is not None and np.asarray(conn.bias).reshape(-1).size != dst_pop.n_neurons:
            raise NirRefusal(
                f"Connection {conn.src}->{conn.dst} bias length does not match "
                f"{dst_pop.n_neurons} destination neurons"
            )
        if conn.source_threshold is not None:
            source_threshold = np.asarray(conn.source_threshold).reshape(-1)
            if source_threshold.size != expected_src:
                raise NirRefusal(
                    f"Connection {conn.src}->{conn.dst} source_threshold length "
                    f"does not match {expected_src} source columns"
                )
        if conn.destination_threshold is not None:
            destination_threshold = np.asarray(conn.destination_threshold).reshape(-1)
            if destination_threshold.size != dst_pop.n_neurons:
                raise NirRefusal(
                    f"Connection {conn.src}->{conn.dst} destination_threshold length "
                    f"does not match {dst_pop.n_neurons} destination neurons"
                )


def _signed_hex(value: int, width: int) -> str:
    """Emit a width-limited signed Verilog literal."""
    if width < 1:
        raise NirRefusal(f"a Verilog literal needs at least one bit, not {width}")
    n_hex = max(1, (width + 3) // 4)
    return f"{width}'sh{int(value) & ((1 << width) - 1):0{n_hex}x}"


def _ceil_log2_at_least_one(value: int) -> int:
    """Return ceil(log2(value)) with a lower bound of 1."""
    return max(1, math.ceil(math.log2(max(1, value))))


def _connection_sources_are_analogue(pop: NeuronSpec) -> bool:
    """Whether a population output should be routed as an analogue state."""
    return pop.neuron_type in {"li", "cuba_li", "integrator"}


def _external_input_layout(
    conns: list[ConnectionSpec],
    pop_by_name: dict[str, NeuronSpec],
    pops: list[NeuronSpec],
) -> tuple[int, dict[str, int], dict[str, int]]:
    """Assign stable flattened input-bus lanes to each external source name."""
    offsets: dict[str, int] = {}
    widths: dict[str, int] = {}
    cursor = 0
    for conn in conns:
        if conn.src in pop_by_name:
            continue
        width = int(np.asarray(conn.weights).shape[1])
        if width <= 0:
            raise NirRefusal(f"Connection {conn.src}->{conn.dst} has no external source columns")
        existing = widths.get(conn.src)
        if existing is not None:
            if existing != width:
                raise NirRefusal(
                    f"External source {conn.src!r} is used with inconsistent widths "
                    f"{existing} and {width}"
                )
            continue
        offsets[conn.src] = cursor
        widths[conn.src] = width
        cursor += width

    if offsets:
        return cursor, offsets, widths
    if pops:
        return max(1, pops[0].n_neurons), {}, {}
    raise NirRefusal("interconnect requires at least one neuron population")


def _external_input_manifest(graph: QuantisedGraph) -> tuple[SCNIRExternalInputManifestEntry, ...]:
    """Return the flattened input-bus layout used by generated top-level RTL."""
    pop_by_name = {pop.name: pop for pop in graph.populations}
    _, offsets, widths = _external_input_layout(graph.connections, pop_by_name, graph.populations)
    return tuple(
        SCNIRExternalInputManifestEntry(source=source, offset=offsets[source], width=widths[source])
        for source in sorted(offsets, key=lambda item: offsets[item])
    )


def connection_delays(conn: ConnectionSpec) -> DelayVector:
    """Return the delay of every source column of a connection.

    Parameters
    ----------
    conn : ConnectionSpec
        Connection with one delay for all columns or with one for each.

    Returns
    -------
    DelayVector
        Whole steps, one entry for each column of the weights.
    """
    return _normalise_connection_delay_steps(
        conn.delay_steps,
        int(np.asarray(conn.weights).shape[1]),
        f"Connection {conn.src}->{conn.dst}",
    )


def external_lane(lane: int, delay: int) -> str:
    """Return the Verilog name of an input lane as it was some steps ago.

    Parameters
    ----------
    lane : int
        Lane of the input bus.
    delay : int
        Steps between the input and its use.

    Returns
    -------
    str
        ``ext_input_{lane}``, with ``_d{delay}`` behind it for an earlier step.
    """
    return f"ext_input_{lane}_d{delay}" if delay else f"ext_input_{lane}"


def delayed_input_lines(
    conns: list[ConnectionSpec],
    offsets: dict[str, int],
    lanes: int,
    data_width: int,
    when: str,
) -> list[str]:
    """Return the registers that keep the external inputs for the connections with a delay.

    :func:`external_lane` names the wires. Before the first step every lane counts as zero.

    Parameters
    ----------
    conns : list[ConnectionSpec]
        Connections of the network.
    offsets : dict[str, int]
        First lane of every external input. The other sources are populations.
    lanes : int
        Lanes of the input bus.
    data_width : int
        Bits of one lane.
    when : str
        Verilog condition of the clock that ends a step.

    Returns
    -------
    list[str]
        Verilog lines, none if no external input is delayed.
    """
    taps = {
        (delay, offsets[conn.src] + column)
        for conn in conns
        if conn.src in offsets
        for column, delay in enumerate(connection_delays(conn))
        if delay
    }
    lines: list[str] = []
    if taps:
        bus = lanes * data_width
        depth = max(delay for delay, _ in taps)
        kept = (
            f"{{I_ext_hist[{(depth - 1) * bus - 1}:0], I_ext_flat}}" if depth > 1 else "I_ext_flat"
        )
        lines += [
            "    // External inputs of the steps before, the last step lowest",
            f"    reg [{depth * bus - 1}:0] I_ext_hist;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) I_ext_hist <= 0;",
            f"        else if ({when}) I_ext_hist <= {kept};",
            "    end",
            *(
                f"    wire signed [DATA_WIDTH - 1:0] {external_lane(lane, delay)} = "
                f"I_ext_hist[{(delay - 1) * bus + lane * data_width} +: DATA_WIDTH];"
                for delay, lane in sorted(taps)
            ),
            "",
        ]
    return lines


def _connection_has_thresholds(conn: Any) -> bool:
    """Whether a connection carries explicit NIR Threshold metadata."""
    return (
        getattr(conn, "source_threshold", None) is not None
        or getattr(conn, "destination_threshold", None) is not None
    )


def _normalise_connection_delay_steps(
    delay_steps: DelaySteps,
    source_width: int,
    label: str,
) -> DelayVector:
    """Return one validated delay value per source column."""
    if source_width <= 0:
        raise NirRefusal(f"{label} source width must be positive")
    steps = (delay_steps,) * source_width if isinstance(delay_steps, int) else tuple(delay_steps)
    if len(steps) != source_width:
        raise NirRefusal(
            f"{label} delay_steps vector length {len(steps)} does not match "
            f"source width {source_width}"
        )
    if min(steps) < 0:
        raise NirRefusal(f"{label} delay_steps must be non-negative")
    if max(steps) > _MAX_SYNTHESISABLE_DELAY_STEPS:
        raise NirRefusal(
            f"{label} has delay_steps={max(steps)}, above "
            f"the synthesis guard {_MAX_SYNTHESISABLE_DELAY_STEPS}"
        )
    return steps
