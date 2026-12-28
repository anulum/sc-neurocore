# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A layer of equal neurons around a compiled neuron

"""Put copies of a generated neuron side by side in one Verilog module."""

from __future__ import annotations

from sc_neurocore.compiler.equivalence_miter import MiterPort, parse_module_interface
from sc_neurocore.hdl_gen._ident import sanitize_ident

_SHARED = ("clk", "rst_n")
# IEEE 1800-2017, 6.9.1: a tool may limit the length of a vector, but not below this.
_WIDEST_VECTOR = 65536


def _slice(port: MiterPort) -> str:
    """Return the part of the port of the layer that belongs to one neuron."""
    if port.name in _SHARED:
        return port.name
    if port.width == 1:
        return f"{port.name}[index]"
    return f"{port.name}[index*{port.width} +: {port.width}]"


def neuron_layer(neuron_verilog: str, neuron: str, layer: str, count: int) -> str:
    """Return a module with ``count`` independent copies of a neuron.

    All copies share the clock and the reset. Every other port of the neuron
    becomes a vector with one word per copy; neuron 0 has the lowest bits.

    Parameters
    ----------
    neuron_verilog : str
        Verilog source of the neuron, from ``compile_to_verilog``.
    neuron : str
        Name of the neuron module in that source.
    layer : str
        Name of the module to write.
    count : int
        Number of neurons.

    Returns
    -------
    str
        Source of the neuron followed by the source of the layer.

    Raises
    ------
    ValueError
        If ``count`` is not a positive integer, if a vector would be longer than
        the 65536 bits that every tool has to accept, if both modules have one
        name, or if a name is not a Verilog identifier or is reserved.
    """
    if type(count) is not int or count < 1:
        raise ValueError(f"the number of neurons must be a positive integer, got {count!r}")
    sanitize_ident(neuron, context="neuron name")
    sanitize_ident(layer, context="layer name")
    if layer == neuron:
        raise ValueError(f"the layer and its neuron need different names, both are {layer!r}")
    ports = parse_module_interface(neuron_verilog, neuron)
    widest = max(port.width for port in ports if port.name not in _SHARED)
    if widest * count > _WIDEST_VECTOR:
        raise ValueError(
            f"{count} neurons with ports of {widest} bits need a vector of {widest * count} bits; "
            f"Verilog tools need not accept more than {_WIDEST_VECTOR}, "
            f"which are {_WIDEST_VECTOR // widest} neurons"
        )
    declarations, connections = [], []
    for port in ports:
        width = port.width if port.name in _SHARED else port.width * count
        span = "" if port.name in _SHARED else f"[{width - 1}:0] "
        declarations.append(f"    {port.direction} wire {span}{port.name}")
        connections.append(f"                .{port.name}({_slice(port)})")
    lines = [
        f"// {count} independent neurons; neuron 0 has the lowest bits of every vector",
        f"module {layer} (",
        ",\n".join(declarations),
        ");",
        "    genvar index;",
        "    generate",
        f"        for (index = 0; index < {count}; index = index + 1) begin : neurons",
        f"            {neuron} neuron (",
        ",\n".join(connections),
        "            );",
        "        end",
        "    endgenerate",
        "endmodule",
    ]
    return neuron_verilog.rstrip("\n") + "\n\n" + "\n".join(lines) + "\n"
