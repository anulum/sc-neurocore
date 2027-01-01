# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verilog of the trained stochastic product
"""Emit the circuit that multiplies an input stream with a trained weight.

The two sources of the SC-NIR document compare their samples with the rate of the input
and with the rate of the addressed weight. The two bits meet in an XNOR gate for bipolar
streams and in an AND gate for unipolar ones, and a counter adds up the ones of one
stream.

Input and weights are signed Q1.15 words. A bipolar value ``v`` has the rate
``(v + 1) / 2``; as a sixteen-bit threshold that is the word with its sign bit inverted.
A unipolar value is its own rate, so its threshold is the word shifted left by one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..compiler.intelligence.weight_rom import generate_weight_rom
from ..hdl_gen._ident import sanitize_ident
from ..ir.scnir_hdl import SCNIRHDLSourceManifestEntry, build_scnir_source_bundle
from ..ir.scnir_schema import SCNIRDocument
from ._sc_streams import generated_lfsr_seeds_are_independent

WEIGHT_ROM_MODULE = "sc_nir_weight_rom"

_Q15_ONE = 1 << 15
_SOURCE_OUTPUTS = {"lfsr16": (".state()",), "sobol16": (".value()", ".index()")}


@dataclass(frozen=True, slots=True)
class StochasticProductCircuit:
    """Verilog of one trained stochastic product.

    Attributes
    ----------
    modules : dict[str, str]
        Source text of every module by its name: the top module, the weight ROM and the
        two stream sources.
    sources : tuple[SCNIRHDLSourceManifestEntry, ...]
        What each stream source was generated from, the input first.
    weight_words : tuple[tuple[int, ...], ...]
        Trained weights as signed Q1.15 integers, one row per output.
    """

    modules: dict[str, str]
    sources: tuple[SCNIRHDLSourceManifestEntry, ...]
    weight_words: tuple[tuple[int, ...], ...]


def build_stochastic_product_circuit(
    document: SCNIRDocument,
    weights: Sequence[Sequence[float]],
    *,
    module_name: str,
) -> StochasticProductCircuit:
    """Generate the circuit of a trained product from its two streams and its weights.

    Parameters
    ----------
    document : SCNIRDocument
        SC-NIR document that holds the input stream and then the weight stream.
    weights : Sequence[Sequence[float]]
        Trained weights, one row per output.
    module_name : str
        Name of the top module.

    Returns
    -------
    StochasticProductCircuit
        The modules, the manifest rows of the sources and the weight words.

    Raises
    ------
    ValueError
        If the streams differ in length or encoding, their generator has no sixteen-bit
        hardware source, the two register phases depend on each other, or a weight is
        outside the range of the encoding.
    """
    input_stream, weight_stream = document.streams
    length, encoding = input_stream.bitstream_length, input_stream.encoding
    if (weight_stream.bitstream_length, weight_stream.encoding) != (length, encoding):
        raise ValueError(
            "stochastic backprop handoff requires one shared bitstream_length and encoding"
        )
    words = _weight_words(weights, bipolar=encoding == "bipolar")
    bundle = build_scnir_source_bundle(document)
    input_source, weight_source = bundle.manifest
    if input_source.source_kind == "lfsr16" and not generated_lfsr_seeds_are_independent(
        input_source.seed, weight_source.seed
    ):
        raise ValueError(
            "input_seed and weight_seed start the generated registers at phases whose "
            "streams depend on each other; choose another weight_seed"
        )
    top = _top_module(
        sanitize_ident(module_name, context="module name"),
        sources=(input_source, weight_source),
        address_bits=max(1, (sum(map(len, words)) - 1).bit_length()),
        length=length,
        bipolar=encoding == "bipolar",
    )
    rom = generate_weight_rom([list(row) for row in words], WEIGHT_ROM_MODULE)
    return StochasticProductCircuit(
        modules={module_name: top, WEIGHT_ROM_MODULE: rom, **bundle.modules},
        sources=bundle.manifest,
        weight_words=words,
    )


def _weight_words(
    weights: Sequence[Sequence[float]], *, bipolar: bool
) -> tuple[tuple[int, ...], ...]:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("trained weights must be a non-empty matrix")
    lowest = -1.0 if bipolar else 0.0
    if not bool(np.all((values >= lowest) & (values <= 1.0))):
        raise ValueError(f"trained weights must be finite and within {lowest:g}..1")
    words = np.minimum(np.rint(values * _Q15_ONE), _Q15_ONE - 1).astype(np.int64)
    return tuple(tuple(int(word) for word in row) for row in words)


def _threshold(word: str, *, bipolar: bool) -> str:
    if bipolar:
        return f"{{~{word}[15], {word}[14:0]}}"
    return f"{word}[15] ? 16'd0 : {{{word}[14:0], 1'b0}}"


def _source_instance(source: SCNIRHDLSourceManifestEntry, role: str) -> list[str]:
    connections = (
        ".clk(clk)",
        ".rst_n(rst_n)",
        f".threshold({role}_threshold)",
        f".bit_out({role}_bit)",
        *_SOURCE_OUTPUTS[source.source_kind],
    )
    return [
        f"    {source.module_name} {role}_source (",
        ",\n".join(f"        {connection}" for connection in connections),
        "    );",
    ]


def _top_module(
    name: str,
    *,
    sources: tuple[SCNIRHDLSourceManifestEntry, SCNIRHDLSourceManifestEntry],
    address_bits: int,
    length: int,
    bipolar: bool,
) -> str:
    product = "~(input_bit ^ weight_bit)" if bipolar else "input_bit & weight_bit"
    lines = [
        f"module {name} (",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire signed [15:0] input_value,",
        f"    input wire [{address_bits - 1}:0] weight_address,",
        "    output wire product_bit,",
        "    output reg [31:0] product_ones,",
        "    output wire done",
        ");",
        "",
        f"    localparam integer SCNIR_BITSTREAM_LENGTH = {length};",
        f"    localparam integer SCNIR_STREAM_COUNT = {len(sources)};",
        f"    localparam integer SCNIR_SOURCE_MODULE_COUNT = {len(sources)};",
        "",
        "    wire signed [15:0] weight_value;",
        f"    wire [15:0] input_threshold = {_threshold('input_value', bipolar=bipolar)};",
        f"    wire [15:0] weight_threshold = {_threshold('weight_value', bipolar=bipolar)};",
        "    wire input_bit;",
        "    wire weight_bit;",
        "    reg [31:0] cycle;",
        "",
        f"    {WEIGHT_ROM_MODULE} weights (",
        "        .addr(weight_address),",
        "        .data(weight_value)",
        "    );",
        *_source_instance(sources[0], "input"),
        *_source_instance(sources[1], "weight"),
        "",
        f"    assign product_bit = {product};",
        "    assign done = (cycle == SCNIR_BITSTREAM_LENGTH);",
        "",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) begin",
        "            cycle <= 32'd0;",
        "            product_ones <= 32'd0;",
        "        end else if (!done) begin",
        "            cycle <= cycle + 32'd1;",
        "            product_ones <= product_ones + {31'd0, product_bit};",
        "        end",
        "    end",
        "endmodule",
    ]
    return "\n".join(lines)
