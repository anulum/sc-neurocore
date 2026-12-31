# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA synthesis-resource guard tests

"""``compile_network_to_fpga`` fails closed on IR that would exhaust synthesis resources.

The direct and AER interconnects instantiate one module per neuron, so an unbounded neuron
count is a synthesis-time denial of service; the folded interconnect shares one processing
element and is bounded by its state-RAM depth instead, so it is allowed a higher ceiling.
Data widths beyond a hardware-plausible fixed-point datapath are also rejected. Every guard
must raise before any RTL is emitted, so these tests need no HDL toolchain.
"""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.nir_bridge.fpga_compiler import compile_network_to_fpga
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec


def _lif_graph(n_neurons: int) -> NeuronGraph:
    """Return a single connection-less LIF population of ``n_neurons`` neurons."""
    pop = NeuronSpec(name="pop0", neuron_type="lif", n_neurons=n_neurons, params={}, dt=1.0)
    return NeuronGraph(
        populations=[pop], connections=[], input_pop="pop0", output_pop="pop0", dt=1.0
    )


def _connected_graph(n_dst: int, n_src: int) -> NeuronGraph:
    """Return a population driven by one external connection with an ``n_dst x n_src`` weight ROM."""
    weights = np.ones((n_dst, n_src), dtype=np.float32)
    pop = NeuronSpec(name="pop0", neuron_type="lif", n_neurons=n_dst, params={}, dt=1.0)
    conn = ConnectionSpec(src="stim", dst="pop0", weights=weights)
    return NeuronGraph(
        populations=[pop], connections=[conn], input_pop="stim", output_pop="pop0", dt=1.0
    )


def test_rejects_empty_graph() -> None:
    """A graph without a neuron has nothing to compile."""
    graph = NeuronGraph(populations=[], connections=[], input_pop="", output_pop="")

    with pytest.raises(ValueError, match="at least one neuron"):
        compile_network_to_fpga(graph)


def test_rejects_data_width_above_ceiling() -> None:
    """128 bits are wider than any data path here."""
    with pytest.raises(ValueError, match="outside the synthesisable range"):
        compile_network_to_fpga(_lif_graph(4), data_width=128, fraction=8)


def test_rejects_zero_data_width() -> None:
    """A number needs at least one bit."""
    with pytest.raises(ValueError, match="outside the synthesisable range"):
        compile_network_to_fpga(_lif_graph(4), data_width=0, fraction=0)


def test_rejects_fraction_not_below_data_width() -> None:
    """The word needs a bit before its binary point."""
    # fraction == data_width leaves no integer or sign bit (negative integer bits).
    with pytest.raises(ValueError, match="0 <= fraction < data_width"):
        compile_network_to_fpga(_lif_graph(4), data_width=16, fraction=16)


def test_rejects_negative_fraction() -> None:
    """The binary point lies inside the word."""
    with pytest.raises(ValueError, match="0 <= fraction < data_width"):
        compile_network_to_fpga(_lif_graph(4), data_width=16, fraction=-1)


@pytest.mark.parametrize("interconnect", ["direct", None])
def test_one_neuron_over_the_unrolled_ceiling_is_refused(interconnect: str | None) -> None:
    """The direct and the automatic choice make one module for each neuron, up to 8192."""
    with pytest.raises(ValueError, match="8193 neurons.*guard 8192.*interconnect='folded'"):
        compile_network_to_fpga(_lif_graph(8193), interconnect=interconnect)


def test_the_folded_network_goes_beyond_the_unrolled_ceiling() -> None:
    """The network that the other interconnects refuse shares one processing element."""
    result = compile_network_to_fpga(_lif_graph(8193), interconnect="folded")
    assert result.total_neurons == 8193
    assert result.interconnect == "folded"
    assert result.top_module


def test_one_neuron_over_the_folded_ceiling_is_refused() -> None:
    """The state memory of the shared element has 262144 places, and the last one is usable."""
    assert compile_network_to_fpga(_lif_graph(262144), interconnect="folded").top_module
    with pytest.raises(ValueError, match="262145 neurons.*folded synthesis guard 262144"):
        compile_network_to_fpga(_lif_graph(262145), interconnect="folded")


@pytest.mark.parametrize("interconnect", ["direct", "folded"])
def test_one_row_over_the_synapse_ceiling_is_refused(interconnect: str) -> None:
    """The weight memory is shared, so its 2**20 places bound every interconnect."""
    with pytest.raises(ValueError, match="1049600 synapses.*weight-ROM synthesis guard 1048576"):
        compile_network_to_fpga(_connected_graph(1025, 1024), interconnect=interconnect)


def test_valid_small_network_passes_the_guard() -> None:
    """A small network compiles."""
    result = compile_network_to_fpga(_lif_graph(4), data_width=16, fraction=8)
    assert result.total_neurons == 4
    assert result.top_module


def test_valid_connected_network_passes_the_guard() -> None:
    """A small network with weights compiles."""
    result = compile_network_to_fpga(_connected_graph(3, 2), interconnect="direct")
    assert result.total_synapses == 6
    assert result.top_module
