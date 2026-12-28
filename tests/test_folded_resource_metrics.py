# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Folded interconnect resource-metric tests

"""Architectural resource accounting for the folded (time-multiplexed) interconnect.

Covers :class:`FoldedResourceMetrics`, the ``_folded_resource_metrics`` builder across
the supported fold shapes (connection-less, external-weighted, recurrent, multi-state),
and that ``compile_network_to_fpga`` attaches the metrics only for the folded path.
"""

from __future__ import annotations

import numpy as np

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.nir_bridge import FoldedResourceMetrics, compile_network_to_fpga, quantise_graph
from sc_neurocore.nir_bridge.fpga_compiler import _folded_resource_metrics
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec

_DW, _FR = 16, 8


def _quantised(ng: NeuronGraph) -> object:
    return quantise_graph(ng, Q88(data_width=_DW, fraction=_FR))


def _lif_pop(n: int, name: str = "pop0", ntype: str = "lif") -> NeuronSpec:
    return NeuronSpec(name=name, neuron_type=ntype, n_neurons=n, params={}, dt=1.0)


def test_connectionless_metrics() -> None:
    """A population without connections needs one element and no multiplier."""
    ng = NeuronGraph(
        populations=[_lif_pop(6)], connections=[], input_pop="pop0", output_pop="pop0", dt=1.0
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m == FoldedResourceMetrics(
        neurons=6,
        state_vars_per_neuron=1,
        pe_instances=1,
        shared_multipliers=0,
        state_ram_bits=6 * 1 * _DW,
        cycles_per_tick=7,
        direct_neuron_instances=6,
    )


def test_weighted_external_metrics() -> None:
    """Every external source column gets one multiplier, which all neurons share."""
    ng = NeuronGraph(
        populations=[_lif_pop(5)],
        connections=[ConnectionSpec(src="stim", dst="pop0", weights=np.ones((5, 3), np.float32))],
        input_pop="stim",
        output_pop="pop0",
        dt=1.0,
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m.shared_multipliers == 3  # one per external source column, shared across neurons
    assert m.state_ram_bits == 5 * _DW
    assert m.cycles_per_tick == 6
    assert m.pe_instances == 1 and m.direct_neuron_instances == 5


def test_recurrent_excludes_spiking_multipliers() -> None:
    """A connection that carries spikes adds columns and weights, but no multiplier."""
    # External weighted conn contributes multipliers; the spiking self-connection does not.
    ng = NeuronGraph(
        populations=[_lif_pop(5)],
        connections=[
            ConnectionSpec(src="stim", dst="pop0", weights=np.ones((5, 3), np.float32)),
            ConnectionSpec(src="pop0", dst="pop0", weights=np.zeros((5, 5), np.float32)),
        ],
        input_pop="stim",
        output_pop="pop0",
        dt=1.0,
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m.shared_multipliers == 3  # recurrent (spike-gated) adds no multiplier
    assert m.fan_in_columns == 3 + 5  # but it adds its columns and their weights
    assert m.weight_rom_bits == (5 * 3 + 5 * 5) * _DW


def test_multistate_neuron_state_ram() -> None:
    """A neuron with two state variables doubles the bits of the state memory."""
    # cuba_lif has two state variables (i_syn, v) → wider BRAM word.
    ng = NeuronGraph(
        populations=[_lif_pop(4, ntype="cuba_lif")],
        connections=[],
        input_pop="pop0",
        output_pop="pop0",
        dt=1.0,
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m.state_vars_per_neuron == 2
    assert m.state_ram_bits == 4 * 2 * _DW


def test_as_dict_round_trips_all_fields() -> None:
    """The dictionary holds every field, also those that keep their default."""
    m = FoldedResourceMetrics(
        neurons=8,
        state_vars_per_neuron=2,
        pe_instances=1,
        shared_multipliers=4,
        state_ram_bits=256,
        cycles_per_tick=9,
        direct_neuron_instances=8,
    )
    assert m.as_dict() == {
        "neurons": 8,
        "state_vars_per_neuron": 2,
        "pe_instances": 1,
        "shared_multipliers": 4,
        "state_ram_bits": 256,
        "cycles_per_tick": 9,
        "direct_neuron_instances": 8,
        "populations": 1,
        "param_rom_bits": 0,
        "fan_in_columns": 0,
        "weight_rom_bits": 0,
    }


def test_two_population_metrics_share_one_pe() -> None:
    """Two populations of one neuron type share one element, and only the external input multiplies."""
    # Two LIF populations: an external-weighted input pop feeding a spiking output pop.
    inp = _lif_pop(4, name="inp")
    out = _lif_pop(3, name="out")
    ng = NeuronGraph(
        populations=[inp, out],
        connections=[
            ConnectionSpec(src="stim", dst="inp", weights=np.ones((4, 2), np.float32)),
            ConnectionSpec(src="inp", dst="out", weights=np.ones((3, 4), np.float32)),
        ],
        input_pop="stim",
        output_pop="out",
        dt=1.0,
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m.populations == 2
    assert m.neurons == 7 and m.direct_neuron_instances == 7
    assert m.pe_instances == 1  # both populations are LIF → one shared PE
    assert m.cycles_per_tick == 8  # 7 process cycles + 1 commit
    assert m.state_ram_bits == 7 * 1 * _DW
    # Only the external projection contributes multipliers; the inter-pop spiking fan-in does not.
    assert m.shared_multipliers == 2


def test_mixed_type_metrics_count_one_pe_per_type() -> None:
    """Each neuron type gets an element of its own, and the state memory adds up both widths."""
    # An LIF input pop feeding a two-state cuba_lif output pop → two distinct PEs.
    inp = _lif_pop(4, name="inp")
    out = _lif_pop(2, name="out", ntype="cuba_lif")
    ng = NeuronGraph(
        populations=[inp, out],
        connections=[
            ConnectionSpec(src="stim", dst="inp", weights=np.ones((4, 2), np.float32)),
            ConnectionSpec(src="inp", dst="out", weights=np.ones((2, 4), np.float32)),
        ],
        input_pop="stim",
        output_pop="out",
        dt=1.0,
    )
    m = _folded_resource_metrics(_quantised(ng), data_width=_DW)
    assert m.populations == 2
    assert m.pe_instances == 2  # lif + cuba_lif
    assert m.state_vars_per_neuron == 2  # widest state-var count (cuba_lif)
    assert m.state_ram_bits == (4 * 1 + 2 * 2) * _DW


def test_compile_network_attaches_metrics_only_when_folded() -> None:
    """Only a network that was compiled folded on request carries the metrics."""
    ng = NeuronGraph(
        populations=[_lif_pop(6)], connections=[], input_pop="pop0", output_pop="pop0", dt=1.0
    )
    folded = compile_network_to_fpga(ng, interconnect="folded")
    assert folded.interconnect == "folded"
    assert folded.folded_metrics is not None
    assert folded.folded_metrics.neurons == 6
    assert folded.folded_metrics.direct_neuron_instances == 6

    direct = compile_network_to_fpga(ng, interconnect="direct")
    assert direct.interconnect == "direct"
    assert direct.folded_metrics is None

    auto = compile_network_to_fpga(ng)
    assert auto.folded_metrics is None  # never auto-selected
