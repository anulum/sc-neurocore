# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Xilinx synthesis targets and design configurations

"""Select each Xilinx implementation, its RTL sources and its measured job weight."""

from __future__ import annotations

import argparse

# The legacy model disables its only ROM loaders under SYNTHESIS. Mapping a
# constant-folded datapath would give misleading resource counts.
EXCLUDED_MODULES = {
    "sc_dense_int8_sparse": "Weight initialisation is simulation-only.",
    "sc_shd_top": "The legacy delay and weight memories have no synthesis loader.",
    "sc_shd_axi_wrapper": "The register map cannot load the legacy core's weights or delays.",
}

# Yosys cannot parse SV unpacked-array ports (issue #2717, open since 2021).
# These modules are skipped when sv2v is not available.
SV_MODULES = frozenset(
    {
        "sc_aer_router",
        "sc_axil_cfg",
        "sc_firing_rate_bank",
        "sc_dense_layer_core",
        "sc_dense_layer_top",
        "sc_neurocore_top",
    }
)

_DENSE_PRIMITIVES = (
    "sc_bitstream_encoder",
    "sc_bitstream_synapse",
    "sc_dotproduct_to_current",
    "sc_lif_neuron",
)

# The Xilinx event core uses a pass-through clock gate and inferred RAM.
# Track hdl/shd_event/xilinx_7series.f rather than mixing technology bindings.
_EVENT_CLOCK = ("shd_event/tech/generic/cells_clkgate", "shd_event/sc_cg")
EVENT_RAM = "shd_event/tech/xilinx_7series/sc_mem"
_EVENT_CORE = (*_EVENT_CLOCK, "shd_event/sc_lanes", EVENT_RAM, "shd_event/sc_shd_event_p")

# Every synthesis top receives only its transitive HDL dependencies. Feeding
# every repository HDL file to every top makes synth_xilinx flatten unrelated
# designs and can exhaust the per-module timeout before producing any resource
# evidence.
MODULE_SOURCE_STEMS: dict[str, tuple[str, ...]] = {
    "sc_bitstream_encoder": ("sc_bitstream_encoder",),
    "sc_lif_neuron": ("sc_lif_neuron",),
    "sc_bitstream_synapse": ("sc_bitstream_synapse",),
    "sc_dotproduct_to_current": ("sc_dotproduct_to_current",),
    "sc_firing_rate_bank": ("sc_firing_rate_bank",),
    "sc_axil_cfg": ("sc_axil_cfg",),
    "sc_dense_layer_core": (*_DENSE_PRIMITIVES, "sc_dense_layer_core"),
    "sc_dense_layer_top": (*_DENSE_PRIMITIVES, "sc_dense_layer_top"),
    "sc_dense_matrix_layer": (*_DENSE_PRIMITIVES, "sc_dense_matrix_layer"),
    "sc_neurocore_top": (
        *_DENSE_PRIMITIVES,
        "sc_axil_cfg",
        "sc_dense_layer_core",
        "sc_firing_rate_bank",
        "sc_neurocore_top",
    ),
    "sc_aer_encoder": ("sc_aer_encoder",),
    "sc_aer_priority_queue": ("sc_aer_priority_queue",),
    "sc_aer_router": ("sc_aer_priority_queue", "sc_aer_router"),
    "sc_axil_cfg_param": ("sc_axil_cfg_param",),
    "sc_axis_interface": ("sc_axis_interface",),
    "sc_axonal_delay": ("sc_axonal_delay",),
    "sc_block_floating_dense": ("sc_block_floating_dense",),
    "sc_sync_2ff": ("sc_cdc_primitives",),
    "sc_gray_counter": ("sc_cdc_primitives",),
    "sc_async_fifo": ("sc_cdc_primitives",),
    "sc_cordiv": ("sc_cordiv",),
    "sc_dcls_axonal_delay": ("sc_dcls_axonal_delay",),
    "sc_dcls_tent_kernel": ("sc_dcls_tent_kernel",),
    "sc_dcls_layer_core": ("sc_dcls_axonal_delay", "sc_dcls_tent_kernel", "sc_dcls_layer_core"),
    "sc_decorrelator": ("sc_decorrelator",),
    "sc_dense_folded_q88_core": ("sc_dense_folded_q88_core",),
    "sc_dma_controller": ("sc_dma_controller",),
    "sc_edt_controller": ("sc_edt_controller",),
    "sc_event_neuron": ("sc_event_neuron",),
    "sc_graph_forward": ("sc_graph_forward",),
    "sc_halton16_source": ("sc_halton16_source",),
    "sc_kuramoto_step": ("sc_kuramoto_step",),
    "sc_masking_shield": ("sc_masking_shield",),
    "sc_mixed_precision_dense": ("sc_mixed_precision_dense",),
    "sc_mux_add": ("sc_mux_add",),
    "sc_precision_envelope_guard": ("sc_precision_envelope_guard",),
    "sc_precision_overflow_trap": ("sc_precision_overflow_trap",),
    "sc_rstdp_synapse": ("sc_rstdp_synapse",),
    "sc_shd_int_core": ("sc_shd_int_core",),
    "sc_softmax_attention": ("sc_softmax_attention",),
    "sc_stdp_synapse": ("sc_stdp_synapse",),
    "sc_tmr_voter": ("sc_tmr_voter",),
    "sc_vmin_lif_neuron": ("sc_vmin_lif_neuron",),
    "adc_to_spike_quantiser": ("sensors/adc_to_spike_quantiser",),
    "OPENROAD_CLKGATE": _EVENT_CLOCK[:1],
    "sc_cg": _EVENT_CLOCK,
    "sc_lanes": (*_EVENT_CLOCK, "shd_event/sc_lanes"),
    "sc_mem": (EVENT_RAM,),
    "sc_shd_event_p": _EVENT_CORE,
    "sc_shd_event_axi": (*_EVENT_CORE, "shd_event/sc_shd_event_axi"),
}
MODULES = list(MODULE_SOURCE_STEMS)


# Exercise the same widths and traffic as the router backpressure test. The
# dense shapes cover a block spanning two rows, a final partial block and a
# partial group of five lanes. They retain the original arithmetic widths.
PARAMETERS = {
    "sc_aer_router": {
        "N_SRC": 4,
        "N_TGT": 16,
        "MAX_FANOUT": 8,
        "DATA_WIDTH": 8,
        "TIMESTAMP_WIDTH": 8,
        "PRIO_WIDTH": 2,
        "PRIORITY_ENABLED": 1,
        "QUEUE_DEPTH": 4,
        "MAX_LATENCY_CYCLES": 1000,
    },
    "sc_mixed_precision_dense": {"N_INPUTS": 5, "N_OUTPUTS": 2},
    "sc_block_floating_dense": {"N_INPUTS": 5, "N_OUTPUTS": 2, "BLOCK_SIZE": 3},
    "sc_dense_folded_q88_core": {"N_INPUTS": 8, "N_NEURONS": 8},
}

# Rewriting the dividers with the entire default ABC9 script can make
# the final equivalence check outlast the CI job. A sweep saves about
# half the LUTs on graph aggregation. The delay layer maps directly.
# Both flows retain the final ABC9 equivalence check.
ABC9_SCRIPTS = {
    "sc_graph_forward": "+&scorr; &sweep; &if {W} {D} {R} -v",
    "sc_dcls_layer_core": "+&if {W} {D} {R} -a -v",
}
SHD_NETWORK = "hdl/fixtures/shd_int_network.json"

# Rounded CPU seconds on the reference synthesis run. Use the typical
# small-top cost for the rest. A safety timeout is not a scheduling weight.
_COST_SECONDS = {
    "sc_aer_priority_queue": 24,
    "sc_block_floating_dense": 62,
    "sc_dcls_layer_core": 75,
    "sc_dcls_tent_kernel": 242,
    "sc_dense_folded_q88_core": 104,
    "sc_dense_layer_core": 19,
    "sc_dense_layer_top": 16,
    "sc_dense_matrix_layer": 78,
    "sc_graph_forward": 106,
    "sc_kuramoto_step": 32,
    "sc_lanes": 136,
    "sc_mixed_precision_dense": 22,
    "sc_neurocore_top": 28,
    "sc_precision_envelope_guard": 20,
    "sc_shd_event_axi": 476,
    "sc_shd_event_p": 156,
    "sc_shd_int_core": 243,
    "sc_softmax_attention": 536,
    "adc_to_spike_quantiser": 22,
}


def configuration(module: str) -> dict[str, object]:
    """Identify non-default parameters, trained inputs and LUT mapping options.

    Parameters
    ----------
    module : str
        Name of the registered synthesis top.

    Returns
    -------
    dict[str, object]
        The settings needed to interpret and reproduce this design's measurements.
    """
    if module in PARAMETERS:
        return {"parameters": PARAMETERS[module]}
    if module in ABC9_SCRIPTS:
        return {"abc9_script": ABC9_SCRIPTS[module]}
    if module == "sc_shd_int_core":
        return {"network": SHD_NETWORK}
    return {}


def synthesis_shard(selection: str) -> list[str]:
    """Assign the most expensive designs first, retaining inventory order in each job.

    Parameters
    ----------
    selection : str
        A one-based index and total job count separated by a slash.

    Returns
    -------
    list[str]
        The selected nonempty partition of the registered tops.

    Raises
    ------
    argparse.ArgumentTypeError
        The selection is malformed or would leave an empty job.
    """
    index, _, count = selection.partition("/")
    if (
        not index.isdecimal()
        or not count.isdecimal()
        or not 1 <= int(index) <= int(count) <= len(MODULES)
    ):
        raise argparse.ArgumentTypeError(f"expected N/M with 1 <= N <= M <= {len(MODULES)}")
    loads = [0] * int(count)
    assigned: dict[str, int] = {}
    costs = {name: _COST_SECONDS.get(name, 12) for name in MODULES}
    for name in sorted(MODULES, key=costs.__getitem__, reverse=True):
        worker = loads.index(min(loads))
        assigned[name] = worker
        loads[worker] += costs[name]
    return [name for name in MODULES if assigned[name] == int(index) - 1]
