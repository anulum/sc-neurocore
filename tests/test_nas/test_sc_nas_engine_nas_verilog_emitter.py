# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the SystemVerilog of searched networks

"""The packages that hand the layers of a searched network to a design."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.nas.sc_nas_engine import (
    DecorrelationStrategy,
    LayerConfig,
    NASVerilogEmitter,
    NeuronType,
    SCCandidate,
    run_nas,
)
from tests.neuron_rtl_support import needs_icarus, simulate


def _candidate() -> SCCandidate:
    """Return two evaluated layers."""
    candidate = SCCandidate(
        layers=[
            LayerConfig(32, NeuronType.LIF, 256, DecorrelationStrategy.LFSR),
            LayerConfig(64, NeuronType.IZHIKEVICH, 512, DecorrelationStrategy.SOBOL),
        ],
        accuracy=0.95,
    )
    candidate.evaluate_resources()
    return candidate


def _bench(name: str, layers: int) -> str:
    """Return a module that prints every parameter of a package."""
    prints = "".join(
        f'        $display("%0d %0d %0s %0s", {name}::L{i}_NEURONS, {name}::L{i}_BITSTREAM, '
        f"{name}::L{i}_NEURON, {name}::L{i}_DECORR);\n"
        for i in range(layers)
    )
    return (
        f"module bench;\n    initial begin\n"
        f'        $display("%0d", {name}::LAYERS);\n{prints}'
        f"        $finish(0);\n    end\nendmodule\n"
    )


@needs_icarus
def test_a_design_reads_the_layers_of_every_network_of_a_front(tmp_path: Path) -> None:
    """Icarus prints the numbers and names of each layer as the candidate holds them."""
    report = run_nas(population_size=10, num_generations=3)
    packages = NASVerilogEmitter.emit_pareto(report.pareto_front)
    assert list(packages) == [f"sc_nas_pareto_{i}" for i in range(len(report.pareto_front))]
    assert packages
    for (name, package), candidate in zip(packages.items(), report.pareto_front, strict=True):
        printed = simulate(tmp_path, package + _bench(name, len(candidate.layers)))
        assert printed == [
            str(len(candidate.layers)),
            *(
                f"{layer.neurons} {layer.bitstream_length} "
                f"{layer.neuron_type.value} {layer.decorrelation.value}"
                for layer in candidate.layers
            ),
        ]


@needs_icarus
def test_every_neuron_model_and_decorrelator_can_be_written(tmp_path: Path) -> None:
    """Each value of both lists goes through the compiler and comes back."""
    candidate = SCCandidate(
        layers=[
            LayerConfig(16, model, 128, kind)
            for model in NeuronType
            for kind in DecorrelationStrategy
        ]
    )
    printed = simulate(
        tmp_path, NASVerilogEmitter.emit(candidate, "all_kinds") + _bench("all_kinds", 16)
    )
    assert printed[1:] == [
        f"16 128 {model.value} {kind.value}"
        for model in NeuronType
        for kind in DecorrelationStrategy
    ]


def test_the_head_names_the_estimates() -> None:
    """Accuracy and resources stand in the comments, and that they are estimates."""
    candidate = _candidate()
    lines = NASVerilogEmitter.emit(candidate).splitlines()
    assert lines[0].endswith(candidate.fingerprint)
    assert lines[1] == "// Estimated accuracy: 0.9500"
    assert lines[2].startswith(f"// Estimated use: {candidate.total_luts} LUTs, ")
    assert lines[3] == "package sc_nas_network;"
    assert lines[-1] == "endpackage"


@pytest.mark.parametrize("name", ["", "2nd", "my net", "a;b", "net\n"])
def test_a_name_that_verilog_does_not_know_is_refused(name: str) -> None:
    """The name goes into the source as it is, so it has to be an identifier."""
    with pytest.raises(ValueError, match="is no identifier of Verilog"):
        NASVerilogEmitter.emit(_candidate(), module_name=name)


def test_an_empty_front_gives_no_package() -> None:
    """Nothing found is nothing to write."""
    assert NASVerilogEmitter.emit_pareto([]) == {}
