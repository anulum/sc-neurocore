# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the layer of equal neurons

"""Build layers around a compiled neuron and let Yosys read their ports."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.export.neuron_layer import neuron_layer
from sc_neurocore.model_zoo.model_zoo import IzhikevichPlugin, VerilogGenerator

_NEURON = VerilogGenerator(32, 16).generate(IzhikevichPlugin(), module_name="cell_0")


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys reads the layer")
@pytest.mark.parametrize("count", [1, 3])
def test_the_layer_has_one_word_per_neuron(tmp_path: Path, count: int) -> None:
    """Clock and reset are shared, every other port grows with the number of neurons."""
    (tmp_path / "layer.v").write_text(
        neuron_layer(_NEURON, "cell_0", "layer", count), encoding="utf-8"
    )
    script = "read_verilog layer.v; hierarchy -check -top layer; proc; check -assert; "
    subprocess.run(
        ["yosys", "-q", "-p", script + "write_json layer.json"], cwd=tmp_path, check=True
    )
    layer = json.loads((tmp_path / "layer.json").read_text(encoding="utf-8"))["modules"]["layer"]
    assert {
        name: (port["direction"], len(port["bits"])) for name, port in layer["ports"].items()
    } == {
        "clk": ("input", 1),
        "rst_n": ("input", 1),
        "I_t": ("input", 32 * count),
        "spike_out": ("output", count),
        "V_out": ("output", 32 * count),
        "u_out": ("output", 32 * count),
    }
    assert sorted(cell["type"] for cell in layer["cells"].values()) == ["cell_0"] * count


@pytest.mark.parametrize("count", [0, -3, True, 1.0])
def test_a_layer_without_neurons_is_refused(count: int) -> None:
    """A number that is no positive integer never becomes a loop."""
    with pytest.raises(ValueError, match="number of neurons must be a positive integer"):
        neuron_layer(_NEURON, "cell_0", "layer", count)


def test_the_longest_vector_is_that_of_the_language() -> None:
    """One neuron more than fits into 65536 bits is refused with the largest number."""
    assert "[65535:0] V_out" in neuron_layer(_NEURON, "cell_0", "layer", 2048)
    with pytest.raises(ValueError, match="65568 bits; .* which are 2048 neurons"):
        neuron_layer(_NEURON, "cell_0", "layer", 2049)


def test_one_name_for_both_modules_is_refused() -> None:
    """The second definition would replace the neuron."""
    with pytest.raises(ValueError, match="need different names, both are 'cell_0'"):
        neuron_layer(_NEURON, "cell_0", "cell_0", 2)


@pytest.mark.parametrize("name", ["", "2nd", "two words", "layer; endmodule module other", "wire"])
def test_a_name_that_verilog_cannot_hold_is_refused(name: str) -> None:
    """The names go into the source as they are, so both have to be plain identifiers."""
    with pytest.raises(ValueError, match="layer name"):
        neuron_layer(_NEURON, "cell_0", name, 2)
    with pytest.raises(ValueError, match="neuron name"):
        neuron_layer(_NEURON, name, "layer", 2)
