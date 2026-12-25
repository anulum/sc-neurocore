# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the export pipeline with its own generator

"""Export neurons of the model zoo and simulate the layer that comes out."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.export.pipeline import FORMATS, ExportPipeline
from sc_neurocore.model_zoo.model_zoo import (
    IzhikevichPlugin,
    LIFPlugin,
    NeuronPlugin,
    PluginMeta,
    PluginRegistry,
)
from tests.neuron_plugin_support import DecayPlugin
from tests.neuron_rtl_support import needs_icarus, simulate

_BUILTINS = ["AdEx", "Hodgkin-Huxley", "Izhikevich", "LIF"]


def _registry(*plugins: NeuronPlugin) -> PluginRegistry:
    """Return a registry of a user with these plugins only."""
    registry = PluginRegistry()
    for plugin in plugins:
        registry.register(plugin)
    return registry


@needs_icarus
@pytest.mark.parametrize(
    ("plugin", "currents"),
    [
        (LIFPlugin(), [0.0, 2e-9, 5e-9]),
        (IzhikevichPlugin(), [40.0, 0.0]),
        (LIFPlugin(), [3e-9]),
    ],
    ids=["LIF-3", "Izhikevich-2", "LIF-1"],
)
def test_every_neuron_of_the_layer_computes_its_own_current(
    tmp_path: Path, plugin: NeuronPlugin, currents: list[float]
) -> None:
    """Neurons with different inputs spike as the plugin does for each input alone."""
    name, count, clocks = plugin.meta().name, len(currents), 300
    equations = plugin.equations()
    assert equations is not None
    result = ExportPipeline().run(name, count, clocks, "layer", formats=["verilog"])
    assert result.success, result.summary()
    words = [round(current * equations.scale("I") * 2**16) for current in currents]
    packed = sum(word << 32 * index for index, word in enumerate(words))
    states = plugin.meta().state_variables
    wires = "".join(f"  wire [{32 * count - 1}:0] {state};\n" for state in states)
    ports = "".join(f", .{state}_out({state})" for state in states)
    bench = f"""module bench;
  reg clk = 0, rst_n = 1;
  wire [{count - 1}:0] spikes;
{wires}  layer dut(.clk(clk), .rst_n(rst_n), .I_t({32 * count}'d{packed}), .spike_out(spikes){ports});
  always #5 clk = ~clk;
  initial begin
    @(negedge clk) rst_n = 0;
    @(negedge clk) rst_n = 1;
    repeat ({clocks}) @(negedge clk) $display("%b %h", spikes, V);
    $finish(0);
  end
endmodule
"""
    lines = [line.split() for line in simulate(tmp_path, bench, result.verilog)]
    assert len(lines) == clocks
    for index, current in enumerate(currents):
        expected, spikes = plugin.simulate(np.full(clocks, current), dt=equations.dt)
        assert [clock for clock, (shown, _) in enumerate(lines) if shown[::-1][index] == "1"] == (
            spikes
        )
        first = int(lines[0][1], 16) >> 32 * index & 0xFFFFFFFF
        voltage = (first - 2**32) / 2**16
        # The factor 0.04 of Izhikevich has an error of up to 2**-17, times 65 squared.
        assert voltage == pytest.approx(expected[0] * equations.scale("V"), abs=0.04)


@pytest.mark.parametrize("name", _BUILTINS)
def test_the_default_pipeline_writes_every_builtin_model(name: str) -> None:
    """A run for the circuit alone succeeds with the default registry and number format."""
    result = ExportPipeline().run(name, formats=["verilog"])
    assert [(stage.stage, stage.success) for stage in result.stages] == [
        ("model_zoo", True),
        ("verilog", True),
    ]
    assert result.success
    assert "// 64 independent neurons;" in result.verilog
    assert result.stages[1].output == result.verilog
    assert result.stages[1].metadata == {
        "n_neurons": 64,
        "bitstream_length": 256,
        "module_name": "sc_exported_network",
        "bit_width": 32,
        "frac_bits": 16,
    }


@pytest.mark.parametrize(
    ("name", "shown"), [("onnx", "ONNX"), ("tvm_relay", "TVM Relay"), ("mlir", "MLIR")]
)
def test_a_format_that_cannot_hold_the_model_refuses_it(name: str, shown: str) -> None:
    """The reason names the model, the format and what is missing; the run is no success."""
    result = ExportPipeline().run("AdEx", 2, formats=["verilog", name])
    refused = result.stages[-1]
    assert (refused.stage, refused.success, result.success) == (name, False, False)
    assert refused.output.startswith(f"AdEx cannot be written as {shown}: a neuron has only a")
    assert "neither the equations of a model nor its reset and its parameters" in refused.output
    assert result.verilog
    assert f"[✗] {name}: AdEx cannot be written" in result.summary()


def test_all_formats_are_asked_for_by_default() -> None:
    """The stages keep one order, and texts that do not exist are empty."""
    result = ExportPipeline().run("LIF", 1)
    assert tuple(stage.stage for stage in result.stages) == ("model_zoo", *FORMATS)
    assert [stage.success for stage in result.stages] == [True, True, False, False, False]
    assert not result.success
    assert (result.onnx_json, result.relay_text, result.mlir_text) == ("", "", "")
    assert f"[✓] verilog: {len(result.verilog)} chars" in result.summary()


def test_the_order_of_the_request_does_not_matter() -> None:
    """A repeated format is written once."""
    result = ExportPipeline().run("LIF", 1, formats=["mlir", "verilog", "mlir"])
    assert [stage.stage for stage in result.stages] == ["model_zoo", "verilog", "mlir"]


@pytest.mark.parametrize("formats", [[], ["vhdl"], ["verilog", "VERILOG"], "verilog"])
def test_an_unknown_format_is_refused(formats: list[str] | str) -> None:
    """A request with a typing error does not end as an empty success."""
    with pytest.raises(ValueError, match="formats must name some of verilog, onnx, tvm_relay"):
        ExportPipeline().run("LIF", formats=formats)


@pytest.mark.parametrize("count", [0, -1, True, 2.0])
def test_a_number_of_neurons_that_is_none_is_refused(count: int) -> None:
    """The smallest layer has one neuron."""
    with pytest.raises(ValueError, match="n_neurons must be a positive integer"):
        ExportPipeline().run("LIF", count)


def test_a_layer_wider_than_a_vector_fails_in_the_circuit() -> None:
    """The largest layer depends on the width of a word."""
    pipeline = ExportPipeline()
    assert pipeline.run("LIF", 2048, formats=["verilog"]).success
    result = pipeline.run("LIF", 2049, formats=["verilog"])
    assert (result.success, result.verilog) == (False, "")
    assert "2049 neurons with ports of 32 bits need a vector of 65568 bits" in result.summary()


def test_an_unknown_model_ends_the_run() -> None:
    """The reason lists the models that exist."""
    result = ExportPipeline().run("Lif")
    assert [(stage.stage, stage.success) for stage in result.stages] == [("model_zoo", False)]
    assert result.stages[0].output == (
        "Neuron 'Lif' not found in registry (AdEx, Hodgkin-Huxley, Izhikevich, LIF)"
    )
    assert (result.success, result.verilog) == (False, "")


def test_an_empty_registry_stays_empty() -> None:
    """It is the choice of the caller and does not turn into the built-in models."""
    result = ExportPipeline(_registry()).run("LIF")
    assert result.stages[0].output == "Neuron 'LIF' not found in registry (none)"


def test_a_model_without_equations_fails_in_the_circuit() -> None:
    """The reason is in the stage and not in the text of the circuit."""
    result = ExportPipeline(_registry(DecayPlugin())).run("Decay", formats=["verilog"])
    assert (result.success, result.verilog) == (False, "")
    assert "plugin 'Decay' states no equations" in result.stages[1].output


def test_a_format_with_too_few_bits_fails_in_the_circuit() -> None:
    """The word width of the pipeline is that of its generator."""
    result = ExportPipeline(bit_width=16, frac_bits=8).run("AdEx", formats=["verilog"])
    assert (result.success, result.verilog) == (False, "")
    assert "AdEx needs at least 12 integer bits and Q8.8 has 8" in result.stages[1].output


@pytest.mark.parametrize("name", ["top; endmodule", "2nd", "module"])
def test_a_name_that_is_no_identifier_fails_in_the_circuit(name: str) -> None:
    """Nothing but a name can get into the text."""
    result = ExportPipeline().run("LIF", 1, module_name=name, formats=["verilog"])
    assert (result.success, result.verilog) == (False, "")
    assert result.stages[1].output.startswith(f"Invalid module name: {name!r}. ")


def test_the_example_of_the_page_writes_the_layer(tmp_path: Path) -> None:
    """The lines of the documentation run as they stand."""
    page = Path(__file__).resolve().parents[2] / "docs" / "api" / "export.md"
    section = page.read_text(encoding="utf-8").split("\n## From a neuron model to the circuit")[1]
    (example,) = re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S)
    with contextlib.chdir(tmp_path):
        exec(compile(example, page.name, "exec"), {})
    layer = (tmp_path / "izhikevich_layer.v").read_text(encoding="utf-8")
    assert "// 8 independent neurons;" in layer
    assert "\nmodule izhikevich_layer (" in layer


class _Broken(LIFPlugin):
    """A plugin of a user with a fault in its metadata."""

    known = False

    def meta(self) -> PluginMeta:
        """Work once, while the plugin is registered."""
        if self.known:
            raise RuntimeError("metadata unavailable")
        self.known = True
        return super().meta()


def test_a_fault_of_a_plugin_becomes_a_failed_stage() -> None:
    """The run ends with the words of the plugin instead of an exception."""
    result = ExportPipeline(_registry(_Broken())).run("LIF")
    assert [(stage.success, stage.output) for stage in result.stages] == [
        (False, "metadata unavailable")
    ]
