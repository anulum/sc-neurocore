# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — End-to-End Export Pipeline

"""One command from a neuron of the model zoo to the circuit of a layer.

The dynamics of the neuron come from the equations of its plugin. The other
formats that can be asked for describe a neuron by a threshold and a leak only,
so they refuse it and say so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sc_neurocore.export.neuron_layer import neuron_layer
from sc_neurocore.export.tvm_lowering import TargetSchedule
from sc_neurocore.hdl_gen._ident import sanitize_ident
from sc_neurocore.model_zoo.model_zoo import NeuronPlugin, PluginRegistry, VerilogGenerator

FORMATS = ("verilog", "onnx", "tvm_relay", "mlir")
_GRAPH_NAMES = {"onnx": "ONNX", "tvm_relay": "TVM Relay", "mlir": "MLIR"}


@dataclass
class PipelineStageResult:
    """Result of one stage of the pipeline.

    Attributes
    ----------
    stage : str
        ``"model_zoo"`` or one of ``FORMATS``.
    success : bool
        Whether the stage produced its text.
    output : Any
        The text, or the reason why there is none.
    metadata : Dict[str, Any], default=field(default_factory=dict)
        What the text was made from.
    """

    stage: str
    success: bool
    output: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Texts of all stages. A stage that failed leaves its text empty.

    Attributes
    ----------
    stages : List[PipelineStageResult], default=field(default_factory=list)
        The lookup of the model and one stage per format that was asked for.
    verilog : str, default=""
        Verilog of the network, or ``""``.
    onnx_json : str, default=""
        Text in the ONNX format, or ``""``.
    relay_text : str, default=""
        Text in the Relay format, or ``""``.
    mlir_text : str, default=""
        Text in the MLIR format, or ``""``.
    """

    stages: List[PipelineStageResult] = field(default_factory=list)
    verilog: str = ""
    onnx_json: str = ""
    relay_text: str = ""
    mlir_text: str = ""

    @property
    def success(self) -> bool:
        """Return whether every stage produced its text."""
        return all(s.success for s in self.stages)

    def summary(self) -> str:
        """Return one line per stage: the length of its text or why it failed."""
        lines = ["Export Pipeline Result"]
        for s in self.stages:
            result = f"[✓] {s.stage}: {len(s.output)} chars"
            lines.append("  " + (result if s.success else f"[✗] {s.stage}: {s.output}"))
        return "\n".join(lines)


class ExportPipeline:
    """Write a layer of equal neurons from a plugin of the model zoo.

    Parameters
    ----------
    registry : Optional[PluginRegistry], default=None
        Plugins that can be exported; the built-in ones by default.
    target : Optional[TargetSchedule], default=None
        Device for TVM Relay. No model reaches that format at present.
    bit_width : int, default=32
        Width of the current and of every state in the circuit.
    frac_bits : int, default=16
        Fraction bits among them. The default Q16.16 holds every built-in model.

    Examples
    --------
    >>> pipeline = ExportPipeline()
    >>> result = pipeline.run("LIF", n_neurons=64, formats=["verilog"])
    >>> result.success
    True
    >>> "module sc_exported_network (" in result.verilog
    True
    """

    def __init__(
        self,
        registry: Optional[PluginRegistry] = None,
        target: Optional[TargetSchedule] = None,
        *,
        bit_width: int = 32,
        frac_bits: int = 16,
    ):
        self.registry = PluginRegistry.with_builtins() if registry is None else registry
        self.target = target
        self.generator = VerilogGenerator(bit_width, frac_bits)

    def run(
        self,
        neuron_name: str,
        n_neurons: int = 64,
        bitstream_length: int = 256,
        module_name: str = "sc_exported_network",
        *,
        formats: Sequence[str] = FORMATS,
    ) -> PipelineResult:
        """Export a layer of ``n_neurons`` independent neurons.

        Parameters
        ----------
        neuron_name : str
            Name of a plugin in the registry.
        n_neurons : int, default=64
            Number of neurons; each has its own word in every port of the layer.
        bitstream_length : int, default=256
            Number of samples that the caller means to run. The circuit runs for
            any number, so this is only recorded in the metadata.
        module_name : str, default="sc_exported_network"
            Name of the layer; its neuron is called ``<module_name>_neuron``.
        formats : Sequence[str], default=FORMATS
            What to write, from ``FORMATS``. A format that cannot hold the model
            fails, and then the whole result is no success.

        Returns
        -------
        PipelineResult
            A failed stage holds the reason, and the other formats are written.

        Raises
        ------
        ValueError
            If a format is unknown, if none is given or if ``n_neurons`` is not
            a positive integer.
        """
        unknown = [name for name in formats if name not in FORMATS]
        if unknown or not formats:
            raise ValueError(f"formats must name some of {', '.join(FORMATS)}; got {formats!r}")
        if type(n_neurons) is not int or n_neurons < 1:
            raise ValueError(f"n_neurons must be a positive integer, got {n_neurons!r}")
        loaded = self._load(neuron_name, n_neurons)
        result = PipelineResult(stages=[loaded])
        if not loaded.success:
            return result
        for name in FORMATS:
            if name not in formats:
                continue
            if name == "verilog":
                stage = self._write_verilog(loaded.metadata["plugin"], n_neurons, module_name)
                stage.metadata["bitstream_length"] = bitstream_length
                result.verilog = stage.output if stage.success else ""
            else:
                stage = PipelineStageResult(name, False, _refusal(neuron_name, name))
            result.stages.append(stage)
        return result

    def _load(self, neuron_name: str, n_neurons: int) -> PipelineStageResult:
        """Look the plugin up; the code of a user may fail in any way."""
        try:
            plugin = self.registry.get(neuron_name)
            if plugin is None:
                known = ", ".join(self.registry.list_plugins()) or "none"
                return PipelineStageResult(
                    "model_zoo", False, f"Neuron '{neuron_name}' not found in registry ({known})"
                )
            meta = plugin.meta()
        except Exception as error:
            return PipelineStageResult("model_zoo", False, str(error))
        states = len(meta.state_variables)
        return PipelineStageResult(
            "model_zoo",
            True,
            f"Loaded {meta.name} ({states}-state ODE, {n_neurons} neurons)",
            {"plugin": plugin},
        )

    def _write_verilog(
        self, plugin: NeuronPlugin, n_neurons: int, module_name: str
    ) -> PipelineStageResult:
        """Compile the neuron and put the layer around it."""
        metadata = {
            "n_neurons": n_neurons,
            "module_name": module_name,
            "bit_width": self.generator.bit_width,
            "frac_bits": self.generator.frac_bits,
        }
        try:
            layer = sanitize_ident(module_name, context="module name")
            neuron = f"{layer}_neuron"
            verilog = neuron_layer(
                self.generator.generate(plugin, module_name=neuron), neuron, layer, n_neurons
            )
        except Exception as error:
            return PipelineStageResult("verilog", False, str(error), metadata)
        return PipelineStageResult("verilog", True, verilog, metadata)


def _refusal(neuron_name: str, name: str) -> str:
    """Say which model cannot be written in which format, and why."""
    return (
        f"{neuron_name} cannot be written as {_GRAPH_NAMES[name]}: a neuron has only a threshold "
        "and a leak in this format, which holds neither the equations of a model nor its reset "
        "and its parameters"
    )
