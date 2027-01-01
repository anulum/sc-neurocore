# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR/ONNX → FPGA network compiler
"""Compilation result contracts for NIR-to-FPGA lowering."""

from dataclasses import dataclass, field

from ..ir.scnir_hdl import SCNIRHDLSourceManifestEntry
from ..ir.scnir_schema import SCNIRDocument


@dataclass
class SCNIRExternalInputManifestEntry:
    """Stable flattened input-bus layout entry for one external source."""

    source: str
    offset: int
    width: int

    def as_dict(self) -> dict[str, int | str]:
        """Return deterministic JSON-ready external input metadata."""
        return {
            "source": self.source,
            "offset": self.offset,
            "width": self.width,
        }


@dataclass(frozen=True)
class FoldedResourceMetrics:
    """Architectural resource summary of a folded (time-multiplexed) interconnect.

    Quantifies what the shared-datapath fold buys versus the direct interconnect's
    one-module-instance-per-neuron unrolling: one processing element per distinct
    neuron type is reused across every neuron of that type (a per-type PE pool), with
    per-neuron state held in one memory for each population, at the cost of
    ``cycles_per_tick`` cycles to advance the whole network by one timestep.

    Attributes
    ----------
    neurons : int
        Total neurons sharing the datapath across all folded populations.
    state_vars_per_neuron : int
        Widest per-neuron state-variable count across the folded types (the largest
        state word = ``state_vars_per_neuron`` × data width). Equal to the single type's
        count for a homogeneous network.
    pe_instances : int
        Physical processing elements instantiated: one per distinct neuron type. A
        single population, or several populations all of one type, share one PE.
    shared_multipliers : int
        Multipliers in the shared weighted fan-in, summed over external-source columns
        across all populations and reused across each population's neurons. Spiking
        fan-in (recurrent or inter-population) is spike-gated and uses none.
    state_ram_bits : int
        Total neuron-state storage, in bits, summed over populations
        (each population contributes ``neurons`` × its type's state-var count × data width).
    cycles_per_tick : int
        Clock cycles to advance the whole network by one timestep
        (``neurons`` process cycles + 1 commit cycle).
    direct_neuron_instances : int
        Neuron module instances the direct interconnect would unroll (= ``neurons``);
        the count the fold collapses to ``pe_instances``.
    populations : int, default=1
        Number of folded populations sharing the one sequencer and the global spike bus.
    param_rom_bits : int, default=0
        Total per-neuron parameter-ROM storage, in bits, for heterogeneous populations
        (each contributes ``neurons`` × its count of per-neuron-varying parameters × data
        width). Zero for a network whose populations all have uniform parameters (the PE
        bakes them). The parameter-space analogue of ``state_ram_bits``.
    fan_in_columns : int, default=0
        Source columns of the shared fan-in, summed over all connections. Each has an adder,
        and those of ``shared_multipliers`` a product before it.
    weight_rom_bits : int, default=0
        Total weight storage of the shared fan-in, in bits: one data-width word for each
        source column and destination neuron.
    """

    neurons: int
    state_vars_per_neuron: int
    pe_instances: int
    shared_multipliers: int
    state_ram_bits: int
    cycles_per_tick: int
    direct_neuron_instances: int
    populations: int = 1
    param_rom_bits: int = 0
    fan_in_columns: int = 0
    weight_rom_bits: int = 0

    def as_dict(self) -> dict[str, int]:
        """Return a deterministic plain-``int`` mapping for manifests/JSON."""
        return {
            "neurons": self.neurons,
            "state_vars_per_neuron": self.state_vars_per_neuron,
            "pe_instances": self.pe_instances,
            "shared_multipliers": self.shared_multipliers,
            "state_ram_bits": self.state_ram_bits,
            "cycles_per_tick": self.cycles_per_tick,
            "direct_neuron_instances": self.direct_neuron_instances,
            "populations": self.populations,
            "param_rom_bits": self.param_rom_bits,
            "fan_in_columns": self.fan_in_columns,
            "weight_rom_bits": self.weight_rom_bits,
        }


@dataclass(frozen=True)
class LateConnection:
    """A connection of a loop that brings its values later than in the graph.

    Attributes
    ----------
    src : str
        Population that sends the values.
    dst : str
        Population that reads them.
    extra_steps : int
        Steps by which they are late. A column with a longer delay is less late.
    loop : tuple[str, ...]
        Populations of one loop through the connection, from ``dst`` to ``src``.
    """

    src: str
    dst: str
    extra_steps: int
    loop: tuple[str, ...]

    def __str__(self) -> str:
        """Return a sentence with the connection, its loop and the steps."""
        return (
            f"{self.src} -> {self.dst} is {self.extra_steps} step(s) late, and so is every loop "
            f"through it, as {' -> '.join((*self.loop, self.dst))}"
        )

    def as_dict(self) -> dict[str, object]:
        """Return the connection as JSON values."""
        return {
            "src": self.src,
            "dst": self.dst,
            "extra_steps": self.extra_steps,
            "loop": list(self.loop),
        }


@dataclass(frozen=True)
class CircuitTiming:
    """Steps by which a circuit is behind its input.

    Attributes
    ----------
    aligned : bool, default=False
        Whether the circuit computes the steps of the graph, apart from ``latency_steps``
        and ``late_connections``. Without it every connection between two populations
        takes a step, and its delay comes on top.
    first_steps : dict[str, int], default=field(default_factory=dict)
        Steps of the circuit that pass before each population computes its first one.
    late_connections : tuple[LateConnection, ...], default=()
        Connections that no waiting brings into step, because they close a loop with
        fewer steps of delay than connections.
    reason : str, default=""
        Why a graph with the timing of the simulation was not aligned.
    """

    aligned: bool = False
    first_steps: dict[str, int] = field(default_factory=dict)
    late_connections: tuple[LateConnection, ...] = ()
    reason: str = ""

    @property
    def latency_steps(self) -> int:
        """Steps between an input and the spikes of the same step on ``spike_bus``."""
        return max(self.first_steps.values(), default=0)

    @property
    def departures(self) -> tuple[str, ...]:
        """Sentences on everything but the latency that the graph does not have."""
        if self.aligned:
            return tuple(map(str, self.late_connections))
        return (f"{self}, because {self.reason}",) if self.reason else ()

    def __str__(self) -> str:
        """Return the meaning of the output in one sentence."""
        if self.aligned:
            return (
                f"spike_bus shows a step of the graph {self.latency_steps} step(s) after its input"
            )
        return "every connection between two populations takes a step beside its delay"

    def as_dict(self) -> dict[str, object]:
        """Return the timing as JSON values."""
        return {
            "aligned": self.aligned,
            "latency_steps": self.latency_steps,
            "first_steps": dict(self.first_steps),
            "late_connections": [connection.as_dict() for connection in self.late_connections],
            "reason": self.reason,
        }


@dataclass
class NetworkCompilationResult:
    """All artefacts from a network-level FPGA compilation.

    Attributes
    ----------
    neuron_modules : dict[str, str]
        Mapping from neuron type to Verilog source.
    weight_rom : str
        Weight ROM Verilog source.
    top_module : str
        Top-level interconnect Verilog source.
    module_name : str
        Top-level module name.
    total_neurons : int
        Total neuron count.
    total_synapses : int
        Total synapse count.
    q_format : str
        Q-format label (e.g. ``"Q8.8"``).
    interconnect : str
        ``"direct"``, ``"aer"``, or ``"folded"`` (the time-multiplexed shared datapath).
    folded_metrics : FoldedResourceMetrics | None, default=None
        Architectural fold resource summary when ``interconnect == "folded"``; ``None``
        for the direct/AER paths.
    warnings : list[str], default=field(default_factory=list)
        Quantisation and compilation warnings.
    scnir_document : SCNIRDocument
        SC-aware metadata document consumed by the compilation artefacts.
    scnir_source_modules : dict[str, str]
        Concrete stochastic source HDL modules keyed by Verilog module name.
    scnir_source_manifest : tuple[SCNIRHDLSourceManifestEntry, ...]
        Deterministic manifest mapping SC-NIR streams to source modules.
    scnir_external_inputs : tuple[SCNIRExternalInputManifestEntry, ...]
        Deterministic flattened input-bus layout for external source names.
    scnir_hierarchy_modules : dict[str, str]
        Standalone SC-NIR hierarchy boundary modules keyed by module name.
    timing : CircuitTiming, default=field(default_factory=CircuitTiming)
        Steps between an input and its spikes, and the connections that are late.
    """

    neuron_modules: dict[str, str]
    weight_rom: str
    top_module: str
    module_name: str
    total_neurons: int
    total_synapses: int
    q_format: str
    interconnect: str
    scnir_document: SCNIRDocument
    scnir_source_modules: dict[str, str]
    scnir_source_manifest: tuple[SCNIRHDLSourceManifestEntry, ...]
    scnir_external_inputs: tuple[SCNIRExternalInputManifestEntry, ...]
    scnir_hierarchy_modules: dict[str, str]
    folded_metrics: FoldedResourceMetrics | None = None
    warnings: list[str] = field(default_factory=list)
    timing: CircuitTiming = field(default_factory=CircuitTiming)


# Preserve the historical public import and pickle path after extracting these
# contracts from ``fpga_compiler``.
SCNIRExternalInputManifestEntry.__module__ = "sc_neurocore.nir_bridge.fpga_compiler"
LateConnection.__module__ = "sc_neurocore.nir_bridge.fpga_compiler"
CircuitTiming.__module__ = "sc_neurocore.nir_bridge.fpga_compiler"
FoldedResourceMetrics.__module__ = "sc_neurocore.nir_bridge.fpga_compiler"
NetworkCompilationResult.__module__ = "sc_neurocore.nir_bridge.fpga_compiler"
