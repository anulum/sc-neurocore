# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Per-spike energy accounting system

"""Energy estimates from spike counts and a fixed cost per operation.

The costs in ``HARDWARE_COSTS`` are constants of this package, not measurements of a device.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
from numbers import Integral


@dataclass
class HardwareCostModel:
    """Cost of each operation on one target, in picojoules.

    Attributes
    ----------
    name : str
        Name that the report carries.
    synop_pj : float, default=23.6
        One synaptic operation.
    membrane_update_pj : float, default=1.0
        One membrane update of one neuron.
    spike_generation_pj : float, default=0.5
        One output spike.
    memory_read_pj : float, default=5.0
        One weight read, charged once per synaptic operation.
    memory_write_pj : float, default=8.0
        One weight write, charged when the number of writes is given.
    routing_pj : float, default=2.0
        Routing of one output spike.
    leakage_pw_per_neuron : float, default=10.0
        Static power of one neuron in picowatts, charged when the length of a step is given.
    """

    name: str
    # Per-operation costs (pJ)
    synop_pj: float = 23.6  # synaptic operation
    membrane_update_pj: float = 1.0  # LIF membrane update
    spike_generation_pj: float = 0.5  # comparator + reset
    memory_read_pj: float = 5.0  # weight read from SRAM
    memory_write_pj: float = 8.0  # weight write (for plasticity)
    routing_pj: float = 2.0  # inter-core spike routing
    # Static
    leakage_pw_per_neuron: float = 10.0  # picoWatts per neuron

    def __post_init__(self) -> None:
        """Refuse a cost that is negative or not finite.

        Raises
        ------
        ValueError
            If a cost is negative or not finite.
        """
        for item in fields(self):
            if item.name == "name":
                continue
            value = getattr(self, item.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{item.name} must be finite and nonnegative")


HARDWARE_COSTS: dict[str, HardwareCostModel] = {
    "loihi2": HardwareCostModel(
        name="loihi2",
        synop_pj=23.6,
        membrane_update_pj=1.2,
        spike_generation_pj=0.5,
        memory_read_pj=4.0,
        routing_pj=3.0,
    ),
    "akida": HardwareCostModel(
        name="akida",
        synop_pj=10.0,
        membrane_update_pj=0.8,
        spike_generation_pj=0.3,
        memory_read_pj=3.0,
        routing_pj=1.0,
    ),
    "fpga_ice40": HardwareCostModel(
        name="fpga_ice40",
        synop_pj=50.0,
        membrane_update_pj=5.0,
        spike_generation_pj=2.0,
        memory_read_pj=10.0,
        routing_pj=0.5,
    ),
    "fpga_artix7": HardwareCostModel(
        name="fpga_artix7",
        synop_pj=30.0,
        membrane_update_pj=3.0,
        spike_generation_pj=1.0,
        memory_read_pj=8.0,
        routing_pj=0.3,
    ),
    "analog_28nm": HardwareCostModel(
        name="analog_28nm",
        synop_pj=1.6,
        membrane_update_pj=0.2,
        spike_generation_pj=0.1,
        memory_read_pj=0.5,
        routing_pj=0.3,
    ),
}


@dataclass
class LayerEnergy:
    """Energy of one layer.

    Attributes
    ----------
    name : str
        Name of the layer.
    synop_energy_pj : float, default=0.0
        Synaptic operations.
    membrane_energy_pj : float, default=0.0
        Membrane updates.
    spike_gen_energy_pj : float, default=0.0
        Generation of the output spikes.
    memory_energy_pj : float, default=0.0
        Weight reads and writes.
    total_pj : float, default=0.0
        Sum of the parts, leakage included.
    n_synops : int, default=0
        Number of synaptic operations.
    n_spikes : int, default=0
        Number of output spikes.
    n_membrane_updates : int, default=0
        Number of membrane updates.
    leakage_energy_pj : float, default=0.0
        Leakage over the run.
    n_weight_writes : int, default=0
        Number of weights that learning wrote.
    """

    name: str
    synop_energy_pj: float = 0.0
    membrane_energy_pj: float = 0.0
    spike_gen_energy_pj: float = 0.0
    memory_energy_pj: float = 0.0
    total_pj: float = 0.0
    n_synops: int = 0
    n_spikes: int = 0
    n_membrane_updates: int = 0
    leakage_energy_pj: float = 0.0
    n_weight_writes: int = 0


@dataclass
class EnergyReport:
    """Energy of a network, layer by layer.

    Attributes
    ----------
    hardware : str
        Name of the cost model.
    layers : list[LayerEnergy], default=field(default_factory=list)
        The layers in the order given.
    total_energy_pj : float, default=0.0
        Layers and routing in picojoules.
    total_energy_nj : float, default=0.0
        The same in nanojoules.
    routing_energy_pj : float, default=0.0
        Routing of all output spikes.
    leakage_energy_pj : float, default=0.0
        Leakage of all layers.
    synops_estimated : bool, default=False
        Whether the synaptic operations were estimated from the output spikes.
    """

    hardware: str
    layers: list[LayerEnergy] = field(default_factory=list)
    total_energy_pj: float = 0.0
    total_energy_nj: float = 0.0
    routing_energy_pj: float = 0.0
    leakage_energy_pj: float = 0.0
    synops_estimated: bool = False

    def summary(self) -> str:
        """Describe the total, each layer and the routing.

        Returns
        -------
        str
            One line for the total, one per layer and one for the routing.
        """
        lines = [
            f"Energy Report [{self.hardware}]: {self.total_energy_nj:.2f} nJ total",
            "",
        ]
        for le in self.layers:
            pct = le.total_pj / max(self.total_energy_pj, 1e-12) * 100
            lines.append(
                f"  {le.name}: {le.total_pj:.1f} pJ ({pct:.0f}%) — "
                f"{le.n_synops} synops, {le.n_spikes} spikes"
            )
        lines.append(f"  Routing: {self.routing_energy_pj:.1f} pJ")
        return "\n".join(lines)

    @property
    def dominant_layer(self) -> str | None:
        """Name of the layer with the highest energy.

        Returns
        -------
        str | None
            The name, or None for a report without layers.
        """
        if not self.layers:
            return None
        return max(self.layers, key=lambda l: l.total_pj).name

    @property
    def energy_per_spike_pj(self) -> float:
        """Total energy divided by the number of output spikes.

        Returns
        -------
        float
            Picojoules per spike, zero when nothing fired.
        """
        total_spikes = sum(l.n_spikes for l in self.layers)
        if total_spikes == 0:
            return 0.0
        return self.total_energy_pj / total_spikes


class EnergyAccountant:
    """Turns spike counts into an energy estimate.

    Parameters
    ----------
    hardware : str | HardwareCostModel, default="loihi2"
        Name of a cost model in ``HARDWARE_COSTS``, or a model of your own.

    Raises
    ------
    ValueError
        If no cost model has that name.
    TypeError
        If the argument is neither a name nor a cost model.
    """

    def __init__(self, hardware: str | HardwareCostModel = "loihi2") -> None:
        if isinstance(hardware, str):
            model = HARDWARE_COSTS.get(hardware)
            if model is None:
                raise ValueError(
                    f"Unknown hardware '{hardware}'. Available: {list(HARDWARE_COSTS.keys())}"
                )
            self.cost_model = model
        elif isinstance(hardware, HardwareCostModel):
            self.cost_model = hardware
        else:
            raise TypeError("hardware must be a name or HardwareCostModel")

    def account(
        self,
        layer_names: list[str],
        layer_sizes: list[tuple[int, int]],
        spike_counts: list[int],
        n_timesteps: int,
        *,
        input_spike_counts: list[int] | None = None,
        weight_writes: list[int] | None = None,
        dt_seconds: float | None = None,
    ) -> EnergyReport:
        """Estimate the energy of each layer and of the network.

        Parameters
        ----------
        layer_names : list[str]
            Name of each layer.
        layer_sizes : list[tuple[int, int]]
            Inputs and neurons of each dense layer.
        spike_counts : list[int]
            Output spikes of each layer.
        n_timesteps : int
            Number of membrane updates of each neuron.
        input_spike_counts : list[int] | None, default=None
            Spikes that enter each layer; each activates one synapse per neuron. Without them the
            synaptic operations are estimated as output spikes times inputs, and the report says so
            in ``synops_estimated``.
        weight_writes : list[int] | None, default=None
            Weights that learning wrote in each layer. Without them nothing is charged for writes.
        dt_seconds : float | None, default=None
            Length of a step in seconds. Leakage is charged only when it is given.

        Returns
        -------
        EnergyReport
            The parts of each layer, the routing per output spike and the total.

        Raises
        ------
        ValueError
            If the lists differ in length, a count or a size is negative or not whole, or the length
            of a step is negative or not finite.
        """
        if len(layer_names) != len(layer_sizes) or len(layer_names) != len(spike_counts):
            raise ValueError("layer names, sizes and spike counts must have equal lengths")
        if input_spike_counts is not None and len(input_spike_counts) != len(layer_names):
            raise ValueError("input spike count length must match layers")
        writes = [0] * len(layer_names) if weight_writes is None else weight_writes
        if len(writes) != len(layer_names):
            raise ValueError("weight write length must match layers")
        steps = _nonnegative_count(n_timesteps, "n_timesteps")
        if dt_seconds is not None and (not math.isfinite(dt_seconds) or dt_seconds < 0):
            raise ValueError("dt_seconds must be finite and nonnegative")
        c = self.cost_model
        c.__post_init__()
        report = EnergyReport(
            hardware=c.name, synops_estimated=input_spike_counts is None and bool(layer_names)
        )
        total_spikes_all = 0
        for index, (name, size, count) in enumerate(
            zip(layer_names, layer_sizes, spike_counts, strict=True)
        ):
            n_in = _nonnegative_count(size[0], "n_inputs")
            n_out = _nonnegative_count(size[1], "n_neurons")
            n_spikes = _nonnegative_count(count, "spike_counts")
            if input_spike_counts is None:
                n_synops = n_spikes * n_in
            else:
                n_pre = _nonnegative_count(input_spike_counts[index], "input_spike_counts")
                n_synops = n_pre * n_out
            n_mem = n_out * steps
            synop_e = n_synops * c.synop_pj
            membrane_e = n_mem * c.membrane_update_pj
            spike_e = n_spikes * c.spike_generation_pj
            n_writes = _nonnegative_count(writes[index], "weight_writes")
            memory_e = n_synops * c.memory_read_pj + n_writes * c.memory_write_pj
            leakage_e = (
                0.0 if dt_seconds is None else c.leakage_pw_per_neuron * n_out * steps * dt_seconds
            )
            total = synop_e + membrane_e + spike_e + memory_e + leakage_e
            report.layers.append(
                LayerEnergy(
                    name=name,
                    synop_energy_pj=synop_e,
                    membrane_energy_pj=membrane_e,
                    spike_gen_energy_pj=spike_e,
                    memory_energy_pj=memory_e,
                    n_weight_writes=n_writes,
                    total_pj=total,
                    n_synops=n_synops,
                    n_spikes=n_spikes,
                    n_membrane_updates=n_mem,
                    leakage_energy_pj=leakage_e,
                )
            )
            total_spikes_all += n_spikes
        report.routing_energy_pj = total_spikes_all * c.routing_pj
        report.leakage_energy_pj = sum(layer.leakage_energy_pj for layer in report.layers)
        report.total_energy_pj = (
            sum(layer.total_pj for layer in report.layers) + report.routing_energy_pj
        )
        report.total_energy_nj = report.total_energy_pj / 1000.0
        return report


def _nonnegative_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)
