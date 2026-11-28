# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Per-spike energy accounting system

"""Per-spike, per-synapse, per-timestep energy accounting mapped to hardware.

"This classification cost 4.2 nJ: 3.1 nJ layer 2 synaptic ops,
0.8 nJ layer 1 membrane updates, 0.3 nJ memory access."

A 2025 paper identifies a gap: no energy metric is both Accessible
and High Fidelity. This module fills that gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
from numbers import Integral


@dataclass
class HardwareCostModel:
    """Energy costs for a specific hardware target.

    All values in picojoules (pJ).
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
        """Reject negative or non-finite physical operation and leakage costs."""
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
    """Energy breakdown for one layer."""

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


@dataclass
class EnergyReport:
    """Complete energy accounting report."""

    hardware: str
    layers: list[LayerEnergy] = field(default_factory=list)
    total_energy_pj: float = 0.0
    total_energy_nj: float = 0.0
    routing_energy_pj: float = 0.0
    leakage_energy_pj: float = 0.0
    synops_estimated: bool = False

    def summary(self) -> str:
        """Render per-layer totals and the routing contribution in picojoules."""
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
        """Return the highest-energy layer name, or None for an empty report."""
        if not self.layers:
            return None
        return max(self.layers, key=lambda l: l.total_pj).name

    @property
    def energy_per_spike_pj(self) -> float:
        """Return total energy per output spike, or zero when no spikes occurred."""
        total_spikes = sum(l.n_spikes for l in self.layers)
        if total_spikes == 0:
            return 0.0
        return self.total_energy_pj / total_spikes


class EnergyAccountant:
    """Per-spike energy accounting system.

    Parameters
    ----------
    hardware : str or HardwareCostModel
        Target hardware for cost mapping.
    """

    def __init__(self, hardware: str | HardwareCostModel = "loihi2") -> None:
        """Select a named hardware cost model or an explicitly supplied model."""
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
        dt_seconds: float | None = None,
    ) -> EnergyReport:
        """Compute a layer energy breakdown from nonnegative activity counts.

        Parameters
        ----------
        layer_names : list of str
            Names corresponding one-to-one with layer sizes and output counts.
        layer_sizes : list of (n_inputs, n_neurons)
            Nonnegative integer dimensions for each dense layer.
        spike_counts : list of int
            Output spikes per layer, used for spike generation and routing.
        n_timesteps : int
            Nonnegative number of membrane-update steps.
        input_spike_counts : list of int, optional
            Presynaptic spikes entering each layer. Each activates n_neurons
            synapses. If omitted, retain the historical uniform-rate activity
            estimate output_spikes*n_inputs and mark synops_estimated True;
            exact presynaptic counts cannot be inferred from output spikes.
        dt_seconds : float, optional
            Nonnegative finite seconds per step. When supplied, include
            leakage_pw_per_neuron*n_neurons*n_timesteps*dt_seconds picojoules.
            No implicit time unit or static leakage is added to legacy calls.

        Returns
        -------
        EnergyReport
            Per-layer dynamic/static costs plus output-spike routing. Routing
            retains its historical per-output-spike model, not a topology model.

        Raises
        ------
        ValueError
            If parallel lengths differ or counts, sizes, costs or time are invalid.
        """
        if len(layer_names) != len(layer_sizes) or len(layer_names) != len(spike_counts):
            raise ValueError("layer names, sizes and spike counts must have equal lengths")
        if input_spike_counts is not None and len(input_spike_counts) != len(layer_names):
            raise ValueError("input spike count length must match layers")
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
            read_e = n_synops * c.memory_read_pj
            leakage_e = (
                0.0 if dt_seconds is None else c.leakage_pw_per_neuron * n_out * steps * dt_seconds
            )
            total = synop_e + membrane_e + spike_e + read_e + leakage_e
            report.layers.append(
                LayerEnergy(
                    name=name,
                    synop_energy_pj=synop_e,
                    membrane_energy_pj=membrane_e,
                    spike_gen_energy_pj=spike_e,
                    memory_energy_pj=read_e,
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
