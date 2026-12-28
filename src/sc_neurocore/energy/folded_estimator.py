# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Folded-interconnect FPGA resource estimator

"""Pre-synthesis area, latency, and power estimate for the folded interconnect.

The folded (time-multiplexed) interconnect shares one combinational processing element per neuron
*type* across every neuron of that type, holds the state of each population in a memory, and walks
the network one neuron per cycle. Its resources are therefore unlike those of the shipped dense
layer that :mod:`sc_neurocore.energy.estimator` models. This module takes the counts of a
:class:`~sc_neurocore.nir_bridge.fpga_compilation_result.FoldedResourceMetrics` summary and the
costs that were fitted to syntheses of folded networks, see :mod:`sc_neurocore.energy.fpga_costs`.

* **Processing elements** — the first one with the sequencer and the bus of the spikes, as the fit
  gives them. Each further neuron type is charged as one more clocked neuron. The fit comes from
  networks of leaky integrate-and-fire neurons: a type whose equations multiply or divide state
  variables takes more, and more multipliers.
* **Fan-in** — a fixed amount for each source column, which holds the gate or the shift of its
  term and its share of the sum, and one for each word of the weights and of the parameters that
  differ between the neurons.
* **Products** — one signed product for each source column that a multiplier serves, in the
  multipliers of the device or, on a device without any, in look-up tables. The look-up tables of a
  product grow with the square of ``data_width``, the other ones in proportion to it.
* **Flip-flops** — the spike accumulator and the committed bus, one of each per neuron, the
  sequencer, and the word that each state memory reads. A block RAM holds that word itself, so a
  synthesis may need fewer; a device without distributed RAM may build a very small state memory
  from flip-flops and need more.
* **State memory** — ``state_ram_bits``, charged as block RAM.
* **Latency** — ``cycles_per_tick`` cycles to advance the whole network one timestep (one neuron per
  cycle plus the commit cycle), which the clock turns into seconds and, with the dynamic power,
  into energy per tick.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

from .fpga_costs import clock_text, costs_of, folded_costs_of
from .fpga_models import TARGETS


class FoldedMetrics(Protocol):
    """The architectural counts of a folded compile that the estimate reads.

    :class:`~sc_neurocore.nir_bridge.fpga_compilation_result.FoldedResourceMetrics`
    satisfies this protocol structurally. The estimator names only the counts it uses,
    so it imports no compiler or bridge module, not even for type checking.
    """

    @property
    @abstractmethod
    def neurons(self) -> int:
        """Total neurons sharing the datapath across all folded populations."""

    @property
    @abstractmethod
    def state_vars_per_neuron(self) -> int:
        """State variables of a neuron; of the widest type when there are several."""

    @property
    @abstractmethod
    def pe_instances(self) -> int:
        """Physical processing elements instantiated, one per distinct neuron type."""

    @property
    @abstractmethod
    def shared_multipliers(self) -> int:
        """Multipliers in the shared weighted fan-in, summed over source columns."""

    @property
    @abstractmethod
    def state_ram_bits(self) -> int:
        """Total neuron-state storage, in bits."""

    @property
    @abstractmethod
    def cycles_per_tick(self) -> int:
        """Clock cycles to advance the whole network by one timestep."""

    @property
    @abstractmethod
    def populations(self) -> int:
        """Number of folded populations sharing the sequencer and the spike bus."""

    @property
    @abstractmethod
    def param_rom_bits(self) -> int:
        """Total per-neuron parameter-ROM storage, in bits."""

    @property
    @abstractmethod
    def fan_in_columns(self) -> int:
        """Source columns of the shared fan-in, those with a multiplier included."""

    @property
    @abstractmethod
    def weight_rom_bits(self) -> int:
        """Total weight storage of the shared fan-in, in bits."""


@dataclass
class FoldedAreaEstimate:
    """Area, latency, and power estimate for a folded-interconnect network.

    All counts are pre-synthesis estimates from costs that were fitted to other networks. They
    do not replace a synthesis.
    """

    target: str
    pe_luts: int
    multiplier_luts: int
    rom_luts: int
    infra_luts: int
    dsps: int
    bram_bits: int
    latency_cycles: int
    clock_freq_mhz: float
    dynamic_power_mw: float
    # Flip-flop terms (the per-neuron spike-bus double-buffer, the sequencer counters and the
    # words that the state memories read).
    spike_bus_ffs: int = 0
    sequencer_ffs: int = 0
    state_read_ffs: int = 0
    # Computed in __post_init__ from the fields above.
    total_luts: int = field(init=False)
    total_ffs: int = field(init=False)
    total_bram_kb: float = field(init=False)
    energy_per_tick_nj: float = field(init=False)
    fits_on_target: bool = field(init=False)
    lut_utilisation_pct: float = field(init=False)
    #: Highest clock that a routed folded network reached on this family; None where none was routed.
    routed_clock_mhz: float | None = field(init=False)

    def __post_init__(self) -> None:
        """Derive the totals, the energy per tick and the fit against the target budget.

        ``total_bram_kb`` is in kilobytes (8192 bits); the target's block RAM is compared in
        bits. The fit requires the LUTs, DSPs, block RAM and clock to be within the target's
        budgets. It takes the clock of the fastest logic of the device: compare
        ``clock_freq_mhz`` with ``routed_clock_mhz`` too.

        Raises
        ------
        ValueError
            If ``target`` is not a known FPGA target or ``clock_freq_mhz`` is not finite and
            positive.
        """
        target_info = TARGETS.get(self.target)
        if target_info is None:
            raise ValueError(f"Unknown target '{self.target}'. Options: {list(TARGETS)}")
        if not math.isfinite(self.clock_freq_mhz) or self.clock_freq_mhz <= 0.0:
            raise ValueError("clock_freq_mhz must be finite and positive")
        self.total_luts = self.pe_luts + self.multiplier_luts + self.rom_luts + self.infra_luts
        self.total_ffs = self.spike_bus_ffs + self.sequencer_ffs + self.state_read_ffs
        self.total_bram_kb = self.bram_bits / 8192.0

        latency_s = self.latency_cycles / (self.clock_freq_mhz * 1e6)
        self.energy_per_tick_nj = self.dynamic_power_mw * latency_s * 1e6

        self.fits_on_target = (
            self.total_luts <= target_info.total_luts
            and self.dsps <= target_info.total_dsp
            and self.bram_bits <= target_info.total_bram_bits
            and self.clock_freq_mhz <= target_info.max_freq_mhz
        )
        self.lut_utilisation_pct = (self.total_luts / target_info.total_luts) * 100.0
        self.routed_clock_mhz = folded_costs_of(target_info).clock_mhz

    def as_dict(self) -> dict[str, float | int | str | bool | None]:
        """Return a plain mapping of the estimate (for JSON artefacts)."""
        return {
            "target": self.target,
            "total_luts": self.total_luts,
            "pe_luts": self.pe_luts,
            "multiplier_luts": self.multiplier_luts,
            "rom_luts": self.rom_luts,
            "infra_luts": self.infra_luts,
            "total_ffs": self.total_ffs,
            "dsps": self.dsps,
            "total_bram_kb": self.total_bram_kb,
            "latency_cycles": self.latency_cycles,
            "clock_freq_mhz": self.clock_freq_mhz,
            "routed_clock_mhz": self.routed_clock_mhz,
            "dynamic_power_mw": self.dynamic_power_mw,
            "energy_per_tick_nj": self.energy_per_tick_nj,
            "fits_on_target": self.fits_on_target,
            "lut_utilisation_pct": self.lut_utilisation_pct,
        }

    def clock_text(self) -> str:
        """Return the clock of the estimate and, when none reached it, that of the routed networks."""
        return clock_text(self.clock_freq_mhz, self.routed_clock_mhz, "folded network")

    def summary(self) -> str:
        """Human-readable one-block summary."""
        return "\n".join(
            [
                f"Folded area estimate — {self.target}",
                f"  PE pool:        {self.pe_luts} LUTs",
                f"  Multipliers:    {self.multiplier_luts} LUTs, {self.dsps} DSP",
                f"  Fan-in:         {self.rom_luts} LUTs",
                f"  Infrastructure: {self.infra_luts} LUTs",
                f"  Total LUTs:     {self.total_luts:,}",
                f"  Total FFs:      {self.total_ffs:,}",
                f"  State memory:   {self.total_bram_kb:.2f} KB",
                f"  Latency:        {self.latency_cycles:,} cycles/tick",
                f"  Clock:          {self.clock_text()}",
                f"  Dynamic power:  {self.dynamic_power_mw:.2f} mW",
                f"  Energy/tick:    {self.energy_per_tick_nj:.3f} nJ",
                f"  LUT util:       {self.lut_utilisation_pct:.1f}%",
                f"  Fits on target: {'YES' if self.fits_on_target else 'NO — exceeds budget'}",
            ]
        )


def estimate_folded_area(
    metrics: FoldedMetrics,
    *,
    target: str = "ice40",
    data_width: int = 16,
    clock_mhz: float = 100.0,
    event_driven: bool = False,
    include_infra: bool = True,
) -> FoldedAreaEstimate:
    """Estimate folded-interconnect FPGA resources, latency, and power.

    Parameters
    ----------
    metrics : FoldedMetrics
        The architectural summary attached to a folded compile
        (``NetworkCompilationResult.folded_metrics``, a ``FoldedResourceMetrics``).
    target : str, default='ice40'
        FPGA target key in :data:`sc_neurocore.energy.fpga_models.TARGETS`
        (``'ice40'``, ``'ecp5'``, ``'artix7'``, ``'zynq'``).
    data_width : int, default=16
        Bits of a state, a weight and a parameter. The fitted networks have 16.
    clock_mhz : float, default=100.0
        Target clock frequency, used to turn cycles into time and energy.
    event_driven : bool, default=False
        Charge every further processing element as the neuron that works on events, and add the
        encoder and router of address events. The first element belongs to the fitted network.
    include_infra : bool, default=True
        Add the LUTs of the register interface, and of the encoder and router of address events
        when ``event_driven``.

    Returns
    -------
    FoldedAreaEstimate
        The folded area, latency, and power estimate.

    Raises
    ------
    ValueError
        If ``target`` is not a known FPGA target.
    """
    target_info = TARGETS.get(target)
    if target_info is None:
        raise ValueError(f"Unknown target '{target}'. Options: {list(TARGETS)}")

    costs, folded = costs_of(target_info), folded_costs_of(target_info)
    scale = data_width / 16

    # The fitted network holds one processing element; every other one adds a whole neuron.
    neuron = costs.event_neuron if event_driven else costs.clocked_neuron
    pe_luts = round(scale * (folded.network + (metrics.pe_instances - 1) * neuron.luts))

    dsps = metrics.shared_multipliers * folded.multipliers(data_width)
    multiplier_luts = round(metrics.shared_multipliers * folded.product * scale**2)

    # A parameter that differs between the neurons lies in a table like that of a weight.
    words = (metrics.weight_rom_bits + metrics.param_rom_bits) / data_width
    spiking_columns = metrics.fan_in_columns - metrics.shared_multipliers
    rom_luts = round(
        scale
        * (
            folded.multiplied_column * metrics.shared_multipliers
            + folded.spiking_column * spiking_columns
            + folded.weight * words
        )
    )

    # Spike accumulator + committed spike bus: one flip-flop per neuron each.
    spike_bus_ffs = 2 * metrics.neurons
    # (population, neuron) index counters plus the phase, tick_done and primed flags.
    pop_idx_w = max(1, (max(metrics.populations - 1, 1)).bit_length())
    neuron_idx_w = max(1, (max(metrics.neurons - 1, 1)).bit_length())
    sequencer_ffs = pop_idx_w + neuron_idx_w + 3
    state_read_ffs = metrics.populations * metrics.state_vars_per_neuron * data_width

    infra_luts = 0
    if include_infra:
        infra_luts = costs.registers.luts
        if event_driven:
            infra_luts += costs.event_encoder.luts + costs.event_router.luts

    total_luts = pe_luts + multiplier_luts + rom_luts + infra_luts

    # Dynamic power: C_eff × V² × f × N_LUTs × activity (same model as estimate()).
    activity = 0.1 if event_driven else 0.5
    c_eff_f = target_info.c_eff_per_lut_ff * 1e-15
    v_sq = target_info.voltage**2
    freq = clock_mhz * 1e6
    dynamic_power_mw = c_eff_f * v_sq * freq * total_luts * activity * 1e3

    return FoldedAreaEstimate(
        target=target,
        pe_luts=pe_luts,
        multiplier_luts=multiplier_luts,
        rom_luts=rom_luts,
        infra_luts=infra_luts,
        dsps=dsps,
        bram_bits=metrics.state_ram_bits,
        latency_cycles=metrics.cycles_per_tick,
        clock_freq_mhz=clock_mhz,
        dynamic_power_mw=dynamic_power_mw,
        spike_bus_ffs=spike_bus_ffs,
        sequencer_ffs=sequencer_ffs,
        state_read_ffs=state_read_ffs,
    )
