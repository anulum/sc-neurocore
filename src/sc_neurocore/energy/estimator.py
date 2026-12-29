# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pre-silicon energy estimator

"""Estimate FPGA resource usage, power, and energy before synthesis.

Takes an SNN architecture description (layer sizes, neuron types,
connectivity) and an FPGA target, returns estimated LUTs, BRAM,
dynamic power (mW), and energy per inference (nJ) in <1 second.

The look-up tables, flip-flops and multipliers follow from syntheses of the shipped
``sc_dense_matrix_layer`` and of the blocks beside it, see :mod:`sc_neurocore.energy.fpga_costs`.
The API page of the energy estimate gives the error of the fit. The power is a rough model of
the switching look-up tables and no measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fpga_costs import FFS_ENCODER, FFS_LAYER, clock_text, costs_of
from .fpga_models import BRAM_BITS_PER_WEIGHT, TARGETS


@dataclass
class LayerEstimate:
    """Resource estimate for one layer."""

    name: str
    n_inputs: int
    n_neurons: int
    n_synapses: int
    bitstream_length: int
    luts: int
    ffs: int
    bram_bits: int
    dynamic_power_mw: float
    latency_cycles: int
    #: Hardware multipliers; 0 on a device that builds them from look-up tables.
    multipliers: int = 0


@dataclass
class EnergyReport:
    """Complete pre-silicon energy estimate for an SNN on an FPGA target."""

    target: str
    layers: list[LayerEstimate]
    total_luts: int = field(init=False)
    total_ffs: int = field(init=False)
    total_bram_kb: float = field(init=False)
    infra_luts: int = 0
    infra_dynamic_power_mw: float = 0.0
    total_dynamic_power_mw: float = field(init=False)
    total_latency_cycles: int = field(init=False)
    energy_per_inference_nj: float = field(init=False)
    clock_freq_mhz: float = 100.0
    fits_on_target: bool = field(init=False)
    utilization_pct: float = field(init=False)
    infra_ffs: int = 0
    #: Hardware multipliers of the blocks that a design has once, such as the event router.
    infra_multipliers: int = 0
    total_multipliers: int = field(init=False)
    #: Highest clock that a routed layer reached on this family; None where none was routed.
    routed_clock_mhz: float | None = field(init=False)

    def __post_init__(self) -> None:
        """Derive the totals and the fit against the LUTs, multipliers, BRAM and clock of the target.

        ``total_bram_kb`` is in kilobytes (8192 bits); the target's block RAM is compared in
        bits. ``utilization_pct`` is the LUT utilisation. The fit takes the clock of the fastest
        logic of the device: compare ``clock_freq_mhz`` with ``routed_clock_mhz`` too.

        Raises
        ------
        ValueError
            If ``target`` is not a known FPGA target or ``clock_freq_mhz`` is not finite and
            positive.
        """
        target_info = TARGETS.get(self.target)
        if target_info is None:
            raise ValueError(f"Unknown target '{self.target}'. Options: {list(TARGETS)}")
        if not np.isfinite(self.clock_freq_mhz) or self.clock_freq_mhz <= 0.0:
            raise ValueError("clock_freq_mhz must be finite and positive")
        self.total_luts = sum(l.luts for l in self.layers) + self.infra_luts
        self.total_ffs = sum(l.ffs for l in self.layers) + self.infra_ffs
        self.total_multipliers = sum(l.multipliers for l in self.layers) + self.infra_multipliers
        bram_bits = sum(l.bram_bits for l in self.layers)
        self.total_bram_kb = bram_bits / 8192.0
        self.total_dynamic_power_mw = (
            sum(l.dynamic_power_mw for l in self.layers) + self.infra_dynamic_power_mw
        )
        self.total_latency_cycles = sum(l.latency_cycles for l in self.layers)

        latency_s = self.total_latency_cycles / (self.clock_freq_mhz * 1e6)
        self.energy_per_inference_nj = self.total_dynamic_power_mw * latency_s * 1e6

        self.fits_on_target = (
            self.total_luts <= target_info.total_luts
            and self.total_multipliers <= target_info.total_dsp
            and bram_bits <= target_info.total_bram_bits
            and self.clock_freq_mhz <= target_info.max_freq_mhz
        )
        self.utilization_pct = (self.total_luts / target_info.total_luts) * 100
        self.routed_clock_mhz = costs_of(target_info).clock_mhz

    def clock_text(self) -> str:
        """Return the clock of the estimate and, when none reached it, that of the routed layers."""
        return clock_text(self.clock_freq_mhz, self.routed_clock_mhz, "layer")

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"SC-NeuroCore Energy Estimate — {self.target}",
            f"{'=' * 55}",
            "",
        ]
        for layer in self.layers:
            lines.append(
                f"  {layer.name}: {layer.n_inputs}->{layer.n_neurons} "
                f"({layer.n_synapses} syn, L={layer.bitstream_length}) "
                f"-> {layer.luts} LUTs, {layer.dynamic_power_mw:.2f} mW"
            )
        lines.extend(
            [
                "",
                f"  Infrastructure: {self.infra_luts} LUTs",
                "",
                f"  Total LUTs:     {self.total_luts:,}",
                f"  Total FFs:      {self.total_ffs:,}",
                f"  Multipliers:    {self.total_multipliers:,}",
                f"  Total BRAM:     {self.total_bram_kb:.1f} KB",
                f"  Dynamic power:  {self.total_dynamic_power_mw:.2f} mW",
                f"  Latency:        {self.total_latency_cycles:,} cycles",
                f"  Energy/inf:     {self.energy_per_inference_nj:.2f} nJ",
                f"  Clock:          {self.clock_text()}",
                f"  Utilization:    {self.utilization_pct:.1f}%",
                f"  Fits on target: {'YES' if self.fits_on_target else 'NO — ' + self.overrun()}",
            ]
        )
        return "\n".join(lines)

    def overrun(self) -> str:
        """Name the budgets the estimate exceeds on its target; empty when it fits."""
        target_info = TARGETS[self.target]
        reasons = []
        if self.total_luts > target_info.total_luts:
            reasons.append("LUT")
        if self.total_multipliers > target_info.total_dsp:
            reasons.append("multiplier")
        if self.total_bram_kb > target_info.total_bram_kb:
            reasons.append("BRAM")
        if self.clock_freq_mhz > target_info.max_freq_mhz:
            reasons.append("clock")
        return "exceeds the " + " and ".join(reasons) + " budget" if reasons else ""


def estimate(
    layer_sizes: list[tuple[int, int]],
    target: str = "ice40",
    bitstream_length: int = 256,
    neuron_type: str = "lif",
    event_driven: bool = False,
    clock_mhz: float = 100.0,
    include_infra: bool = True,
) -> EnergyReport:
    """Estimate FPGA resources and power for an SNN.

    Parameters
    ----------
    layer_sizes : list[tuple[int, int]]
        Inputs and neurons of each layer.
    target : str, default='ice40'
        FPGA target: 'ice40', 'ecp5', 'artix7', 'zynq'.
    bitstream_length : int, default=256
        SC bitstream length L (affects latency and precision).
    neuron_type : str, default='lif'
        'lif' (clock-driven) or 'event' (event-driven); 'event' is the same as
        ``event_driven=True``.
    event_driven : bool, default=False
        Take the neuron that works on events in place of the clocked one, and add the encoder and
        the router of address events. No shipped layer is built that way.
    clock_mhz : float, default=100.0
        Target clock frequency.
    include_infra : bool, default=True
        Include the register interface, and the encoder and router of address events.

    Returns
    -------
    EnergyReport
        Complete resource and power estimate. Its ``fits_on_target`` requires the LUTs, the
        multipliers, the block RAM and the clock to be within the target's budgets.

    Raises
    ------
    ValueError
        If the target or ``neuron_type`` is unknown, a layer size or ``bitstream_length`` is
        not a positive integer, or ``clock_mhz`` is not finite and positive.
    """
    target_info = TARGETS.get(target)
    if target_info is None:
        raise ValueError(f"Unknown target '{target}'. Options: {list(TARGETS)}")
    if neuron_type not in ("lif", "event"):
        raise ValueError("neuron_type must be 'lif' or 'event'")
    if not np.isfinite(clock_mhz) or clock_mhz <= 0.0:
        raise ValueError("clock_mhz must be finite and positive")
    if (
        isinstance(bitstream_length, bool)
        or not isinstance(bitstream_length, int)
        or bitstream_length < 1
    ):
        raise ValueError("bitstream_length must be a positive integer")
    for n_in, n_out in layer_sizes:
        for size in (n_in, n_out):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("layer sizes must be positive integers")
    event_driven = event_driven or neuron_type == "event"

    costs = costs_of(target_info)
    neuron = costs.event_neuron if event_driven else costs.clocked_neuron
    # The fit holds for the clocked neuron, so another one adds its difference.
    luts_neuron = costs.luts_neuron + neuron.luts - costs.clocked_neuron.luts
    multipliers_neuron = (
        costs.multipliers_neuron + neuron.multipliers - costs.clocked_neuron.multipliers
    )

    layers = []
    for i, (n_in, n_out) in enumerate(layer_sizes):
        n_synapses = n_in * n_out
        total_luts = round(
            costs.luts_layer
            + costs.luts_input * n_in
            + luts_neuron * n_out
            + costs.luts_weight * n_synapses
        )
        ffs = FFS_LAYER + FFS_ENCODER * (n_in + n_synapses) + neuron.ffs * n_out

        # BRAM for weights (if too many for LUT registers)
        bram_bits = 0
        if n_synapses > 1024:
            bram_bits = n_synapses * BRAM_BITS_PER_WEIGHT

        # Latency: L cycles for SC computation + 2 cycles for neuron update
        latency = bitstream_length + 2

        # Dynamic power: C_eff × V² × f × N_gates × activity
        # SC activity ~0.5 (random bitstreams toggle 50%)
        activity = 0.1 if event_driven else 0.5
        c_eff_f = target_info.c_eff_per_lut_ff * 1e-15
        v_sq = target_info.voltage**2
        freq = clock_mhz * 1e6
        power_w = c_eff_f * v_sq * freq * total_luts * activity
        power_mw = power_w * 1e3

        layers.append(
            LayerEstimate(
                name=f"layer_{i}",
                n_inputs=n_in,
                n_neurons=n_out,
                n_synapses=n_synapses,
                bitstream_length=bitstream_length,
                luts=total_luts,
                ffs=ffs,
                bram_bits=bram_bits,
                dynamic_power_mw=power_mw,
                latency_cycles=latency,
                multipliers=multipliers_neuron * n_out,
            )
        )

    # Infrastructure cost, powered at the same activity and clock as the layers
    blocks = [costs.registers] if include_infra else []
    if include_infra and event_driven:
        blocks += [costs.event_encoder, costs.event_router]
    infra_luts = sum(block.luts for block in blocks)
    activity = 0.1 if event_driven else 0.5
    infra_power_mw = (
        target_info.c_eff_per_lut_ff
        * 1e-15
        * target_info.voltage**2
        * clock_mhz
        * 1e6
        * infra_luts
        * activity
        * 1e3
    )

    return EnergyReport(
        target=target,
        layers=layers,
        infra_luts=infra_luts,
        infra_dynamic_power_mw=infra_power_mw,
        clock_freq_mhz=clock_mhz,
        infra_ffs=sum(block.ffs for block in blocks),
        infra_multipliers=sum(block.multipliers for block in blocks),
    )
