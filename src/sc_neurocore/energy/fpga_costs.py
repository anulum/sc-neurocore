# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measured FPGA resources behind the energy estimate

"""Measured FPGA resources of the dense layer, the blocks beside it and folded networks.

The numbers come from two records, ``benchmarks/results/dense_layer_resources.json`` and
``benchmarks/results/folded_network_resources.json``. The tools of the same names in ``tools``
measure them, and their ``--check`` compares the numbers with the records.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from .fpga_models import FPGATarget


@dataclass(frozen=True)
class BlockCost:
    """Resources of one block, synthesised alone for words of 16 bits."""

    luts: int
    ffs: int
    multipliers: int = 0


@dataclass(frozen=True)
class FoldedCosts:
    """Look-up tables of a folded network, fitted over networks of 16-bit words.

    Attributes
    ----------
    network : float
        One processing element, the sequencer and the bus of the spikes.
    multiplied_column : float
        A source column whose value is multiplied by a weight, without the product itself.
    spiking_column : float
        A source column whose spike gates a weight.
    weight : float
        One word of the weights.
    product : int
        One signed product of two 16-bit words; 0 where the device has multipliers for it.
    multiplier_inputs : tuple[int, int] | None
        Widths of the signed words that one multiplier of the device takes; None without any.
    clock_mhz : float | None
        Highest clock that a routed network reached; None where none was routed.
    """

    network: float
    multiplied_column: float
    spiking_column: float
    weight: float
    product: int
    multiplier_inputs: tuple[int, int] | None
    clock_mhz: float | None

    def multipliers(self, width: int) -> int:
        """Return how many multipliers of the device one signed product takes.

        Parameters
        ----------
        width : int
            Bits of both words.

        Returns
        -------
        int
            Multipliers side by side; 0 on a device without any.
        """
        if self.multiplier_inputs is None:
            return 0
        first, second = self.multiplier_inputs
        return ceil(width / first) * ceil(width / second)


@dataclass(frozen=True)
class FamilyCosts:
    """Measured resources in one family of devices.

    Attributes
    ----------
    luts_layer : float
        Look-up tables of a layer whatever its size.
    luts_input : float
        Look-up tables for each input: its bitstream encoder.
    luts_neuron : float
        Look-up tables for each neuron: the clocked neuron and the block that turns its sum into a
        current.
    luts_weight : float
        Look-up tables for each weight: its bitstream encoder, its gate and its share of the sum.
    multipliers_neuron : int
        Hardware multipliers for each neuron.
    clock_mhz : float | None
        Highest clock that a routed layer reached; None where none was routed.
    clocked_neuron : BlockCost
        ``sc_lif_neuron``.
    event_neuron : BlockCost
        ``sc_event_neuron``.
    registers : BlockCost
        ``sc_axil_cfg``, the register interface.
    event_encoder : BlockCost
        ``sc_aer_encoder``.
    event_router : BlockCost
        ``sc_aer_router``.
    """

    luts_layer: float
    luts_input: float
    luts_neuron: float
    luts_weight: float
    multipliers_neuron: int
    clock_mhz: float | None
    clocked_neuron: BlockCost
    event_neuron: BlockCost
    registers: BlockCost
    event_encoder: BlockCost
    event_router: BlockCost


#: Flip-flops of a layer whatever its size: the counter of the run and its two flags.
FFS_LAYER = 34
#: Flip-flops of a bitstream encoder. Every input and every weight has one.
FFS_ENCODER = 17

#: The dense layer and the blocks beside it in each family.
FAMILY_COSTS = {
    "ice40": FamilyCosts(
        luts_layer=104.3,
        luts_input=39.6,
        luts_neuron=1433.9,
        luts_weight=30.1,
        multipliers_neuron=0,
        clock_mhz=35.58,
        clocked_neuron=BlockCost(1396, 49),
        event_neuron=BlockCost(878, 24),
        registers=BlockCost(489, 311),
        event_encoder=BlockCost(521, 152),
        event_router=BlockCost(765, 156),
    ),
    "ecp5": FamilyCosts(
        luts_layer=159.4,
        luts_input=15.6,
        luts_neuron=176.4,
        luts_weight=25.2,
        multipliers_neuron=4,
        clock_mhz=38.17,
        clocked_neuron=BlockCost(229, 49, 2),
        event_neuron=BlockCost(242, 24, 1),
        registers=BlockCost(1131, 311),
        event_encoder=BlockCost(704, 152),
        event_router=BlockCost(1029, 156, 1),
    ),
    "xc7": FamilyCosts(
        luts_layer=46.2,
        luts_input=16.9,
        luts_neuron=100.5,
        luts_weight=15.8,
        multipliers_neuron=4,
        clock_mhz=None,
        clocked_neuron=BlockCost(126, 49, 2),
        event_neuron=BlockCost(82, 24, 1),
        registers=BlockCost(272, 311),
        event_encoder=BlockCost(414, 152),
        event_router=BlockCost(359, 156),
    ),
}


#: Folded networks in each family.
FOLDED_COSTS = {
    "ice40": FoldedCosts(
        network=30.0,
        multiplied_column=6.1,
        spiking_column=31.2,
        weight=2.2,
        product=774,
        multiplier_inputs=None,
        clock_mhz=12.28,
    ),
    "ecp5": FoldedCosts(
        network=586.2,
        multiplied_column=22.7,
        spiking_column=87.4,
        weight=2.6,
        product=0,
        multiplier_inputs=(18, 18),
        clock_mhz=15.77,
    ),
    "xc7": FoldedCosts(
        network=152.6,
        multiplied_column=24.8,
        spiking_column=28.6,
        weight=2.3,
        product=0,
        multiplier_inputs=(25, 18),
        clock_mhz=None,
    ),
}


def _family(target: FPGATarget) -> str:
    """Return the measured family of a target: both Xilinx parts have the same logic."""
    return "xc7" if target.family.startswith("xc7") else target.family


def costs_of(target: FPGATarget) -> FamilyCosts:
    """Return the measured resources for the family of a target.

    Parameters
    ----------
    target : FPGATarget
        The device. An Artix-7 and the programmable logic of a Zynq-7000 are one family.

    Returns
    -------
    FamilyCosts
        The resources.
    """
    return FAMILY_COSTS[_family(target)]


def folded_costs_of(target: FPGATarget) -> FoldedCosts:
    """Return the measured look-up tables of folded networks for the family of a target.

    Parameters
    ----------
    target : FPGATarget
        The device.

    Returns
    -------
    FoldedCosts
        The look-up tables.
    """
    return FOLDED_COSTS[_family(target)]


def clock_text(asked_mhz: float, routed_mhz: float | None, design: str) -> str:
    """Set the clock of an estimate beside the clock that routed designs reached.

    Parameters
    ----------
    asked_mhz : float
        Clock of the estimate.
    routed_mhz : float | None
        Highest clock among the routed designs; None where none was routed.
    design : str
        What was routed, for example ``"layer"``.

    Returns
    -------
    str
        The clock, and what speaks against it.
    """
    text = f"{asked_mhz:.0f} MHz"
    if routed_mhz is not None and asked_mhz > routed_mhz:
        text += f" (no routed {design} reached more than {routed_mhz:.0f} MHz)"
    return text
