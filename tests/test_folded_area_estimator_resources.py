# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Folded-area compute resource tests

"""Processing-element, product and fan-in terms of the folded area."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sc_neurocore.energy.folded_estimator import estimate_folded_area
from sc_neurocore.energy.fpga_costs import FAMILY_COSTS, FOLDED_COSTS
from sc_neurocore.energy.fpga_models import TARGETS
from tests.folded_area_estimator_support import _DW, _metrics


def test_the_first_element_is_in_the_fit_and_every_further_type_adds_a_neuron() -> None:
    """Three neuron types cost the fitted network and two more clocked neurons."""
    one, three = (
        estimate_folded_area(_metrics(pe_instances=n), target="ice40", data_width=_DW)
        for n in (1, 3)
    )
    assert one.pe_luts == round(FOLDED_COSTS["ice40"].network)
    assert three.pe_luts - one.pe_luts == 2 * FAMILY_COSTS["ice40"].clocked_neuron.luts


def test_event_driven_uses_event_neuron_and_aer_infra() -> None:
    """A further element is the neuron that works on events, and its infrastructure comes in."""
    costs = FAMILY_COSTS["ice40"]
    m = _metrics(pe_instances=3)
    lif = estimate_folded_area(m, target="ice40", data_width=_DW)
    evt = estimate_folded_area(m, target="ice40", data_width=_DW, event_driven=True)
    assert lif.pe_luts - evt.pe_luts == 2 * (costs.clocked_neuron.luts - costs.event_neuron.luts)
    assert evt.infra_luts - lif.infra_luts == costs.event_encoder.luts + costs.event_router.luts
    # Lower switching activity means lower dynamic power for the same look-up tables.
    assert evt.dynamic_power_mw < lif.dynamic_power_mw


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("event_driven", [False, True])
@pytest.mark.parametrize("include_infra", [False, True])
def test_no_part_of_an_estimate_is_below_zero(
    target: str, event_driven: bool, include_infra: bool
) -> None:
    """The smallest network, with spikes or values as its input, costs something on every device."""
    for values, spikes in ((0, 1), (0, 2), (1, 0)):
        metrics = _metrics(
            neurons=1, populations=1, shared_multipliers=values, spiking_columns=spikes
        )
        est = estimate_folded_area(
            metrics, target=target, event_driven=event_driven, include_infra=include_infra
        )
        assert min(est.multiplier_luts, est.infra_luts, est.dsps, est.bram_bits) >= 0
        assert min(est.pe_luts, est.rom_luts, est.total_ffs, est.dynamic_power_mw) > 0
        assert est.total_luts >= est.pe_luts + est.rom_luts


@pytest.mark.parametrize(
    ("target", "width", "each"),
    [
        ("artix7", 16, 1),
        ("artix7", 24, 2),
        ("artix7", 32, 4),
        ("ecp5", 18, 1),
        ("ecp5", 24, 4),
        ("ice40", 16, 0),
    ],
)
def test_wide_products_take_several_multipliers(target: str, width: int, each: int) -> None:
    """A multiplier takes two signed words of 18 bits, on a Xilinx device one of 25."""
    est = estimate_folded_area(_metrics(shared_multipliers=8), target=target, data_width=width)
    assert est.dsps == 8 * each
    assert (est.multiplier_luts > 0) is (each == 0)


def test_a_product_of_look_up_tables_grows_with_the_square_of_the_width() -> None:
    """Without multipliers one product of 16 bits has the measured size."""
    m = _metrics(shared_multipliers=8)
    narrow, wide = (estimate_folded_area(m, target="ice40", data_width=w) for w in (16, 32))
    assert narrow.multiplier_luts == 8 * FOLDED_COSTS["ice40"].product
    assert wide.multiplier_luts == 4 * narrow.multiplier_luts


@pytest.mark.parametrize("target", ["ice40", "ecp5", "artix7"])
def test_a_spiking_network_pays_for_its_fan_in(target: str) -> None:
    """Spiking columns need no product, but their gates, their sum and their weights."""
    without = _metrics(shared_multipliers=0)
    spiking = _metrics(shared_multipliers=0, spiking_columns=64)
    alone, summed = (estimate_folded_area(m, target=target) for m in (without, spiking))
    assert alone.rom_luts == 0
    assert summed.multiplier_luts == summed.dsps == 0
    assert summed.rom_luts > 64 * _DW


def test_parameters_that_differ_between_neurons_lie_in_a_table_like_the_weights() -> None:
    """The same number of stored words costs the same."""
    m = _metrics(neurons=64, shared_multipliers=0)
    parameters = estimate_folded_area(replace(m, param_rom_bits=64 * _DW), target="artix7")
    weights = estimate_folded_area(replace(m, weight_rom_bits=64 * _DW), target="artix7")
    assert parameters.rom_luts == weights.rom_luts > 0
