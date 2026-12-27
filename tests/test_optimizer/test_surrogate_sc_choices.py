# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the choices of the surrogate optimiser

"""The optimiser chooses only from the decorrelators and modes it was given."""

from __future__ import annotations

import pytest

from sc_neurocore.optimizer.sc_optimizer import HardwareBudget, LayerProfile
from sc_neurocore.optimizer.surrogate_sc_optimizer import (
    SurrogateSCOptimizer,
    TargetHardwareProfile,
)

_TARGET = TargetHardwareProfile("bench", HardwareBudget(max_luts=500_000, max_power_mw=1e6))
_NETWORK = [LayerProfile(id="in", mac_count=4096), LayerProfile(id="out", mac_count=64)]


def test_without_a_choice_every_decorrelator_and_mode_is_open() -> None:
    """The five decorrelators and three modes of the resource model."""
    optimiser = SurrogateSCOptimizer(_TARGET)
    assert optimiser.decorrelators == ("None", "LFSR", "Sobol", "Halton", "SCC_Decorrelator")
    assert optimiser.modes == ("SC", "Hybrid", "Deterministic")


@pytest.mark.parametrize("decorrelator", ["LFSR", "Sobol", "Halton", "SCC_Decorrelator"])
@pytest.mark.parametrize("mode", ["SC", "Hybrid"])
def test_every_layer_gets_what_is_left_to_choose(decorrelator: str, mode: str) -> None:
    """With one decorrelator and one mode open, each layer has them."""
    optimiser = SurrogateSCOptimizer(_TARGET, decorrelators=[decorrelator], modes=[mode])
    report = optimiser.optimise(_NETWORK)
    assert report is not None
    assert {layer.decorrelator for layer in report.config.values()} == {decorrelator}
    assert {layer.mode for layer in report.config.values()} == {mode}


def test_the_order_of_the_choices_does_not_matter() -> None:
    """The same choices give the same result."""
    one = SurrogateSCOptimizer(_TARGET, decorrelators=["LFSR", "Halton"], modes=["SC", "Hybrid"])
    other = SurrogateSCOptimizer(_TARGET, decorrelators=["Halton", "LFSR"], modes=["Hybrid", "SC"])
    assert one.optimise(_NETWORK) == other.optimise(_NETWORK)


def test_no_choice_and_an_unknown_one_are_refused() -> None:
    """The message names the known entries."""
    with pytest.raises(ValueError, match="decorrelators must be some of"):
        SurrogateSCOptimizer(_TARGET, decorrelators=[])
    with pytest.raises(ValueError, match="Hammersley"):
        SurrogateSCOptimizer(_TARGET, decorrelators=["Hammersley"])
    with pytest.raises(ValueError, match="modes must be some of"):
        SurrogateSCOptimizer(_TARGET, modes=["Analogue"])
