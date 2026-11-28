# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Check conditional STDP drift scales once with the learning rate."""

from __future__ import annotations
import numpy as np
import pytest
from sc_neurocore.synapses.stochastic_stdp import StochasticSTDPSynapse


def _synapse(rate: float, seed: int) -> StochasticSTDPSynapse:
    return StochasticSTDPSynapse(
        w=0.4,
        w_min=0.0,
        w_max=1.0,
        length=32,
        learning_rate=rate,
        window_size=4,
        ltd_ratio=1.2,
        seed=seed,
    )


@pytest.mark.parametrize("rate", [0.1, 0.2])
@pytest.mark.parametrize("potentiate", [False, True])
def test_expected_drift_is_linear_in_learning_rate(rate: float, potentiate: bool) -> None:
    """Conditional average updates contain one learning-rate factor away from the bounds."""
    changes = []
    for seed in range(512):
        syn = _synapse(rate, seed)
        if potentiate:
            syn.process_step(1, 1)
            before = syn.w
            syn.process_step(0, 1)
        else:
            before = syn.w
            syn.process_step(1, 0)
        changes.append(syn.w - before)
    expected = rate if potentiate else -rate * 1.2
    assert float(np.mean(changes)) == pytest.approx(expected, abs=0.025)


def test_zero_rate_and_saturating_updates_stay_bounded() -> None:
    """Zero learning preserves weight and extreme repeated updates remain in range."""
    syn = _synapse(0.0, 7)
    for pre, post in [(1, 1), (0, 1), (1, 0)]:
        syn.process_step(pre, post)
    assert syn.w == 0.4
    syn = _synapse(1.0, 7)
    syn.process_step(1, 1)
    syn.process_step(0, 1)
    assert syn.w == 1.0
    syn.process_step(1, 0)
    assert syn.w == 0.0
