# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Focused Rulkov backend contracts

"""Focused cross-backend Rulkov map contracts."""

from sc_neurocore.neurons.models.rulkov_map import RulkovMapNeuron
import numpy as np
import pytest
from .rulkov_map_backends_support import (
    _run,
)


def test_auto_matches_python() -> None:
    """The auto backend matches the Python trace to 1e-9 and its spike count exactly."""
    ref, ref_spikes, _rx, _ry = _run("python")
    got, spikes, _xf, _yf = _run("auto")
    np.testing.assert_allclose(got, ref, atol=1e-9, rtol=0.0)
    assert spikes == ref_spikes


def test_invalid_backend_raises() -> None:
    """An unknown backend name is rejected."""
    with pytest.raises(ValueError, match="backend must be"):
        RulkovMapNeuron().simulate(10, 0.0, backend="cuda")


def test_negative_n_steps_raises() -> None:
    """A negative step count is rejected."""
    with pytest.raises(ValueError, match="n_steps must be between"):
        RulkovMapNeuron().simulate(-1, 0.0)


@pytest.mark.parametrize("n_steps", (True, 2**31))
def test_invalid_step_count_contract_raises(n_steps: int) -> None:
    """A step count outside the contract is rejected."""
    with pytest.raises(ValueError, match="n_steps must"):
        RulkovMapNeuron().simulate(n_steps, 0.0)


def test_non_finite_current_raises() -> None:
    """A non-finite current is rejected."""
    with pytest.raises(ValueError, match="current must be finite"):
        RulkovMapNeuron().simulate(10, np.nan)
