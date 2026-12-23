# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Noise on the compiled multiplication

"""Depolarising and readout noise move the output of a multiplication by the amount they state."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.quantum.noise_models import HeronR2NoiseModel, HeronR2NoiseParams
from sc_neurocore.quantum.sc_quantum_compiler import compile_sc_multiply


@pytest.mark.parametrize("error", [0.0, 0.0003, 0.3])
def test_a_depolarising_channel_flips_the_output_by_its_error(error: float) -> None:
    """Two of the three Pauli errors flip a measured bit, so the flip probability is 2/3 of the error.

    Parameters
    ----------
    error : float
        Error probability of the channel on each qubit.
    """
    noise = HeronR2NoiseModel(HeronR2NoiseParams(single_qubit_error=error))
    density = compile_sc_multiply(0.6, 0.7).simulate_noisy(noise)
    assert density.shape == (4, 4)
    np.testing.assert_allclose(np.trace(density).real, 1.0, atol=1e-12)
    flip = 2.0 * error / 3.0
    expected = 0.42 * (1.0 - flip) + 0.58 * flip
    np.testing.assert_allclose(density[2, 2].real + density[3, 3].real, expected, atol=1e-12)


def test_sampled_measurements_follow_the_product_and_the_readout_error() -> None:
    """With a readout error of its own for each bit the share of ones moves as computed."""
    params = HeronR2NoiseParams(single_qubit_error=0.0, readout_0to1=0.1, readout_1to0=0.2)
    np.random.seed(7)
    share = compile_sc_multiply(0.6, 0.7).output_probability_noisy(HeronR2NoiseModel(params), 20000)
    assert share == pytest.approx(0.42 * 0.8 + 0.58 * 0.1, abs=0.015)
