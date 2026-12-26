# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron driven by a bitstream

"""The neuron fires at the times that follow from its membrane equation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.experiments.bitstream_drive import demo, run_bitstream_driven_lif

QUIET = {"v_threshold": 1.0, "tau_mem": 20.0, "dt": 1.0, "noise_std": 0.0}


def test_a_full_stream_is_a_constant_current() -> None:
    """The membrane is 2 (1 - 0.95**n) after n steps and passes 1 at the fourteenth."""
    bits, spikes, p_in, p_fire = run_bitstream_driven_lif(0.1, length=100, neuron_params=QUIET)
    assert bits.tolist() == [1] * 100
    assert np.flatnonzero(spikes).tolist() == [13, 27, 41, 55, 69, 83, 97]
    assert (p_in, p_fire) == (1.0, 0.07)


def test_an_empty_stream_has_the_smaller_current() -> None:
    """Zeros give no current by default, and the smaller of the two otherwise."""
    bits, spikes, p_in, p_fire = run_bitstream_driven_lif(0.0, length=50, neuron_params=QUIET)
    assert (bits.sum(), spikes.sum(), p_in, p_fire) == (0, 0, 0.0, 0.0)
    _, spikes, p_in, _ = run_bitstream_driven_lif(
        0.1, x_min=0.1, x_max=0.3, length=30, neuron_params=QUIET
    )
    assert p_in == 0.0
    assert np.flatnonzero(spikes).tolist() == [13, 27]


def test_the_shares_belong_to_the_streams() -> None:
    """The defaults of the neuron are used without parameters."""
    bits, spikes, p_in, p_fire = run_bitstream_driven_lif(0.05, length=4096)
    assert (bits.shape, spikes.shape) == ((4096,), (4096,))
    assert (p_in, p_fire) == (bits.mean(), spikes.mean())
    assert p_in == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(4096))


def test_the_demonstration_fires_at_the_rate_of_the_mean_current(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A constant current of the same mean needs ln(1 - 1 / (20 I)) / ln 0.95 steps."""
    bits, spikes, p_in, p_fire = demo()
    assert p_in == pytest.approx(0.6, abs=4 * math.sqrt(0.24 / 2000))
    steps = math.ceil(math.log(1.0 - 1.0 / (20.0 * 0.1 * p_in)) / math.log(0.95))
    assert spikes.sum() == pytest.approx(2000 / steps, rel=0.1)
    assert capsys.readouterr().out.splitlines() == [
        "Input scalar x_input = 0.06",
        f"Estimated input p_in = {bits.mean():.3f}",
        f"Estimated firing p_fire = {p_fire:.3f}",
        f"Total spikes: {spikes.sum()} / 2000",
    ]
