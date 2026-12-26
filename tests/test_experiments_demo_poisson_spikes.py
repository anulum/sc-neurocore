# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Noisy neuron at constant current

"""The rate agrees with the interval that the membrane equation gives."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.demo_poisson_spikes import run_demo


def test_the_rate_is_that_of_the_membrane_equation(capsys: pytest.CaptureFixture[str]) -> None:
    """Without noise the threshold is reached when 1.2 (1 - 0.95 ** n) >= 1."""
    interval = next(n for n in range(1, 100) if 1.2 * (1 - 0.95**n) >= 1)
    spikes = run_demo()
    assert spikes.shape == (2000,)
    assert spikes.sum() == pytest.approx(2000 / interval, rel=0.1)
    assert capsys.readouterr().out == (
        f"Total spikes: {spikes.sum()}, firing rate: {spikes.sum() / 2:.2f} Hz\n"
    )


def test_a_current_far_below_threshold_gives_no_spike(capsys: pytest.CaptureFixture[str]) -> None:
    """At a tenth of the current the membrane settles at 0.12."""
    assert run_demo(steps=500, current=0.006).sum() == 0
    assert "Total spikes: 0, firing rate: 0.00 Hz" in capsys.readouterr().out
