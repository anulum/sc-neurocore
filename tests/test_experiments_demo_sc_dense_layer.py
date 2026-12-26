# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration of the dense layer

"""The printed counts and rates are those of the recorded spike trains."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.demo_sc_dense_layer import demo


def test_the_summary_counts_the_spike_trains(capsys: pytest.CaptureFixture[str]) -> None:
    """Every neuron fires, and three seconds turn its count into its rate."""
    trains = demo().get_spike_trains()
    lines = capsys.readouterr().out.splitlines()
    counts = trains.sum(axis=1)
    assert trains.shape == (5, 3000)
    assert counts.min() > 0
    assert lines[0] == "Spike matrix shape: (5, 3000)"
    assert lines[2:7] == [
        f"  Neuron {i}: total_spikes={count}, firing_rate_hz={count / 3:.2f}"
        for i, count in enumerate(counts)
    ]
    assert lines[7] == f"Average firing rate (Hz): {counts.mean() / 3:.2f}"
