# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration of the bitstream current

"""The neuron fires, at the rate that its current gives without noise."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.demo_sc_pipeline import demo, pipeline_source


def test_the_neuron_fires_at_the_rate_of_its_current(capsys: pytest.CaptureFixture[str]) -> None:
    """Integrate the membrane once more here, without noise, over the same current."""
    current = pipeline_source().current_trace()[:2000]
    assert current.mean() * 20.0 == pytest.approx(1.3, abs=0.05)
    membrane, expected = 0.0, 0
    for value in current:
        membrane += -membrane / 20.0 + value
        if membrane >= 1.0:
            membrane, expected = 0.0, expected + 1

    recorder = demo()

    spikes = recorder.total_spikes()
    assert expected > 50
    assert spikes == pytest.approx(expected, rel=0.1)
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [f"Total spikes: {spikes}", f"Firing rate (Hz): {spikes / 2:.2f}"]


def test_the_histogram_holds_every_interval(capsys: pytest.CaptureFixture[str]) -> None:
    """One interval lies between each two neighbouring spikes."""
    recorder = demo(steps=1000)
    counts, edges = recorder.isi_histogram(bins=10)
    assert counts.sum() == recorder.total_spikes() - 1
    assert len(edges) == 11
    assert f"ISI histogram counts: {counts}" in capsys.readouterr().out
