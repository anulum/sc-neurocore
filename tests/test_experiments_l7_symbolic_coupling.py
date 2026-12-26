# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Symbolic layer coupling demonstration

"""The indices of the layer set the current, and the current sets the rate."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments import l7_symbolic_coupling
from sc_neurocore.experiments.l7_symbolic_coupling import (
    GLYPH_FEATURE_ORDER,
    GLYPH_WEIGHT_MAP,
    gather_symbolic_features,
    glyph_source,
    run,
)


def test_the_layer_gives_six_reproducible_indices() -> None:
    """The seed fixes the indices, and each lies in the range of its channel."""
    features = gather_symbolic_features(steps=10)
    assert features == gather_symbolic_features(steps=10)
    assert features != gather_symbolic_features(steps=10, seed=43)
    assert len(features) == len(GLYPH_FEATURE_ORDER)
    assert all(0.0 <= value <= 1.0 for value in features)


def test_the_weights_belong_to_their_indices() -> None:
    """One index at a time gives a current in proportion to its own weight."""
    for position, name in enumerate(GLYPH_FEATURE_ORDER):
        features = [0.0] * 6
        features[position] = 1.0
        current = glyph_source(features).full_current_estimate()
        assert current == pytest.approx(0.3 * GLYPH_WEIGHT_MAP[name] / 6.0, abs=0.001)


def test_the_neuron_fires_at_the_rate_of_its_current(capsys: pytest.CaptureFixture[str]) -> None:
    """Integrate the membrane once more here, without noise, over the same current."""
    recorder = run()

    features = gather_symbolic_features()
    membrane, expected = 0.0, 0
    for value in glyph_source(features).current_trace()[:2000]:
        membrane += -membrane / 20.0 + value
        if membrane >= 1.0:
            membrane, expected = 0.0, expected + 1
    spikes = recorder.total_spikes()
    assert expected > 100
    assert spikes == pytest.approx(expected, rel=0.1)
    lines = capsys.readouterr().out.splitlines()
    shown = [f"  {n}: {v:.4f}" for n, v in zip(GLYPH_FEATURE_ORDER, features, strict=True)]
    assert lines[1:7] == shown
    assert lines[-2:] == [f"Total spikes: {spikes}", f"Firing rate (Hz): {spikes / 2:.2f}"]


def test_the_names_of_the_search_and_the_scale_are_still_there() -> None:
    """No index needs a scale, and no folder is searched."""
    with pytest.warns(DeprecationWarning, match="between 0 and 1 already"):
        scale = l7_symbolic_coupling.FEATURE_SCALE_MAP
    assert scale == dict.fromkeys(GLYPH_FEATURE_ORDER, 1.0)
    with pytest.warns(DeprecationWarning, match="does not look for the simulations"):
        assert l7_symbolic_coupling.candidate is l7_symbolic_coupling.holon_sim is None
