# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Adaptive inference demonstration

"""The adaptive rates are those of the loaded weights, for as many bits as they need."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.advanced_demo import adaptive_rates, loaded_layer, run_advanced_demo


def test_the_rates_are_the_means_of_input_and_weight() -> None:
    """Scale the weights and average the products here once more."""
    np.random.seed(3)
    weights = np.random.normal(0.0, 1.0, (4, 6))
    inputs = np.random.random(6)
    scaled = (weights - weights.min()) / (weights.max() - weights.min())
    result = adaptive_rates(loaded_layer(weights), inputs, tolerance=1e-9)
    assert result.bits == 256 * 64
    np.testing.assert_allclose(result.rates, (scaled * inputs).mean(axis=1), atol=0.03)


def test_a_wider_tolerance_takes_fewer_bits() -> None:
    """The first check that can end an inference comes after 17 streams."""
    np.random.seed(4)
    layer = loaded_layer(np.random.normal(0.0, 1.0, (4, 6)))
    inputs = np.full(6, 0.5)
    assert adaptive_rates(layer, inputs, tolerance=1.0).bits == 17 * 64
    assert adaptive_rates(layer, inputs, tolerance=0.001).bits > 17 * 64


def test_the_dashboard_shows_every_inference(capsys: pytest.CaptureFixture[str]) -> None:
    """An empty input settles at once at zero; the others have rates."""
    np.random.seed(5)
    results = run_advanced_demo(steps=4)
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("Bits")] == [
        f"Bits per stream: {result.bits}" for result in results
    ]
    assert [bool(result.rates.any()) for result in results] == [False, True, True, False]
    assert results[0].bits == results[3].bits == 17 * 64
    shown = [line.split("|")[1].strip() for line in lines if line.startswith("#")]
    assert shown == [f"{rate:.3f}" for result in results for rate in result.rates]
