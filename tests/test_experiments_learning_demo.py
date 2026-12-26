# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning demonstration

"""Only the weights of active inputs change, and they rise to their limit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.experiments.learning_demo import learning_figure, main, run_learning_experiment


def test_only_the_active_half_learns(capsys: pytest.CaptureFixture[str]) -> None:
    """Pattern B leaves the weights alone that pattern A raised, and the other way round."""
    np.random.seed(2)
    history = run_learning_experiment(epochs=3, length=256)
    assert history.shape == (7, 2, 10)
    first, second = history[:, :, :5], history[:, :, 5:]
    assert np.all(second[:4] == second[0])
    assert np.all(first[3:] == first[3])
    assert first[3].mean() > first[0].mean() + 0.2
    assert second[6].mean() > second[3].mean() + 0.2
    assert history.min() >= 0.0
    assert history.max() <= 1.0
    assert capsys.readouterr().out.splitlines() == [
        f"Pattern {'AB'[epoch > 3]}: mean weights {first[epoch].mean():.3f} (A half), "
        f"{second[epoch].mean():.3f} (B half)"
        for epoch in range(1, 7)
    ]


@pytest.mark.parametrize("neurons", [1, 2])
def test_the_figure_shows_every_weight(neurons: int) -> None:
    """Each neuron has a plot with one line per input."""
    history = np.random.default_rng(1).random((4, neurons, 10))
    axes = learning_figure(history).axes
    assert len(axes) == neurons
    for neuron, plot in enumerate(axes):
        drawn = np.array([line.get_ydata() for line in plot.lines])
        np.testing.assert_array_equal(drawn, history[:, neuron].T)


def test_the_program_saves_the_figure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The option names the image file."""
    main(["--output", str(tmp_path / "weights.png")])
    assert (tmp_path / "weights.png").read_bytes().startswith(b"\x89PNG")
    assert capsys.readouterr().out.endswith(f"Figure written to {tmp_path / 'weights.png'}\n")
