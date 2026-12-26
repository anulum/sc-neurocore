# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration of the principal components

"""The projection keeps the largest variances, and the figure is written or shown."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sc_neurocore.experiments.demo_pattern_pca import compute_pca_2d, demo_pca_plot, main


def test_the_components_carry_the_largest_variances() -> None:
    """Compare with the eigenvalues of the covariance matrix."""
    rng = np.random.default_rng(3)
    samples = rng.normal(size=(200, 4)) * [5.0, 0.5, 3.0, 0.1] + [1.0, 2.0, 3.0, 4.0]

    projected, mean, components = compute_pca_2d(samples)

    largest = np.sort(np.linalg.eigvalsh(np.cov(samples.T)))[::-1][:2]
    assert projected.var(axis=0, ddof=1) == pytest.approx(largest)
    assert components @ components.T == pytest.approx(np.eye(2))
    assert mean == pytest.approx(samples.mean(axis=0))
    assert projected == pytest.approx((samples - mean) @ components.T)


def test_the_program_writes_the_figure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The option names the file, and no figure stays open."""
    plt.switch_backend("Agg")
    target = tmp_path / "patterns.png"
    main(["--output", str(target)])
    assert target.read_bytes().startswith(b"\x89PNG\r\n")
    assert capsys.readouterr().out == f"Figure written to {target}\n"
    assert plt.get_fignums() == []


def test_the_first_component_separates_the_patterns() -> None:
    """Without a file the figure goes to the screen, and it is closed again.

    The backend of the test has no screen. Matplotlib says so on a desktop, and
    keeps silent on Linux where the environment names no display.
    """
    plt.switch_backend("Agg")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*is non-interactive", category=UserWarning)
        projected = demo_pca_plot(n_samples=4)
    first, second = projected[:4, 0], projected[4:, 0]
    assert projected.shape == (8, 2)
    assert first.max() < second.min() or second.max() < first.min()
    assert plt.get_fignums() == []
