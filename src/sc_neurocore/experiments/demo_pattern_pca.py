# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rate samples in two principal components

"""Project the firing-rate samples of two patterns onto two principal components."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from sc_neurocore.experiments.demo_pattern_classification import PATTERNS, WEIGHTS
from sc_neurocore.experiments.pattern_trials import run_pattern_trials


def compute_pca_2d(
    X: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Project samples onto their two directions of largest variance.

    Parameters
    ----------
    X : NDArray[np.float64]
        One sample per row.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The projected samples, the mean of the samples, and the two directions as
        unit rows.
    """
    mean = X.mean(axis=0)
    centred = X - mean
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    components = directions[:2]
    return centred @ components.T, mean, components


def demo_pca_plot(output: Path | None = None, n_samples: int = 20) -> NDArray[np.float64]:
    """Plot the samples of both patterns in the plane of the two components.

    Parameters
    ----------
    output : Path | None, default=None
        Image file to write. Without it the figure opens in a window.
    n_samples : int, default=20
        Presentations per pattern.

    Returns
    -------
    NDArray[np.float64]
        Projected samples, those of the first pattern first.
    """
    rates = [
        run_pattern_trials(label, pattern, WEIGHTS, n_trials=n_samples)
        for label, pattern in enumerate(PATTERNS)
    ]
    projected, _, _ = compute_pca_2d(np.vstack(rates))

    figure, axes = plt.subplots()
    for label, marker in enumerate("ox"):
        part = projected[label * n_samples : (label + 1) * n_samples]
        axes.scatter(part[:, 0], part[:, 1], marker=marker, label=f"Pattern {label}")
    axes.set_xlabel("First component (Hz)")
    axes.set_ylabel("Second component (Hz)")
    axes.set_title("Firing rates of the layer in two principal components")
    axes.legend()
    axes.grid(True)
    figure.tight_layout()
    if output is None:
        plt.show()
    else:
        figure.savefig(output)
        print(f"Figure written to {output}")
    plt.close(figure)
    return projected


def main(argv: Sequence[str] | None = None) -> None:
    """Read the command line and draw the figure.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Arguments without the program name, or None for those of the process.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="image file to write instead of a window")
    demo_pca_plot(parser.parse_args(argv).output)


if __name__ == "__main__":
    main()
