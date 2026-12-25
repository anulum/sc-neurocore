# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCOnnxExporter contract fixtures

"""Layers of the package that the exporter tests write to files."""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import numpy as np

from sc_neurocore.layers import (
    HardwareAwareSCLayer,
    MemristiveDenseLayer,
    PredictiveCodingSCLayer,
    SCLearningLayer,
    SCRecurrentLayer,
    VectorizedSCLayer,
)


def perf_enabled() -> bool:
    """Return whether wall-clock contract tests were explicitly enabled."""
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def make_layers() -> list[VectorizedSCLayer]:
    """Build the deterministic two-layer export fixture."""
    return [
        VectorizedSCLayer(n_inputs=3, n_neurons=2, length=8, seed=1),
        VectorizedSCLayer(n_inputs=2, n_neurons=1, length=8, seed=2),
    ]


def _sparse() -> VectorizedSCLayer:
    """Return a layer that keeps its weights as a sparse matrix."""
    return VectorizedSCLayer(3, 2, length=16, seed=1, sparse=True, connectivity=0.5)


#: Every kind of layer that a file can describe: how to build one with three inputs and
#: two neurons, its operator, its encoding, and the arrays it computes with.
LAYERS: dict[
    str, tuple[Callable[[], Any], str, str | None, Callable[[Any], dict[str, np.ndarray[Any, Any]]]]
] = {
    "unipolar": (
        lambda: VectorizedSCLayer(3, 2, length=16, seed=1),
        "SC_Dense",
        "unipolar",
        lambda layer: {"weights": layer.weights},
    ),
    "bipolar with a bias": (
        lambda: VectorizedSCLayer(3, 2, length=16, seed=1, sc_mode="bipolar", bias=[0.25, -0.5]),
        "SC_Dense",
        "bipolar",
        lambda layer: {"weights": layer.weights, "bias": np.array([0.25, -0.5])},
    ),
    "sparse": (
        _sparse,
        "SC_Dense",
        "unipolar",
        lambda layer: {"weights": layer.weights_csr.toarray()},
    ),
    "memristive": (
        lambda: MemristiveDenseLayer(3, 2, length=16, seed=1),
        "SC_Dense",
        "unipolar",
        lambda layer: {"weights": layer.weights},
    ),
    "with defects": (
        lambda: HardwareAwareSCLayer(3, 2, length=16),
        "SC_Custom",
        None,
        lambda layer: {"weights": layer.weights},
    ),
    "learning": (
        lambda: SCLearningLayer(3, 2, length=16, base_seed=1),
        "SC_Custom",
        None,
        lambda layer: {"weights": layer.get_weights()},
    ),
    "recurrent": (
        lambda: SCRecurrentLayer(3, 2, length=16, seed=1),
        "SC_Custom",
        None,
        lambda layer: {"weights": layer.W_in, "recurrent_weights": layer.W_rec},
    ),
    "predictive": (
        lambda: PredictiveCodingSCLayer(3, 2, length=16, seed=1),
        "SC_Custom",
        None,
        lambda layer: {"weights": layer.weights},
    ),
}
