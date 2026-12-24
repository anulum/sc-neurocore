# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The models that the autofit tutorial names are those that a fit compares

"""Hold the models that the autofit tutorial names against a real fit and the catalogue."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from sc_neurocore.autofit import fit
from sc_neurocore.neurons.model_registry import MODEL_MODULES

TUTORIAL = Path(__file__).resolve().parents[1] / "docs/tutorials/47_autofit.md"


def _named_models() -> list[str]:
    """Return the models that the tutorial names for a fit without candidates."""
    text = TUTORIAL.read_text(encoding="utf-8")
    paragraph = text.split("Without it, `fit` compares ten models", 1)[1].split("\n\n", 1)[0]
    return re.findall(r"`([A-Za-z0-9]+Neuron)`", paragraph)


def test_the_tutorial_names_the_models_that_a_fit_compares() -> None:
    """A fit without candidates returns exactly the ten models that the tutorial names."""
    current = np.zeros(24)
    current[4:16] = 1.0
    voltage = -65.0 + np.convolve(current, np.exp(-np.arange(24) / 5.0))[:24]

    results = fit(voltage, current, dt=0.5, top_k=100)

    assert len(_named_models()) == 10
    assert sorted(result.model_name for result in results) == _named_models()


def test_every_named_model_is_in_the_catalogue() -> None:
    """Each model that the tutorial names is one that the package releases."""
    assert set(_named_models()) <= MODEL_MODULES.keys()
