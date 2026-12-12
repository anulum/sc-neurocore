# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio clock and seed discovery

"""Check the launch controls advertised to catalogue clients against actual runs."""

from __future__ import annotations

import pytest

from sc_neurocore.studio.experiment_spec import resolve_model_experiment, run_experiment
from sc_neurocore.studio.model_catalogue import get_model_detail


@pytest.mark.parametrize(
    ("name", "step_ms"), [("HuberBraunNeuron", 0.1), ("StochasticIFNeuron", 1.0)]
)
def test_seeded_launch_from_catalogue(name: str, step_ms: float) -> None:
    """Execute a seeded request with only the clock and controls returned by Studio."""
    detail = get_model_detail(name)
    assert detail is not None
    assert detail["parameter_kinds"]["seed"] == "int"
    assert detail["clock"] == {"unit": "ms", "mode": "adjustable"}
    assert detail["dt"] == step_ms
    request = {"name": detail["name"], "dt": detail["dt"], "duration": 1.0, "seed": 0}
    result = run_experiment(resolve_model_experiment(request))
    assert result["experiment"]["randomness"]["seed"] == 0
    assert result["dt"] == step_ms
    assert result["n_steps"] == len(result["raw"]["states"]["v"]) == int(1 / step_ms)


def test_unknown_model_has_no_launch_controls() -> None:
    """Do not substitute another clock when a project names an unavailable model."""
    assert get_model_detail("AstrocyteModel.v0") is None
