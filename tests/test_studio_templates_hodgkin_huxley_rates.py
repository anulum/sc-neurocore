# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The rates of the Hodgkin-Huxley template at every voltage

"""Run the Hodgkin-Huxley template of Studio from the voltages where its textbook rates are 0/0."""

from __future__ import annotations

import math
from typing import Any

import pytest

from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment
from sc_neurocore.studio.templates import TEMPLATES
from sc_neurocore.studio.trace_projection import full_state_traces

TEMPLATE = TEMPLATES["hodgkin_huxley"]
RUN_FIELDS = ("equations", "threshold", "params", "init", "dt", "duration", "current")


def _run(**changes: Any) -> dict[str, Any]:
    """Run the template with some of it changed."""
    request = {**{field: TEMPLATE[field] for field in RUN_FIELDS}, **changes}
    return run_experiment(resolve_experiment(request))


@pytest.mark.parametrize("start", [-40.0, -55.0])
def test_the_template_starts_at_every_voltage(start: float) -> None:
    """The rates of m and n have a value where the textbook writes zero over zero."""
    result = _run(init={**TEMPLATE["init"], "v": start})
    traces = full_state_traces(result)
    assert all(math.isfinite(value) for trace in traces.values() for value in trace)
    assert max(traces["v"]) > 0


def test_the_rates_are_those_of_the_textbook() -> None:
    """Away from the two voltages the run is that of the textbook form."""
    textbook = list(TEMPLATE["equations"])
    textbook[1] = (
        "dm/dt = 0.1 * (v + 40) / (1 - exp(-(v + 40) / 10)) * (1 - m) - 4 * exp(-(v + 65) / 18) * m"
    )
    textbook[3] = (
        "dn/dt = 0.01 * (v + 55) / (1 - exp(-(v + 55) / 10)) * (1 - n)"
        " - 0.125 * exp(-(v + 65) / 80) * n"
    )
    assert textbook[1] != TEMPLATE["equations"][1] and textbook[3] != TEMPLATE["equations"][3]
    ours, theirs = _run(), _run(equations=textbook)
    assert ours["spikes"] == theirs["spikes"]
    assert list(full_state_traces(ours)["v"]) == pytest.approx(
        list(full_state_traces(theirs)["v"]), abs=1e-6
    )
