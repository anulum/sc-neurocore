# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio event rule tests

"""Count one spike per crossing where equations have no reset, from the template to the replay."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("fastapi")

from sc_neurocore.studio.api.analysis_guards import (
    run_fi_curve_analysis,
    run_frequency_response_analysis,
    run_sensitivity_analysis,
)
from sc_neurocore.studio.api.schemas import (
    FICurveRequest,
    FreqResponseRequest,
    SensitivityRequest,
)
from sc_neurocore.studio.codegen import generate_experiment_script
from sc_neurocore.studio.compiler import cosim_traces, emit_sv_from_equation
from sc_neurocore.studio.event_detection import (
    EventDetectionRefusal,
    read_event_detection,
    stated_detection,
)
from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    resolve_experiment,
    run_experiment,
    validate_analysis_trial,
)
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.platform.compile_process import compile_equation_payload
from sc_neurocore.studio.replay_pack import build_replay_pack, pinned_experiment, replay_pack
from sc_neurocore.studio.templates import TEMPLATES
from sc_neurocore.studio.trace_projection import full_state_traces
from tests.studio_app_support import client as client

if TYPE_CHECKING:
    from starlette.testclient import TestClient

RUN_FIELDS = (
    "equations",
    "threshold",
    "detection",
    "reset",
    "params",
    "init",
    "dt",
    "duration",
    "current",
)
WITHOUT_RESET = {"hodgkin_huxley": 0.0, "fitzhugh_nagumo": 1.0}
WAVE: dict[str, Any] = {
    "equations": ["dv/dt = v - v**3 / 3 - w + I", "dw/dt = 0.08 * (v + 0.7 - 0.8 * w)"],
    "threshold": "v > 1.0",
    "init": {"v": -1.0, "w": -0.5},
    "dt": 0.1,
    "duration": 100.0,
    "current": 0.5,
}
RESETTING: dict[str, Any] = {
    "equations": ["dv/dt = I - v"],
    "threshold": "v > 0.5",
    "reset": "v = 0",
    "current": 1.0,
}


def _template(name: str, **changes: Any) -> dict[str, Any]:
    """Return the run that a template describes, with some of it changed."""
    return {**{field: TEMPLATES[name][field] for field in RUN_FIELDS}, **changes}


def _run(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run one request the way the Studio does."""
    return run_experiment(resolve_experiment(request))


def _crossings(request: Mapping[str, Any], threshold: float) -> int:
    """Count in the complete trace how often the voltage rises above a value."""
    trace = [request["init"]["v"], *full_state_traces(_run(request))["v"]]
    return sum(now > threshold >= before for before, now in zip(trace, trace[1:], strict=False))


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_a_template_states_the_rule_that_fits_its_reset(name: str) -> None:
    """A template without a reset counts crossings, every other one counts by level."""
    template = TEMPLATES[name]
    assert template["detection"] == ("level" if template["reset"] else "crossing")
    assert bool(template["reset"]) == (name not in WITHOUT_RESET)


@pytest.mark.parametrize(("name", "threshold"), WITHOUT_RESET.items())
def test_a_template_without_a_reset_gives_one_spike_per_crossing(
    name: str, threshold: float
) -> None:
    """The number of spikes is that of the trace, and half the time step does not double it."""
    template = _template(name)
    halved = {**template, "dt": template["dt"] / 2}
    counts = [_run(request)["spike_count"] for request in (template, halved)]
    assert counts == [_crossings(request, threshold) for request in (template, halved)]
    assert counts[0] == counts[1] > 1
    by_level = _run({**template, "detection": "level"})["spike_count"]
    assert by_level > 50 * counts[0]


def test_a_request_without_a_rule_keeps_its_meaning_and_its_digests() -> None:
    """Equations stored before there was a choice count by level and stay the same experiment."""
    unstated = resolve_experiment(WAVE)
    level = resolve_experiment({**WAVE, "detection": "level"})
    crossing = resolve_experiment({**WAVE, "detection": "crossing"})
    assert unstated.experiment_sha256 == level.experiment_sha256 != crossing.experiment_sha256
    blocks = [spec.public["equations"] for spec in (unstated, level, crossing)]
    assert [block.get("detection") for block in blocks] == [None, None, "crossing"]
    assert blocks[0]["equation_sha256"] == blocks[1]["equation_sha256"]
    assert blocks[0]["equation_sha256"] != blocks[2]["equation_sha256"]
    assert _run(WAVE)["spike_count"] > 50 * _run({**WAVE, "detection": "crossing"})["spike_count"]


def test_a_state_that_begins_above_its_threshold_does_not_cross_it() -> None:
    """A held state above the threshold is a spike on every step, and no crossing."""
    held = {"equations": ["dv/dt = I"], "threshold": "v > 0", "init": {"v": 1.0}}
    run = {**held, "dt": 0.5, "duration": 2.0}
    assert _run(run)["spike_count"] == 4
    assert _run({**run, "detection": "crossing"})["spike_count"] == 0


@pytest.mark.parametrize("detection", ["level", "crossing"])
def test_a_replay_pack_and_a_script_carry_the_rule(detection: str) -> None:
    """Both repeat the run by the rule it was counted with, and name the rule if it is not level."""
    request = {**WAVE, "detection": detection}
    pack = json.loads(json.dumps(build_replay_pack(request)))
    assert pack["request"].get("detection") == (None if detection == "level" else detection)
    assert replay_pack(pack)["verdict"] == "match"
    sealed, spec = pinned_experiment(request, resolve_experiment(request))
    script = ast.parse(generate_experiment_script(spec, sealed))
    [written] = [
        node.value
        for node in script.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "REQUEST"
    ]
    assert _run(ast.literal_eval(written))["spikes"] == _run(request)["spikes"]


def test_the_analyses_count_by_the_rule_of_their_request() -> None:
    """Rates along a sweep are those of single runs with the same rule."""
    wave = {name: value for name, value in WAVE.items() if name != "current"}
    counted = {**wave, "detection": "crossing"}
    curve = run_fi_curve_analysis(FICurveRequest(**counted, i_min=0.5, i_max=0.6, i_steps=2))
    assert curve["rates"][0] == _run({**WAVE, "detection": "crossing"})["stats"]["rate_hz"]
    by_level = run_fi_curve_analysis(FICurveRequest(**wave, i_min=0.5, i_max=0.6, i_steps=2))
    assert by_level["rates"][0] == _run(WAVE)["stats"]["rate_hz"] > 50 * curve["rates"][0]
    named = {**counted, "equations": [WAVE["equations"][0], "dw/dt = e * (v + 0.7 - 0.8 * w)"]}
    sensitivity = run_sensitivity_analysis(
        SensitivityRequest(**named, params={"e": 0.08}, current=0.5)
    )
    assert sensitivity["base_rate"] == curve["rates"][0]
    response = [
        run_frequency_response_analysis(
            FreqResponseRequest(
                **{**rule, "duration": 400.0}, bias=0.5, freq_min=10.0, freq_max=20.0, n_freqs=3
            )
        )["rates"]
        for rule in (counted, wave)
    ]
    assert all(few < many for few, many in zip(*response, strict=True))


def test_the_compiler_and_the_comparison_follow_the_rule() -> None:
    """The module, its record and the fixed-point run count by the rule of the equations."""
    text = {name: WAVE[name] for name in ("equations", "threshold", "init")}
    unstated = emit_sv_from_equation(**text)
    level = emit_sv_from_equation(**text, detection="level")
    crossing = emit_sv_from_equation(**text, detection="crossing")
    assert unstated == level
    assert crossing["verilog"] != level["verilog"]
    records = [
        result["compile_traceability"]["source_payload"].get("detection")
        for result in (level, crossing)
    ]
    assert records == [None, "crossing"]
    request, verilog = compile_equation_payload(
        {**text, "detection": "crossing", "module_name": "sc_ode_neuron"}
    )
    assert (request.detection, verilog) == ("crossing", crossing["verilog"])
    compared = cosim_traces(**WAVE, q_format="Q16.16", detection="crossing")
    runs = ("float_result", "fixed_result", "parameter_quantisation_result")
    assert {compared[run]["spike_count"] for run in runs} == {
        _run({**WAVE, "detection": "crossing"})["spike_count"]
    }


def test_crossings_are_refused_beside_a_reset() -> None:
    """The rule would have no effect there, so nothing runs as if it had one."""
    request = {**RESETTING, "detection": "crossing"}
    for resolve in (resolve_experiment, build_replay_pack, validate_analysis_trial):
        with pytest.raises(ExperimentRejected, match="equations without a reset") as refusal:
            resolve(request)
        assert refusal.value.field == "detection"
    text = {name: request[name] for name in ("equations", "threshold", "reset")}
    with pytest.raises(EventDetectionRefusal, match="remove the reset"):
        emit_sv_from_equation(**text, detection="crossing")
    with pytest.raises(EventDetectionRefusal, match="remove the reset"):
        compile_equation_payload({**text, "detection": "crossing"})
    with pytest.raises(ModelInputError, match="remove the reset") as compared:
        cosim_traces(**text, detection="crossing")
    assert compared.value.field == "detection"


def test_an_unknown_rule_and_an_unreadable_reset_are_named() -> None:
    """Neither falls back to counting by level."""
    with pytest.raises(EventDetectionRefusal, match="'edge' is no event rule"):
        read_event_detection("edge", None)
    with pytest.raises(ExperimentRejected, match="'edge' is no event rule") as unknown:
        resolve_experiment({**WAVE, "detection": "edge"})
    assert unknown.value.field == "detection"
    with pytest.raises(ExperimentRejected) as unreadable:
        resolve_experiment({**WAVE, "detection": "crossing", "reset": "v"})
    assert unreadable.value.field == "reset"
    with pytest.raises(ModelInputError) as compared:
        cosim_traces(**{**WAVE, "reset": "v"}, detection="crossing")
    assert compared.value.field == "equations"
    assert stated_detection(read_event_detection(None, "v = 0")) == {}


@pytest.mark.parametrize("name", list(WITHOUT_RESET))
def test_the_service_offers_and_runs_the_rule(client: TestClient, name: str) -> None:
    """A template read over HTTP and sent back unchanged runs with its own rule."""
    template = client.get(f"/api/templates/{name}").json()
    request = {field: template[field] for field in RUN_FIELDS}
    answer = client.post("/api/simulate", json=request)
    assert answer.status_code == 200
    assert answer.json()["spike_count"] == _run(_template(name))["spike_count"]
    refused = client.post("/api/simulate", json={**request, "detection": "edge"})
    assert refused.status_code == 422
