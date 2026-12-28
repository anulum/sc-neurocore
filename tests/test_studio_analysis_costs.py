# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synchronous analysis cost contracts

"""Check the projected cost of Studio analyses and the clock it is charged on."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.neurons.model_catalogue import descriptor_path
from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors
from sc_neurocore.studio.platform.analysis_limits import (
    AnalysisBudgetError,
    evaluate_analysis_cost,
    evaluate_multi_config_cost,
    resolve_request_timestep,
)
from tools.host_limits import time_limit


def test_evaluate_analysis_cost_scales_with_count() -> None:
    """The total work is the per-simulation step count times the number of simulations."""
    cost = evaluate_analysis_cost(simulation_count=4, duration=100.0, dt=0.1)

    assert cost.steps_per_simulation == 1000
    assert cost.simulation_count == 4
    assert cost.total_steps == 4000


def test_evaluate_analysis_cost_rejects_non_positive_count() -> None:
    """A request for no simulations is a budget error."""
    with pytest.raises(AnalysisBudgetError) as excinfo:
        evaluate_analysis_cost(simulation_count=0, duration=100.0, dt=0.1)

    assert excinfo.value.limit == "simulations"


def test_evaluate_multi_config_cost_uses_max_and_sum() -> None:
    """Several configurations report the longest run and the sum of all steps."""
    cost = evaluate_multi_config_cost([(100.0, 0.1), (50.0, 0.5)])

    assert cost.simulation_count == 2
    assert cost.steps_per_simulation == 1000  # max(1000, 100)
    assert cost.total_steps == 1100  # 1000 + 100


def test_evaluate_multi_config_cost_rejects_empty() -> None:
    """A request without any configuration is a budget error."""
    with pytest.raises(AnalysisBudgetError) as excinfo:
        evaluate_multi_config_cost([])

    assert excinfo.value.limit == "simulations"


def test_evaluate_multi_config_cost_propagates_timestep_error() -> None:
    """An invalid step in one configuration is reported as a timestep error."""
    with pytest.raises(AnalysisBudgetError) as excinfo:
        evaluate_multi_config_cost([(100.0, 0.1), (100.0, 0.0)])

    assert excinfo.value.limit == "timestep"


def test_weighted_cost_applies_the_sample_cap_before_work_weight() -> None:
    """Cap the fast run at 100 samples while the slower run keeps all 25."""
    cost = evaluate_multi_config_cost([(100.0, 0.05, 4), (100.0, 4.0, 2)], step_cap=100)

    assert cost.to_public_dict() == {
        "simulation_count": 2,
        "steps_per_simulation": 400,
        "total_steps": 450,
    }


def test_weighted_cost_refuses_a_nonpositive_sample_cap() -> None:
    """Reject an invalid execution cap before reporting affordable work."""
    with pytest.raises(ValueError, match="step cap must be positive"):
        evaluate_multi_config_cost([(25.0, 1.0)], step_cap=0)


#: Resolve the macro step and the cost factors of one model in a real installation.
_MACRO_STEP_AND_COST = """
import json
import sys

from sc_neurocore.neurons.model_identity import unreadable_descriptors
from sc_neurocore.studio import model_run_contract
from sc_neurocore.studio.platform import resolve_model_cost_factors

name = sys.argv[1]
try:
    macro_step = model_run_contract.declared_macro_step(name)
except model_run_contract.ModelInputError as refusal:
    macro_step = refusal.reason
print(json.dumps({
    "origin": model_run_contract.__file__,
    "unreadable": list(unreadable_descriptors()),
    "macro_step": macro_step,
    "factors": resolve_model_cost_factors(name, None).to_public_dict(),
}))
"""


def test_an_unparsable_descriptor_never_decides_the_macro_step(tmp_path: Path) -> None:
    """A model whose descriptor cannot be parsed is charged on the default clock.

    Hodgkin-Huxley's schema declares a 1 ms macro step of 100 sub-steps. Its
    descriptor is a copy in a real installation laid out under the test's
    directory, cut off by an unterminated table header: the identity registry
    keeps the damage to that class, and the macro step its schema declares is
    refused rather than charged.
    """
    name = "HodgkinHuxleyNeuron"
    source, descriptor = installation_with_descriptors(
        tmp_path / "installation",
        name,
        real_files=("neurons/model_identity.py", "studio/model_run_contract.py"),
    )
    descriptor.write_bytes(descriptor.read_bytes() + b"\n[unterminated\n")

    answer = run_in_installation(source, _MACRO_STEP_AND_COST, name)

    assert Path(answer["origin"]) == source / "sc_neurocore" / "studio" / "model_run_contract.py"
    assert answer["unreadable"] == [name]
    assert answer["macro_step"] == "invalid model descriptor"
    assert answer["factors"] == {
        "dt": resolve_request_timestep(None),
        "state_count": 1,
        "substeps": 1,
        "work_per_step": 1,
    }


def test_corrupt_state_metadata_preserves_the_native_analysis_clock(tmp_path: Path) -> None:
    """Charge each declared substep even when the disk-backed state layout is invalid."""
    name = "HodgkinHuxleyNeuron"
    descriptor = descriptor_path(name)
    source_package = descriptor.parents[2]
    package = tmp_path / "legacy-studio" / "src" / "sc_neurocore"
    shutil.copytree(source_package, package, ignore=shutil.ignore_patterns("__pycache__"))
    installed_descriptor = package / descriptor.relative_to(source_package)
    env = {**os.environ, "PYTHONPATH": str(package.parent), "PYTHONDONTWRITEBYTECODE": "1"}
    probe = """
import json
import sys
from pathlib import Path

import sc_neurocore
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings, resolve_model_cost_factors

name = sys.argv[1]
factors = resolve_model_cost_factors(name, None)
settings = StudioRuntimeSettings(
    max_sync_analysis_steps_per_simulation=199,
    job_root_path=str(Path.cwd() / "jobs"),
)
with TestClient(
    create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
) as client:
    before = client.get("/api/cache/stats").json()
    response = client.post("/api/compare", json={
        "config_a": {"name": name, "duration": 2.0},
        "config_b": {"equations": ["dv/dt = I"], "duration": 1.0, "dt": 0.25},
    })
    direct = client.post("/api/models/simulate", json={"name": name, "duration": 2.0})
    after = client.get("/api/cache/stats").json()
print(json.dumps({
    "package": sc_neurocore.__file__,
    "factors": factors.to_public_dict(),
    "status": response.status_code,
    "detail": response.json()["detail"],
    "direct_status": direct.status_code,
    "direct_detail": direct.json()["detail"],
    "cache_before": before,
    "cache_after": after,
}))
"""
    original = installed_descriptor.read_text(encoding="utf-8")
    broken = original.replace("[state.v]\ninit = -65.0", '[state.v]\ninit = "unreadable"')
    assert broken != original

    for state_count, content in ((4, original), (1, broken)):
        installed_descriptor.write_text(content, encoding="utf-8")
        child = subprocess.run(
            [sys.executable, "-c", probe, name],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=time_limit(60),
        )
        assert child.returncode == 0, child.stderr
        actual = json.loads(child.stdout)
        assert Path(actual["package"]).parent == package
        assert actual["factors"] == {
            "dt": 1.0,
            "state_count": state_count,
            "substeps": 100,
            "work_per_step": 100 * state_count,
        }
        assert actual["status"] == 422
        detail = actual["detail"]
        assert (detail["limit"], detail["projected"], detail["allowed"]) == (
            "steps_per_simulation",
            200 * state_count,
            199,
        )
        assert str(tmp_path) not in json.dumps(detail)
        assert actual["direct_status"] == 422
        assert actual["cache_after"]["size"] == actual["cache_before"]["size"] == 0
        if state_count == 4:
            assert actual["direct_detail"]["projected"] == 800
        else:
            assert actual["cache_after"] == actual["cache_before"]
            assert actual["direct_detail"] == {
                "error": "invalid_model_input",
                "model": name,
                "field": "name",
                "reason": "invalid model descriptor",
            }
