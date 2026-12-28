# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio code export executes the experiment it came from

"""Exported code is judged by running it, never by reading it.

Every case here runs the generated script in a separate interpreter, outside
the checkout and without ``PYTHONPATH``, and compares its output with the run
the export came from. The first cases are the ones an early export got wrong: a
model whose step takes ``drive``, a nondefault time step, a non-constant drive
protocol, and a seeded stochastic trial. The route's own answer is executed
unchanged for every way in which a request can leave its seed or trial open.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.codegen import (
    generate_experiment_script,
    generate_oneliner,
    generate_replay_script,
)
from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment
from sc_neurocore.studio.replay_pack import (
    build_replay_pack,
    pinned_experiment,
    pinned_request,
)
from tests.studio_endpoints_support import client as client
from tools.host_limits import time_limit

STEP_SIGNATURE = {
    "name": "SCLapicqueLIFNeuron",
    "dt": 0.25,
    "duration": 60.0,
    "current": 1.5,
    "protocol": "ramp",
}
# AdEx steps once per dt, so a dt it does not default to (0.1 ms) is a
# different experiment. Hodgkin-Huxley was the vehicle until the Studio learned
# that its step is a fixed 1 ms macro step, timed by its profile only at the
# 0.01 ms sub-step it declares.
NONDEFAULT_DT = {
    "name": "AdExNeuron",
    "dt": 0.05,
    "duration": 50.0,
    "current": 1000.0,
    "protocol": "constant",
}
NONCONSTANT_PROTOCOL = {
    "name": "HodgkinHuxleyNeuron",
    "dt": 0.01,
    "duration": 50.0,
    "current": 10.0,
    "protocol": "step",
}
MULTI_STATE = {
    "name": "HindmarshRoseNeuron",
    "dt": 0.05,
    "duration": 200.0,
    "current": 2.0,
    "protocol": "constant",
}
SEEDED_STOCHASTIC = {
    "equations": ["dv/dt = (-(v) + I)/tau + 0.4*xi"],
    "threshold": "v > 1",
    "reset": "v = 0",
    "params": {"tau": 10.0},
    "init": {"v": 0.0},
    "dt": 0.1,
    "duration": 100.0,
    "current": 1.2,
    "seed": 4242,
}

CASES = {
    "step-signature": STEP_SIGNATURE,
    "nondefault-dt": NONDEFAULT_DT,
    "nonconstant-protocol": NONCONSTANT_PROTOCOL,
    "multi-state": MULTI_STATE,
    "seeded-stochastic": SEEDED_STOCHASTIC,
}

QUIET = {
    "equations": ["dv/dt = (-(v) + I)/tau"],
    "threshold": "v > 1",
    "reset": "v = 0",
    "params": {"tau": 10.0},
    "init": {"v": 0.0},
    "dt": 0.1,
    "duration": 100.0,
    "current": 1.2,
}
NOISY = {key: value for key, value in SEEDED_STOCHASTIC.items() if key != "seed"}
POISSON = {"name": "PoissonNeuron", "duration": 200.0, "current": 1.0}

#: Requests whose pinned form records another trial or another source of its seed.
OPEN_REQUESTS = {
    "equations-fresh": {"mode": "ode", **QUIET, "trial": "fresh"},
    "noise-default-seed": {"mode": "ode", **NOISY},
    "noise-fresh": {"mode": "ode", **NOISY, "trial": "fresh"},
    "model-fresh": {"mode": "model", **NONDEFAULT_DT, "trial": "fresh"},
    "model-default-seed": {"mode": "model", **POISSON},
    "model-fresh-seed": {"mode": "model", **POISSON, "trial": "fresh"},
    "model-seed-parameter": {"mode": "model", **POISSON, "params": {"seed": 77}},
}


def _clean_environment() -> dict[str, str]:
    """Remove explicit PYTHONPATH; installed editable-package hooks remain active."""
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def _execute(
    script: str, tmp_path: Path, name: str = "export.py"
) -> subprocess.CompletedProcess[str]:
    """Run an exported script as a file of its own, outside the checkout."""
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=_clean_environment(),
        timeout=time_limit(900),
        check=False,
    )


def _export(request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the script of a request and the run that it has to repeat."""
    spec = resolve_experiment(request)
    return generate_experiment_script(spec, pinned_request(request, spec)), run_experiment(spec)


class TestExportedScriptsRun:
    """A script repeats the run it was exported from."""

    @pytest.mark.parametrize(
        "experiment_request",
        [
            {**NONDEFAULT_DT, "current": True, "duration": 1.0},
            {
                "equations": ["dv/dt = -v + I"],
                "init": {"v": False},
                "duration": 1.0,
                "dt": 0.1,
                "current": 1.0,
            },
        ],
        ids=["model-boolean-drive", "ode-boolean-initial-state"],
    )
    @pytest.mark.parametrize("form", ["script", "oneliner"])
    def test_python_api_accepted_values_remain_executable(
        self, experiment_request: dict[str, Any], form: str, tmp_path: Path
    ) -> None:
        """Both public exports execute boolean values admitted by the real runner."""
        spec = resolve_experiment(experiment_request)
        reference = run_experiment(spec)
        sealed = pinned_request(experiment_request, spec)
        generator = generate_experiment_script if form == "script" else generate_oneliner
        completed = _execute(generator(spec, sealed), tmp_path)
        assert completed.returncode == 0, completed.stderr
        assert (
            f"{reference['spike_count']} spikes in {reference['n_steps']} steps" in completed.stdout
        )
        if form == "script":
            assert str(reference["final_state"]) in completed.stdout

    @pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
    def test_the_exported_script_reproduces_the_run_it_came_from(
        self, case: str, tmp_path: Path
    ) -> None:
        """Events, step count, time step and final state are those of the run."""
        script, reference = _export(CASES[case])

        completed = _execute(script, tmp_path)

        assert completed.returncode == 0, completed.stderr
        expected = (
            f"{reference['spike_count']} spikes in {reference['n_steps']} steps "
            f"of {reference['dt']} ms"
        )
        assert expected in completed.stdout
        assert str(reference["final_state"]) in completed.stdout

    def test_the_export_honours_the_requested_timestep(self, tmp_path: Path) -> None:
        """The script integrates at the requested step and not at the model's default."""
        # The model's own default is 0.1 ms; the request asks for 0.05 ms.
        # An export that dropped dt ran twice the model time and still printed
        # a plausible spike count.
        script, reference = _export(NONDEFAULT_DT)
        assert reference["dt"] == 0.05
        assert reference["n_steps"] == 1000

        completed = _execute(script, tmp_path)

        assert "steps of 0.05 ms" in completed.stdout
        assert f"in {reference['n_steps']} steps" in completed.stdout

    def test_the_export_carries_the_drive_protocol(self, tmp_path: Path) -> None:
        """A stepped drive stays stepped in the script."""
        stepped_script, stepped = _export(NONCONSTANT_PROTOCOL)
        constant = run_experiment(
            resolve_experiment({**NONCONSTANT_PROTOCOL, "protocol": "constant"})
        )
        # The two experiments genuinely differ, so an export that silently
        # ran the constant one would be caught here.
        assert stepped["spike_count"] != constant["spike_count"]

        completed = _execute(stepped_script, tmp_path)

        assert f"{stepped['spike_count']} spikes" in completed.stdout
        assert f"{constant['spike_count']} spikes" not in completed.stdout

    def test_the_export_records_every_state_of_a_multi_state_model(self, tmp_path: Path) -> None:
        """The script prints the final value of every state variable."""
        script, reference = _export(MULTI_STATE)
        assert set(reference["final_state"]) >= {"x", "y", "z"}

        completed = _execute(script, tmp_path)

        assert completed.returncode == 0, completed.stderr
        for name, value in reference["final_state"].items():
            assert f"{name!r}: {value!r}" in completed.stdout

    def test_a_seeded_stochastic_export_replays_the_same_trial(self, tmp_path: Path) -> None:
        """Two runs of a script with a given seed print the same trial."""
        script, reference = _export(SEEDED_STOCHASTIC)
        assert reference["spike_count"] > 0

        first = _execute(script, tmp_path, "first.py")
        second = _execute(script, tmp_path, "second.py")

        assert first.stdout == second.stdout
        assert f"{reference['spike_count']} spikes" in first.stdout

    @pytest.mark.parametrize("case", list(OPEN_REQUESTS))
    def test_the_answer_of_the_route_runs_unchanged(
        self, client: TestClient, case: str, tmp_path: Path
    ) -> None:
        """The script of an open request accepts itself and repeats the trial it pins."""
        answer = client.post("/api/codegen", json=OPEN_REQUESTS[case])
        assert answer.status_code == 200, answer.text
        exported = answer.json()
        spec = resolve_experiment(exported["request"])
        reference = run_experiment(spec)
        assert exported["experiment_sha256"] == spec.experiment_sha256

        completed = _execute(exported["script"], tmp_path)

        assert completed.returncode == 0, completed.stderr
        assert (
            f"{reference['spike_count']} spikes in {reference['n_steps']} steps" in completed.stdout
        )
        assert str(reference["final_state"]) in completed.stdout

    def test_a_drawn_seed_is_exported_as_the_seed_of_its_trial(self) -> None:
        """The pinned experiment runs the trial that the open request drew."""
        request = {**NOISY, "trial": "fresh"}
        asked = resolve_experiment(request)
        sealed, spec = pinned_experiment(request, asked)

        assert sealed["seed"] == asked.public["randomness"]["seed"]
        assert spec.public["randomness"]["seed_source"] == "request"
        assert spec.experiment_sha256 != asked.experiment_sha256
        drawn, pinned = run_experiment(asked), run_experiment(spec)
        assert drawn["spikes"] == pinned["spikes"]
        assert drawn["final_state"] == pinned["final_state"]


class TestExportRefusesToLieAboutDrift:
    """A script never reports another experiment under the exported digest."""

    def test_no_script_is_written_for_a_request_of_another_experiment(self) -> None:
        """A specification that kept its open trial does not get a script that refuses itself."""
        request = {**NOISY, "trial": "fresh"}
        asked = resolve_experiment(request)
        with pytest.raises(ValueError, match="take both from .*pinned_experiment"):
            generate_experiment_script(asked, pinned_request(request, asked))

    def test_another_seed_stops_the_script_of_a_fresh_trial(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """An edited seed is another trial, which the digest check refuses."""
        exported = client.post("/api/codegen", json=OPEN_REQUESTS["noise-fresh"]).json()
        seed = exported["request"]["seed"]
        edited = exported["script"].replace(f"'seed': {seed}", f"'seed': {seed + 1}")
        assert edited != exported["script"]

        completed = _execute(edited, tmp_path)

        assert completed.returncode != 0
        assert "resolves a different experiment" in completed.stderr
        assert "spikes in" not in completed.stdout

    def test_a_changed_experiment_stops_the_script_instead_of_reporting_a_result(
        self, tmp_path: Path
    ) -> None:
        """An edited time step is refused before anything is reported."""
        script, _ = _export(NONDEFAULT_DT)
        # A user edits the request but not the digest: the script must refuse
        # rather than print numbers under the exported experiment's name.
        edited = script.replace("'dt': 0.05", "'dt': 0.02")
        assert edited != script

        completed = _execute(edited, tmp_path)

        assert completed.returncode != 0
        assert "resolves a different experiment" in completed.stderr
        assert "spikes in" not in completed.stdout

    def test_an_unresolvable_request_fails_loudly(self, tmp_path: Path) -> None:
        """A model that is not installed ends the script with an error."""
        script, _ = _export(NONDEFAULT_DT)
        edited = script.replace("'AdExNeuron'", "'NoSuchNeuronExistsHere'")
        assert edited != script

        completed = _execute(edited, tmp_path)

        assert completed.returncode != 0
        assert "spikes in" not in completed.stdout


class TestOnelinerAndReplayScript:
    """The line for a notebook and the script that checks a saved pack."""

    @pytest.mark.parametrize("filename", ["--pack.json", 'pack"""quoted.json'])
    def test_replay_filename_is_data_not_script_or_cli_syntax(
        self, filename: str, tmp_path: Path
    ) -> None:
        """Option-like and quote-bearing filenames remain literal replay input paths."""
        pack = build_replay_pack(STEP_SIGNATURE)
        (tmp_path / filename).write_text(json.dumps(pack), encoding="utf-8")
        completed = _execute(generate_replay_script(filename), tmp_path, "replay.py")
        assert completed.returncode == 0, completed.stderr
        assert "verdict: match" in completed.stdout

    @pytest.mark.parametrize("mode", ["missing", "json", "schema", "revision", "backend"])
    def test_replay_script_preserves_cli_refusal_exit_code(self, mode: str, tmp_path: Path) -> None:
        """Generated replay scripts preserve CLI exit2 for admission and file refusals."""
        pack = build_replay_pack(STEP_SIGNATURE)
        path = tmp_path / "replay_pack.json"
        if mode == "json":
            path.write_text("not json", encoding="utf-8")
        elif mode != "missing":
            if mode == "schema":
                pack["schema_version"] = "unsupported"
            elif mode == "revision":
                pack["request"]["dt"] = 0.1
            elif mode == "backend":
                pack["request"]["backend"] = "rust"
            path.write_text(json.dumps(pack), encoding="utf-8")
        completed = _execute(generate_replay_script(), tmp_path, "replay.py")
        assert completed.returncode == 2, completed.stderr
        assert completed.stdout == ""
        assert json.loads(completed.stderr)["error"] == "replay_refused"
        assert "Traceback" not in completed.stderr

    def test_the_oneliner_runs_the_same_experiment(self, tmp_path: Path) -> None:
        """The line prints the spikes and the steps of the run."""
        spec = resolve_experiment(STEP_SIGNATURE)
        reference = run_experiment(spec)
        oneliner = generate_oneliner(spec, pinned_request(STEP_SIGNATURE, spec))

        completed = subprocess.run(
            [sys.executable, "-c", oneliner],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=_clean_environment(),
            timeout=time_limit(900),
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert (
            f"{reference['spike_count']} spikes in {reference['n_steps']} steps" in completed.stdout
        )

    def test_the_replay_script_verifies_a_saved_pack(self, tmp_path: Path) -> None:
        """An untouched pack is reproduced with exit status 0."""
        pack = build_replay_pack(STEP_SIGNATURE)
        (tmp_path / "replay_pack.json").write_text(json.dumps(pack), encoding="utf-8")

        completed = _execute(generate_replay_script(), tmp_path, "replay.py")

        assert completed.returncode == 0, completed.stderr
        assert "verdict: match" in completed.stdout

    def test_the_replay_script_reports_a_mismatch_without_pretending(self, tmp_path: Path) -> None:
        """A changed expectation is named and ends with exit status 1."""
        pack = build_replay_pack(STEP_SIGNATURE)
        pack["expectation"]["drive_sha256"] = "0" * 64
        (tmp_path / "replay_pack.json").write_text(json.dumps(pack), encoding="utf-8")

        completed = _execute(generate_replay_script(), tmp_path, "replay.py")

        assert completed.returncode == 1
        assert "verdict: mismatch" in completed.stdout
        assert "the drive samples differ" in completed.stdout


@pytest.mark.parametrize(("dt", "reading"), [(1_000_000.0, "0.001"), (3.0, "333.3")])
def test_generated_script_reports_a_single_spike_without_losing_its_rate(
    tmp_path: Path, dt: float, reading: str
) -> None:
    """One spike over one complete step has a known, nonzero frequency."""
    request = {
        "equations": ["dv/dt = I"],
        "threshold": "v > 0",
        "reset": "v = 0",
        "current": 1.0,
        "dt": dt,
        "duration": dt,
    }
    spec = resolve_experiment(request)
    completed = _execute(generate_experiment_script(spec, pinned_request(request, spec)), tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0].endswith(f"of {dt} ms ({reading} Hz)")
