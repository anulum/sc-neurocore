# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio replay pack CLI parameter admission

"""Replay a catalogue pack in a separate interpreter from its JSON file."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.codegen import generate_replay_script
from sc_neurocore.studio.replay_pack import build_replay_pack
from tools.host_limits import time_limit


def test_cli_refuses_a_catalogue_parameter_array(tmp_path: Path) -> None:
    """A matching run survives export and an array fails before producing a result."""
    pack = build_replay_pack(
        {
            "name": "AdaptiveThresholdIFNeuron",
            "params": {"tau_m": 7.0},
            "duration": 2.0,
            "current": 20.0,
        }
    )
    original = tmp_path / "catalogue.json"
    original.write_text(json.dumps(pack), encoding="utf-8")
    pack["request"]["params"] = [["tau_m", 7.0]]
    reshaped = tmp_path / "parameter-array.json"
    reshaped.write_text(json.dumps(pack), encoding="utf-8")

    command = [sys.executable, "-m", "sc_neurocore.studio.replay_pack"]
    matched = subprocess.run(
        [*command, str(original), "--json"],
        capture_output=True,
        text=True,
        timeout=time_limit(180),
        check=True,
    )
    result = json.loads(matched.stdout)
    assert result["verdict"] == "match"
    assert result["worst_state_deviation"] == 0
    refused = subprocess.run(
        [*command, str(reshaped), "--json"],
        capture_output=True,
        text=True,
        timeout=time_limit(180),
        check=False,
    )
    assert refused.returncode == 2, refused.stderr
    assert not refused.stdout
    assert json.loads(refused.stderr)["stage"] == "identity"


@pytest.mark.parametrize("source", ["model", "ode"])
def test_cli_preserves_v2_step_count_and_replays_new_decimal_grid(
    source: str, tmp_path: Path
) -> None:
    """Execute an untouched historical export and a newly sealed run in separate processes."""
    historical = Path(__file__).parent / "fixtures" / f"studio_replay_v2_decimal_{source}.json"
    old_pack = json.loads(historical.read_text(encoding="utf-8"))
    new_pack = build_replay_pack(old_pack["request"])
    assert new_pack["schema_version"] == "studio.replay-pack.v4"
    assert new_pack["experiment_identity_sha256"] != old_pack["experiment_identity_sha256"]
    exported = tmp_path / "decimal-grid.json"
    exported.write_text(json.dumps(new_pack), encoding="utf-8")
    for path, sample_count in ((historical, 2), (exported, 3)):
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "sc_neurocore.studio.replay_pack",
                str(path),
                "--allow-runtime-drift",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=time_limit(180),
            check=True,
        )
        result = json.loads(completed.stdout)
        assert result["verdict"] == "match"
        assert result["observed"]["n_steps"] == sample_count
        assert result["worst_state_deviation"] == 0

    old_pack["schema_version"] = "studio.replay-pack.v3"
    relabelled = tmp_path / "relabelled-legacy-schedule.json"
    relabelled.write_text(json.dumps(old_pack), encoding="utf-8")
    rejected = subprocess.run(
        [
            sys.executable,
            "-m",
            "sc_neurocore.studio.replay_pack",
            str(relabelled),
            "--allow-runtime-drift",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(180),
        check=False,
    )
    assert rejected.returncode == 2 and not rejected.stdout
    refusal = json.loads(rejected.stderr)
    assert refusal["stage"] == "identity"
    assert "steps" in refusal["differences"]


RESET_NAME_REFUSED = {
    "error": "replay_refused",
    "stage": "run",
    "reason": "'v_reset_val' is the name under which the reset value of 'v' is kept; "
    "choose another name for yours",
    "differences": [],
}


def _pack_of_4_3_0(folder: Path, *, sealed_here: bool) -> Path:
    """Return a pack of release 4.3.0, on request with the runtime of this process.

    That release overwrote the parameter ``v_reset_val`` with the reset value of ``v``.
    """
    path = Path(__file__).parent / "fixtures" / "studio_replay_4_3_0_reset_name.json"
    if not sealed_here:
        return path
    pack = json.loads(path.read_text(encoding="utf-8"))
    assert pack["environment"]["package_version"] == "4.3.0"
    pack["environment"] = build_replay_pack({"equations": ["dv/dt = I"]})["environment"]
    copy = folder / "replay_pack.json"
    copy.write_text(json.dumps(pack), encoding="utf-8")
    return copy


@pytest.mark.parametrize("report", [[], ["--json"]], ids=["text", "json"])
@pytest.mark.parametrize("drift", [[], ["--allow-runtime-drift"]], ids=["same runtime", "drift"])
def test_cli_refuses_a_pack_whose_equations_are_refused_now(
    drift: list[str], report: list[str], tmp_path: Path
) -> None:
    """The refusal of the run is a refusal of the pack and not a result that differs."""
    path = _pack_of_4_3_0(tmp_path, sealed_here=not drift)
    refused = subprocess.run(
        [sys.executable, "-m", "sc_neurocore.studio.replay_pack", str(path), *drift, *report],
        capture_output=True,
        text=True,
        timeout=time_limit(180),
        check=False,
    )
    assert refused.returncode == 2, refused.stderr
    assert not refused.stdout
    assert json.loads(refused.stderr) == RESET_NAME_REFUSED


def test_the_exported_script_refuses_such_a_pack_in_the_same_way(tmp_path: Path) -> None:
    """The script beside a saved pack has the exit codes of the command."""
    _pack_of_4_3_0(tmp_path, sealed_here=True)
    script = tmp_path / "replay.py"
    script.write_text(generate_replay_script(), encoding="utf-8")
    refused = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=time_limit(180),
        check=False,
    )
    assert refused.returncode == 2, refused.stderr
    assert not refused.stdout
    assert json.loads(refused.stderr) == RESET_NAME_REFUSED
