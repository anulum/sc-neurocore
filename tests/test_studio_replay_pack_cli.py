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

from sc_neurocore.studio.replay_pack import build_replay_pack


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
    matched = subprocess.run(  # noqa: S603 - fixed module and local fixture path
        [*command, str(original), "--json"],
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    result = json.loads(matched.stdout)
    assert result["verdict"] == "match"
    assert result["worst_state_deviation"] == 0
    refused = subprocess.run(  # noqa: S603 - fixed module and local fixture path
        [*command, str(reshaped), "--json"],
        capture_output=True,
        text=True,
        timeout=180,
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
    assert new_pack["schema_version"] == "studio.replay-pack.v3"
    assert new_pack["experiment_identity_sha256"] != old_pack["experiment_identity_sha256"]
    exported = tmp_path / "decimal-grid.json"
    exported.write_text(json.dumps(new_pack), encoding="utf-8")
    for path, sample_count in ((historical, 2), (exported, 3)):
        completed = subprocess.run(  # noqa: S603 - fixed module and selected local replay fixture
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
            timeout=180,
            check=True,
        )
        result = json.loads(completed.stdout)
        assert result["verdict"] == "match"
        assert result["observed"]["n_steps"] == sample_count
        assert result["worst_state_deviation"] == 0

    old_pack["schema_version"] = "studio.replay-pack.v3"
    relabelled = tmp_path / "relabelled-legacy-schedule.json"
    relabelled.write_text(json.dumps(old_pack), encoding="utf-8")
    rejected = subprocess.run(  # noqa: S603 - fixed module and selected local replay fixture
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
        timeout=180,
        check=False,
    )
    assert rejected.returncode == 2 and not rejected.stdout
    refusal = json.loads(rejected.stderr)
    assert refusal["stage"] == "identity"
    assert "steps" in refusal["differences"]
