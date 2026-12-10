# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Acquired rail-energy frontier tests

"""Exercise the multi-design energy comparison with real compiler wrappers."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from tests.test_power_capture import _attach_instrument_readback, _capture_setup, _csv
from tests.test_power_capture import sweep_report as sweep_report


def _write_campaign(
    sweep: Path, directory: Path, *, alternative_current: float = 0.06
) -> dict[str, Any]:
    """Generate bounded synthetic acquisitions at two real compiled operating points."""
    result: dict[str, Any] = {
        "schema": "sc-neurocore.power-campaign/v1",
        "sweep_sha256": sha256(sweep.read_bytes()).hexdigest(),
        "captures": {},
    }
    wrappers = json.loads(sweep.read_bytes())["measurement_harness"]["stochastic"]
    for index, current in enumerate((0.04, alternative_current)):
        capture_dir = directory / f"point_{index}"
        capture_dir.mkdir()
        setup = _capture_setup(sweep, capture_dir, point=index)
        for capture in setup["stochastic"]:
            csv = capture_dir / capture["path"]
            wrapper = wrappers[index]
            csv.write_text(
                _csv(wrapper["busy_cycles"], current, wrapper["verified_transactions"]),
                encoding="utf-8",
            )
            capture["sha256"] = sha256(csv.read_bytes()).hexdigest()
            capture["capture_id"] = f"{index}-{capture['capture_id']}"
        manifest = capture_dir / "captures.json"
        manifest.write_text(json.dumps(setup), encoding="utf-8")
        result["captures"][str(index)] = manifest.relative_to(directory).as_posix()
    return result


def _run(sweep: Path, campaign: dict[str, Any], directory: Path) -> tuple[int, Path]:
    """Call the public frontier CLI with the supplied experimental campaign."""
    manifest = directory / "campaign.json"
    manifest.write_text(json.dumps(campaign), encoding="utf-8")
    output = directory / "front.json"
    status = main(
        ["evidence-packet", "power-frontier", str(sweep), str(manifest), "-o", str(output)]
    )
    return status, output


@pytest.mark.parametrize(
    ("second_current", "expected"),
    [(0.06, [0]), (0.02, [0, 1]), (0.001, [0, 1])],
)
def test_frontier_requires_resolved_energy_improvement(
    sweep_report: Path, tmp_path: Path, second_current: float, expected: list[int]
) -> None:
    """Keep trade-offs when energy uncertainty does not resolve a better design."""
    campaign = _write_campaign(sweep_report, tmp_path, alternative_current=second_current)
    status, output = _run(sweep_report, campaign, tmp_path)
    assert status == 0
    result = json.loads(output.read_bytes())
    assert result["source_kind"] == "synthetic"
    assert result["frontier_indices"] == expected
    assert (
        sha256((tmp_path / "campaign.json").read_bytes()).hexdigest() == result["campaign_sha256"]
    )
    first, second = result["points"]
    assert [first["cycles"], second["cycles"]] == [17, 33]
    assert first["mean_absolute_dot_error"] == 0
    assert second["mean_absolute_dot_error"] == pytest.approx((2 / 16) / 3)
    assert first["classification_error"] is None
    if second_current == 0.02:
        assert first["energy_lower_j"] < second["energy_upper_j"]
        assert second["energy_lower_j"] < first["energy_upper_j"]
    assert _run(sweep_report, campaign, tmp_path)[0] == 2
    assert json.loads(output.read_bytes()) == result


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing", "exactly one capture manifest"),
        ("hash", "campaign sweep SHA-256"),
        ("format", "version 1 power capture campaign"),
        ("outside", "inside the campaign directory"),
        ("rail", "share the capture setup"),
        ("kind", "share the capture setup"),
        ("id", "IDs must be unique"),
        ("reference", "share the capture setup"),
    ],
)
def test_frontier_refuses_inconsistent_campaigns(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    message: str,
) -> None:
    """Refuse incomplete or incomparable experimental evidence."""
    campaign = _write_campaign(sweep_report, tmp_path)
    manifest = tmp_path / campaign["captures"]["1"]
    setup = json.loads(manifest.read_bytes())
    if failure == "missing":
        del campaign["captures"]["1"]
    elif failure == "hash":
        campaign["sweep_sha256"] = "different"
    elif failure == "format":
        del campaign["schema"]
    elif failure == "outside":
        campaign["captures"]["1"] = "../outside.json"
    elif failure == "rail":
        setup["rail_id"] = "another synthetic rail"
    elif failure == "kind":
        _attach_instrument_readback(sweep_report, setup, 1)
    elif failure == "id":
        setup["stochastic"][0]["capture_id"] = "0-stochastic-0"
    else:
        setup["binary"][0]["capture_id"] = "different reference run"
    manifest.write_text(json.dumps(setup), encoding="utf-8")
    status, output = _run(sweep_report, campaign, tmp_path)
    assert status == 2 and not output.exists()
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("image_changes", [False, True])
def test_instrument_frontier_uses_the_same_binary_readback(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    image_changes: bool,
) -> None:
    """Bind all comparisons to the same binary programming and capture records."""
    campaign = _write_campaign(sweep_report, tmp_path)
    for index, relative in campaign["captures"].items():
        manifest = tmp_path / relative
        setup = json.loads(manifest.read_bytes())
        _attach_instrument_readback(sweep_report, setup, int(index))
        if image_changes and index == "1":
            for capture in setup["binary"]:
                capture["readback"]["program_image_sha256"] = "3" * 64
        manifest.write_text(json.dumps(setup), encoding="utf-8")
    status, output = _run(sweep_report, campaign, tmp_path)
    if image_changes:
        assert status == 2 and not output.exists()
        assert "share the capture setup and binary reference" in capsys.readouterr().out
    else:
        assert status == 0
        result = json.loads(output.read_bytes())
        assert result["source_kind"] == "instrument"
        assert result["binary_reference"]["captures"][0]["readback"]["program_image_sha256"] == (
            "1" * 64
        )
        assert result["points"][1]["captures"][1]["readback"]["verified_transactions"] == 3


def test_instrument_frontier_refuses_an_image_shared_by_distinct_stochastic_wrappers(
    sweep_report: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Detect a stale image across individually comparable capture manifests."""
    campaign = _write_campaign(sweep_report, tmp_path)
    manifests = [tmp_path / campaign["captures"][str(index)] for index in range(2)]
    first, second = (json.loads(path.read_bytes()) for path in manifests)
    _attach_instrument_readback(sweep_report, first, 0)
    _attach_instrument_readback(sweep_report, second, 1)
    prior = first["stochastic"][0]["readback"]
    for capture in second["stochastic"]:
        assert capture["rtl_sha256"] != prior["rtl_sha256"]
        capture["readback"]["program_image_sha256"] = prior["program_image_sha256"]
    for path, setup in zip(manifests, (first, second), strict=True):
        path.write_text(json.dumps(setup), encoding="utf-8")

    status, output = _run(sweep_report, campaign, tmp_path)
    assert status == 2 and not output.exists()
    assert "programming image cannot identify different RTL" in capsys.readouterr().out


def _bind_edited_sweep(sweep: dict[str, Any], campaign: dict[str, Any], directory: Path) -> Path:
    """Bind a test mutation to fresh manifest digests to exercise semantic checks."""
    altered = directory / "sweep.json"
    altered.write_text(json.dumps(sweep), encoding="utf-8")
    digest = sha256(altered.read_bytes()).hexdigest()
    campaign["sweep_sha256"] = digest
    for relative in campaign["captures"].values():
        manifest = directory / relative
        setup = json.loads(manifest.read_bytes())
        setup["sweep_sha256"] = digest
        manifest.write_text(json.dumps(setup), encoding="utf-8")
    return altered


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("baseline", "binary baseline must pass"),
        ("trial", "no representative trial"),
        ("wrong_core", "differs from the measured core"),
        ("shape", "workload shape"),
        ("error", "dot errors must be numbers"),
    ],
)
def test_frontier_rejects_unverified_score_quality(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    message: str,
) -> None:
    """Ensure score metrics belong to the measured design even with matching hashes."""
    campaign = _write_campaign(sweep_report, tmp_path)
    sweep = json.loads(sweep_report.read_bytes())
    first = sweep["points"][0]
    if failure == "baseline":
        sweep["binary_baseline"]["verdict"] = "violation"
    elif failure == "trial":
        first["seed_trials"] = []
    elif failure == "wrong_core":
        first["seed_trials"][0]["score_rtl_sha256"] = "unrelated"
    elif failure == "shape":
        first["seed_trials"][0]["dot_errors"] = [[0.0]]
    else:
        first["seed_trials"][0]["dot_errors"][0] = [True]
    altered = _bind_edited_sweep(sweep, campaign, tmp_path)
    status, output = _run(altered, campaign, tmp_path)
    assert status == 2 and not output.exists()
    assert message in capsys.readouterr().out


def test_frontier_uses_bound_labelled_seed_accuracy(tmp_path: Path) -> None:
    """Replay an ECP5-labelled compiler sweep on hosts without an ECP5 router."""
    sweep = Path(__file__).parent / "fixtures" / "power_frontier" / "labelled_ecp5_sweep.json"
    campaign = _write_campaign(sweep, tmp_path)
    status, output = _run(sweep, campaign, tmp_path)
    assert status == 0
    compiled = json.loads(sweep.read_bytes())
    first = json.loads(output.read_bytes())["points"][0]
    trial = compiled["points"][0]["seed_trials"][0]
    predictions = trial["classification"]["predictions"]
    assert predictions == [0, 1, 0]
    assert first["classification_error"] == pytest.approx(1 / 3)
    assert first["seeds"] == trial["seeds"]
    trial["classification"]["accuracy"] = 2
    altered = _bind_edited_sweep(compiled, campaign, tmp_path)
    output.unlink()
    assert _run(altered, campaign, tmp_path)[0] == 2


def test_frontier_refuses_cross_point_reuse_of_the_same_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Different seed policies at one length must use distinct acquisitions."""
    workload, sweep = tmp_path / "workload.json", tmp_path / "sweep.json"
    workload.write_text('{"inputs":[[256],[128],[0]],"weights":[[256]]}', encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "sweep",
                str(workload),
                "-o",
                str(sweep),
                "--lengths",
                "8",
                "--seed-policies",
                "separate",
                "shared",
                "--trials",
                "2",
                "--target",
                "ice40",
                "--measurement-harness",
                "--max-encoder-bias",
                "1",
            ]
        )
        == 0
    )
    campaign = _write_campaign(sweep, tmp_path)
    setups = []
    for index, relative in campaign["captures"].items():
        original = tmp_path / relative
        setup = json.loads(original.read_bytes())
        for entry in (*setup["binary"], *setup["stochastic"]):
            entry["path"] = (original.parent.relative_to(tmp_path) / entry["path"]).as_posix()
        campaign["captures"][index] = f"capture-{index}.json"
        setups.append(setup)
    first = setups[0]["stochastic"][0]
    second = setups[1]["stochastic"][0]
    assert first["capture_id"] != second["capture_id"]
    second.update(path=f"point_1/../{first['path']}", sha256=first["sha256"])
    for relative, setup in zip(campaign["captures"].values(), setups, strict=True):
        (tmp_path / relative).write_text(json.dumps(setup), encoding="utf-8")

    status, output = _run(sweep, campaign, tmp_path)
    assert status == 2 and not output.exists()
    assert "stochastic capture path is already used by another point" in capsys.readouterr().out
