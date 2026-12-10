# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measured power capture reduction tests

"""Exercise the public power reduction command against a native compiler report."""

from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from sc_neurocore.safety_cert.power_capture import reduce_power_captures
from tests.engine_requirement import require_engine
from tests.test_evidence_packet import require_simulator

require_engine()

_CLOCK = 12_000_000
_STEP = 1 / (_CLOCK * 4)


@pytest.fixture(scope="module")
def sweep_report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate two routed alternatives and the verified binary wrapper."""
    require_simulator()
    directory = tmp_path_factory.mktemp("capture_sweep")
    workload, sweep = directory / "workload.json", directory / "sweep.json"
    workload.write_text('{"inputs":[[256],[128],[0]],"weights":[[256]]}', encoding="utf-8")
    status = main(
        [
            "evidence-packet",
            "sweep",
            str(workload),
            "-o",
            str(sweep),
            "--lengths",
            "8",
            "16",
            "--trials",
            "2",
            "--seed-policies",
            "separate",
            "--target",
            "ice40",
            "--max-encoder-bias",
            "1",
            "--measurement-harness",
        ]
    )
    assert status in (0, 2)
    return sweep


def _csv(cycles: int, current: float, transactions: int, *, idle: int = 4) -> str:
    """Build a constant-power acquisition with a uniform sample grid."""
    width = 4 * cycles
    period = width + 3 * idle
    lines = ["time_s,voltage_v,current_a,busy"]
    for i in range(period * transactions + 5):
        active = i < period * transactions and idle <= i % period < idle + width
        lines.append(f"{i * _STEP:.17g},2,{current},{int(active)}")
    return "\n".join(lines) + "\n"


def _capture_setup(
    sweep: Path, directory: Path, point: int = 0, *, idle: int = 4
) -> dict[str, Any]:
    """Write two synthetic capture repetitions for each real wrapped design."""
    harness = json.loads(sweep.read_bytes())["measurement_harness"]
    setup: dict[str, Any] = {
        "schema": "sc-neurocore.power-capture/v1",
        "sweep_sha256": sha256(sweep.read_bytes()).hexdigest(),
        "source_kind": "synthetic",
        "board_id": "synthetic board",
        "rail_id": "synthetic rail",
        "instrument_id": "synthetic instrument",
        "calibration_reference": "analytic constant-power waveform",
        "clock_hz": _CLOCK,
        "max_sample_gap_s": _STEP * 1.01,
        "voltage_error_v": 0.1,
        "current_error_a": 0.005,
        "trigger_error_s": _STEP / 4,
    }
    for name, wrapper, currents in (
        ("binary", harness["binary"], (0.50, 0.52)),
        ("stochastic", harness["stochastic"][point], (0.01, 0.02)),
    ):
        entries = []
        for repeat, current in enumerate(currents):
            capture_id = f"{name}-{repeat}"
            path = directory / f"{capture_id}.csv"
            path.write_text(
                _csv(wrapper["busy_cycles"], current, wrapper["verified_transactions"], idle=idle),
                encoding="utf-8",
            )
            entries.append(
                {
                    "path": path.name,
                    "capture_id": capture_id,
                    "sha256": sha256(path.read_bytes()).hexdigest(),
                    "rtl_sha256": wrapper["rtl_sha256"],
                }
            )
        setup[name] = entries
    return setup


def _attach_instrument_readback(sweep: Path, setup: dict[str, Any], point: int = 0) -> None:
    """Populate the instrument schema from the known fixture transactions."""
    report = json.loads(sweep.read_bytes())
    workload = report["workload"]
    weights = [word for row in workload["weights"] for word in row]
    operands = [row + weights for row in workload["inputs"]]
    setup["source_kind"] = "instrument"
    for name, score_rows, image in (
        ("binary", report["binary_baseline"]["scores"], "1" * 64),
        (
            "stochastic",
            report["points"][point]["representative_route"]["score_interface"]["scores"],
            f"{point + 2:064x}",
        ),
    ):
        for capture in setup[name]:
            capture["readback"] = {
                "schema": "sc-neurocore.serial-readback/v1",
                "capture_id": capture["capture_id"],
                "rail_sha256": capture["sha256"],
                "rtl_sha256": capture["rtl_sha256"],
                "program_image_sha256": image,
                "operand_words": [row.copy() for row in operands],
                "score_words": [row.copy() for row in score_rows],
            }


def _reduce(sweep: Path, setup: dict[str, Any], output: Path, point: int = 0) -> int:
    """Write the current manifest and invoke the public command."""
    manifest = output.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(setup), encoding="utf-8")
    return main(
        [
            "evidence-packet",
            "reduce-power",
            str(sweep),
            str(manifest),
            "--point",
            str(point),
            "-o",
            str(output),
        ]
    )


def test_reduction_compares_mean_and_bounded_gross_energy(
    sweep_report: Path, tmp_path: Path
) -> None:
    """Verify across-repeat means, independent edge bounds and lower-power ordering."""
    output = tmp_path / "power.json"
    setup = _capture_setup(sweep_report, tmp_path)
    assert _reduce(sweep_report, setup, output) == 0
    result = json.loads(output.read_bytes())
    assert result["source_kind"] == "synthetic"
    assert result["sweep_sha256"] == setup["sweep_sha256"]
    assert (
        result["manifest_sha256"]
        == sha256(output.with_suffix(".manifest.json").read_bytes()).hexdigest()
    )
    mean_binary = 2 * 0.51 * 3 / _CLOCK
    mean_stochastic = 2 * 0.015 * 17 / _CLOCK
    assert result["binary"]["mean"]["energy_j"] == pytest.approx(mean_binary, rel=1e-12, abs=0)
    assert result["stochastic"]["mean"]["energy_j"] == pytest.approx(
        mean_stochastic, rel=1e-12, abs=0
    )
    first = result["binary"]["captures"][0]["windows"][0]
    shortest, longest = 3 / _CLOCK - 1.5 * _STEP, 3 / _CLOCK + 1.5 * _STEP
    assert first["lower_j"] == pytest.approx(1.9 * 0.495 * shortest, rel=1e-12, abs=0)
    assert first["upper_j"] == pytest.approx(2.1 * 0.505 * longest, rel=1e-12, abs=0)
    comparison = result["binary_minus_stochastic"]
    assert comparison["energy_j"] == pytest.approx(mean_binary - mean_stochastic, rel=1e-12, abs=0)
    assert 0 < comparison["lower_j"] < comparison["energy_j"] < comparison["upper_j"]
    assert _reduce(sweep_report, setup, output) == 2
    assert json.loads(output.read_bytes()) == result


def test_reduction_selects_the_second_rtl_and_integrates_a_ramp(
    sweep_report: Path, tmp_path: Path
) -> None:
    """Integrate a rising power profile whose analytical energy uses the edge midpoints."""
    output = tmp_path / "power.json"
    setup = _capture_setup(sweep_report, tmp_path, point=1)
    entry = setup["stochastic"][0]
    path = tmp_path / entry["path"]
    header, *samples = path.read_text().splitlines()
    samples = [
        f"{time},1,{1_000 * float(time):.17g},{busy}"
        for time, _voltage, _current, busy in (line.split(",") for line in samples)
    ]
    path.write_text("\n".join([header, *samples]) + "\n", encoding="utf-8")
    entry["sha256"] = sha256(path.read_bytes()).hexdigest()
    assert _reduce(sweep_report, setup, output, point=1) == 0
    result = json.loads(output.read_bytes())
    assert result["point"] == {"index": 1, "length": 16, "seed_policy": "separate"}
    window = result["stochastic"]["captures"][0]["windows"][0]
    start, stop = 3.5 * _STEP, 3.5 * _STEP + 33 / _CLOCK
    assert window["energy_j"] == pytest.approx(500 * (stop**2 - start**2), rel=1e-12, abs=0)
    assert window["lower_j"] == 0


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("schema", None, "version 1"),
        ("sweep_sha256", "different", "Sweep SHA-256"),
        ("source_kind", "unknown", "source_kind"),
        ("calibration_reference", " ", "calibration_reference"),
        ("clock_hz", 0, "Clock and sample gap"),
        ("clock_hz", True, "finite non-negative"),
        ("max_sample_gap_s", 0, "Clock and sample gap"),
        ("max_sample_gap_s", 1e-14, "excessive gap"),
        ("voltage_error_v", -0.1, "finite non-negative"),
        ("current_error_a", "1", "finite non-negative"),
        ("trigger_error_s", _STEP * 8, "pre-trigger"),
        ("binary", [], "two captures"),
        ("binary", {}, "must be an array"),
        ("binary", [1, 2], "must be an object"),
    ],
)
def test_reduction_rejects_invalid_capture_contract(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: object,
    message: str,
) -> None:
    """Refuse an invalid acquisition setup without producing a report."""
    setup = _capture_setup(sweep_report, tmp_path)
    setup[key] = value
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("sha256", "different", "capture SHA-256"),
        ("rtl_sha256", "different", "capture RTL"),
        ("path", "../outside.csv", "manifest directory"),
        ("path", "binary-1.csv", "capture SHA-256"),
        ("capture_id", "binary-1", "must be unique"),
    ],
)
def test_reduction_refuses_misbound_repetitions(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: str,
    message: str,
) -> None:
    """Refuse capture substitution, path traversal and duplicate identity."""
    setup = _capture_setup(sweep_report, tmp_path)
    setup["binary"][0][key] = value
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw.replace("voltage_v", "volts"), "CSV header"),
        (lambda raw: raw.replace(",2,0.5,1", ",2,0.5,2", 1), "busy 0 or 1"),
        (lambda raw: raw.replace(",2,0.5,0", ",2,nan,0", 1), "invalid time"),
        (lambda raw: raw.replace(",2,0.5,0", ",1e308,1e308,0", 1), "power range"),
        (lambda raw: raw.replace("0,2,0.5,0", "0,2,0.5,1", 1), "start and end"),
        (lambda raw: raw.replace(",2,0.5,1", ",2,0.5,0"), "busy pulses"),
        (lambda raw: _csv(6, 0.5, 3), "RTL cycle count"),
        (lambda raw: raw.replace("0,2,0.5,0", "-1e-6,2,0.5,0", 1), "excessive gap"),
        (lambda raw: raw.replace("0,2,0.5,0", "1,2,0.5,0", 1), "non-increasing time"),
        (lambda raw: raw.replace(",2,0.5,0", ",-2,0.5,0", 1), "invalid time"),
        (lambda raw: raw.replace(",2,0.5,0", ',"2,0.5,0', 1), "unexpected end of data"),
        (lambda raw: "\n".join(raw.splitlines()[:66]), "post-trigger"),
        (
            lambda raw: "\n".join(
                raw.splitlines()[:1] + raw.splitlines()[6:18] + [raw.splitlines()[18]]
            ),
            "start and end",
        ),
    ],
)
def test_reduction_refuses_an_invalid_sample_sequence(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    edit: Callable[[str], str],
    message: str,
) -> None:
    """Validate the actual sampled voltage, current and busy transitions."""
    setup = _capture_setup(sweep_report, tmp_path)
    entry = setup["binary"][0]
    path = tmp_path / entry["path"]
    path.write_text(edit(path.read_text()), encoding="utf-8")
    entry["sha256"] = sha256(path.read_bytes()).hexdigest()
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()


def test_reduction_refuses_an_out_of_range_sweep_point(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Require the chosen operating point to have an exact wrapper."""
    setup = _capture_setup(sweep_report, tmp_path)
    assert _reduce(sweep_report, setup, tmp_path / "power.json", point=2) == 2
    assert "out of range" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema", "other", "Expected a stochastic dot-product sweep report"),
        ("top", "other", "serial dot-product measurement harness"),
        ("rtl", "module substituted; endmodule", "Wrapped RTL SHA-256"),
        ("busy_cycles", 4, "serial wrapper protocol"),
        ("busy_cycles", True, "positive integer"),
        ("verified_transactions", 5, "do not match the workload"),
        ("length", 9, "does not match the selected sweep point"),
    ],
)
def test_reduction_rejects_an_inconsistent_harness(
    sweep_report: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    """Refuse mismatched sweep metadata even if the manifest binds the altered sweep."""
    setup = _capture_setup(sweep_report, tmp_path)
    sweep = json.loads(sweep_report.read_bytes())
    harness = sweep["measurement_harness"]
    target = (
        harness
        if field == "top"
        else harness["stochastic"][0]
        if field == "length"
        else harness["binary"]
    )
    if field == "schema":
        target = sweep
    target[field] = value
    altered = tmp_path / "sweep.json"
    altered.write_text(json.dumps(sweep), encoding="utf-8")
    setup["sweep_sha256"] = sha256(altered.read_bytes()).hexdigest()
    output = tmp_path / "power.json"
    assert _reduce(altered, setup, output) == 2
    assert message in capsys.readouterr().out
    assert not output.exists()


def test_reduction_reports_zero_lower_bound_when_trigger_brackets_overlap(
    sweep_report: Path, tmp_path: Path
) -> None:
    """An unresolved minimum busy width allows zero energy under the timing bounds."""
    setup = _capture_setup(sweep_report, tmp_path, idle=10)
    setup["trigger_error_s"] = 6 * _STEP
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 0
    result = json.loads(output.read_bytes())
    first = result["binary"]["captures"][0]["windows"][0]
    assert first["lower_j"] == 0
    assert 0 < first["energy_j"] < first["upper_j"]


def test_reduction_refuses_energy_outside_float_range(
    sweep_report: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject an acquisition whose finite samples integrate to non-finite energy."""
    setup = _capture_setup(sweep_report, tmp_path)
    setup["clock_hz"] = _CLOCK / 1e20
    setup["max_sample_gap_s"] *= 1e20
    entry = setup["binary"][0]
    path = tmp_path / entry["path"]
    header, *samples = path.read_text().splitlines()
    lines = [
        f"{float(time) * 1e20:.17g},1,1e300,{busy}"
        for time, _voltage, _current, busy in (line.split(",") for line in samples)
    ]
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    entry["sha256"] = sha256(path.read_bytes()).hexdigest()
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert "energy range" in capsys.readouterr().out
    assert not output.exists()


def test_reduction_refuses_reuse_of_the_same_capture_under_a_distinct_id(
    sweep_report: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A capture with a valid digest cannot count as two repeats."""
    setup = _capture_setup(sweep_report, tmp_path)
    first, second = setup["binary"]
    setup["binary"][1] = {**first, "capture_id": second["capture_id"]}
    output = tmp_path / "power.json"
    assert _reduce(sweep_report, setup, output) == 2
    assert "Capture paths and capture IDs must be unique" in capsys.readouterr().out
    assert not output.exists()


@pytest.mark.parametrize("point", [False, True])
def test_python_reduction_refuses_boolean_indices(
    sweep_report: Path, tmp_path: Path, point: bool
) -> None:
    """Require the public Python API to preserve integer sweep indices."""
    setup = _capture_setup(sweep_report, tmp_path, point=int(point))
    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps(setup), encoding="utf-8")
    with pytest.raises(ValueError, match="Stochastic point must be an integer index"):
        reduce_power_captures(sweep_report, manifest, point=point)
