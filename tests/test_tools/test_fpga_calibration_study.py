# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA calibration study tests

"""Exercise FPGA corpus, observation and receipt validation through export."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re

import pytest

from tools.fpga_calibration_export import _VIVADO_PROFILES, _read_dense_cases
from tools.fpga_calibration_export import main as export_main
from tools.fpga_calibration_model import dense_vivado_path_features
from tools.fpga_calibration_observations import (
    Ecp5Study,
    Observation,
    ResourceCounts,
    StudySource,
    ordered_observations,
    read_ecp5_study,
    read_vivado_study,
    vivado_observation,
)


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_ecp5_study_requires_pinned_toolchain_and_complete_inventory(tmp_path: Path) -> None:
    """Refuse missing, extra and mismatched ECP5 observations or tool digests."""
    source = StudySource("1" * 40, "2" * 64, 100)
    study = Ecp5Study(source, "LFE5U-25F-CABGA381-6", (1, 2, 3), "3" * 64, "4" * 64, "5" * 64)
    case: dict[str, object] = {
        "kind": "word",
        "role": "fit",
        "operator": "add",
        "data_width": 8,
        "signed": False,
        "form": "ports",
    }
    summary: dict[str, object] = {
        "base": source.revision,
        "engine_sha256": source.engine_sha256,
        "clock_mhz": source.clock_mhz,
        "device": study.part,
        "seeds": list(study.seeds),
        "corpus_sha256": study.corpus_sha256,
        "yosys_sha256": study.yosys_sha256,
        "nextpnr_sha256": study.nextpnr_sha256,
        "observations": 1,
        "refusals": 1,
        "missing_internal_clock": 0,
    }
    report = tmp_path / "ecp5-exact-run.json"
    directory = tmp_path / "ecp5-observations"
    directory.mkdir()
    with pytest.raises(FileNotFoundError):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(report, summary)
    with pytest.raises(ValueError, match="planned inventory"):
        read_ecp5_study(directory, (case,), expected=study)
    with pytest.raises(ValueError, match="must use distinct route seeds"):
        read_ecp5_study(directory, (case,), expected=replace(study, seeds=(1, 1, 3)))
    _write_json(report, {**summary, "device": "LFE5U-45F-CABGA381-6"})
    with pytest.raises(ValueError, match="different part or different route seeds"):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(report, summary)
    path = directory / "0000.json"
    _write_json(
        path, {**case, "id": 0, "error": "Command '['nextpnr']' timed out after 900 seconds"}
    )
    with pytest.raises(ValueError, match="runner timeout must be retried"):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(path, {**case, "id": 0, "error": True})
    with pytest.raises(ValueError, match="native refusal must record a string error"):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(path, {**case, "id": 0, "error": "placement failed"})
    assert read_ecp5_study(directory, (case,), expected=study)[0].error == "placement failed"
    with pytest.raises(ValueError, match="nextpnr_sha256"):
        read_ecp5_study(directory, (case,), expected=replace(study, nextpnr_sha256="6" * 64))
    _write_json(report, {**summary, "refusals": 0})
    with pytest.raises(ValueError, match="refusal count"):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(report, summary)
    _write_json(directory / "0001.json", {**case, "id": 1, "error": "extra observation"})
    with pytest.raises(ValueError, match="planned inventory"):
        read_ecp5_study(directory, (case,), expected=study)
    (directory / "0001.json").unlink()

    resources = {"TRELLIS_COMB": 8, "TRELLIS_FF": 0, "DP16KD": 0, "MULT18X18D": 0}
    routes: list[dict[str, object]] = [
        {"seed": 1, "clock": {"constraint": 100, "achieved": 80}, "report_sha256": "7" * 64},
        {"seed": 2, "clock": None, "report_sha256": "8" * 64},
        {"seed": 3, "clock": {"constraint": 100, "achieved": 75}, "report_sha256": "9" * 64},
    ]
    packed = {
        **case,
        "id": 0,
        "rtl_sha256": "a" * 64,
        "harness_sha256": "b" * 64,
        "resources": resources,
        "capacity": {name: 16 for name in resources},
        "routes": routes,
    }
    untimed_summary = {**summary, "refusals": 0, "missing_internal_clock": 1}
    _write_json(path, packed)
    _write_json(report, untimed_summary)
    untimed = read_ecp5_study(directory, (case,), expected=study)[0]
    assert untimed.resources == ResourceCounts(8, 0, 0, 0)
    assert untimed.error is None and untimed.internal_period_ns is None

    _write_json(report, {**untimed_summary, "missing_internal_clock": 0})
    with pytest.raises(ValueError, match="untimed count"):
        read_ecp5_study(directory, (case,), expected=study)
    _write_json(report, untimed_summary)
    for changed, error in (
        ({"resources": None}, "successful observation must carry packed counts"),
        ({"routes": None}, "successful observation must carry its routes"),
        ({"resources": {**resources, "TRELLIS_COMB": 17}}, "device capacity"),
        ({"routes": [routes[0], routes[0], routes[2]]}, "route seeds differ"),
        (
            {"routes": [{**routes[0], "clock": {"constraint": 90, "achieved": 80}}, *routes[1:]]},
            "clock constraint differs",
        ),
        (
            {"routes": [{**routes[0], "clock": {"constraint": 100, "achieved": 0}}, *routes[1:]]},
            "positive achieved clock",
        ),
    ):
        _write_json(path, {**packed, **changed})
        with pytest.raises(ValueError, match=error):
            read_ecp5_study(directory, (case,), expected=study)


def test_vivado_study_binds_receipt_design_and_route_identity(tmp_path: Path) -> None:
    """Reject valid-looking observations that differ from the pinned study."""
    source = StudySource("1" * 40, "2" * 64, 100)
    profile = ("xc7z020clg400-1", "zynq7:xc7z020clg400-1", "BUFGCTRL")
    case: dict[str, object] = {
        "kind": "word",
        "role": "held",
        "operator": "add",
        "data_width": 8,
        "signed": True,
        "form": "ports",
    }
    route: dict[str, object] = {
        "version": "2025.2",
        "clock_site": "BUFGCTRL_X0Y0",
        "path": "present",
        "requirement_ns": "10.000",
        "slack_ns": "7.000",
    }
    row: dict[str, object] = {
        **case,
        "id": 0,
        "device": list(profile),
        "rtl_sha256": "3" * 64,
        "harness_sha256": "4" * 64,
        "resources": {"luts": 8, "registers": 0, "bram36_tiles": 0, "dsps": 0},
        "route": route,
        "effective_period_ns": 3.0,
    }
    constant = {**case, "form": "lhs_ones", "constant_bits": 255}
    constant_row = {**row, **constant, "id": 1, "rtl_sha256": "5" * 64}
    cases = (case, constant)
    summary: dict[str, object] = {
        "base": source.revision,
        "engine_sha256": source.engine_sha256,
        "clock_mhz": source.clock_mhz,
        "parts": [list(profile)],
        "observations": len(cases),
        "refusals": 0,
        "missing_internal_path": 0,
    }
    report = tmp_path / "zynq-exact-run.json"
    _write_json(report, summary)
    directory = tmp_path / "zynq-observations"
    directory.mkdir()
    path = directory / f"{profile[0]}_0000.json"
    constant_path = directory / f"{profile[0]}_0001.json"
    _write_json(directory / "selection.json", {"structural_cases": [], "word_cases": cases})
    _write_json(path, row)
    _write_json(constant_path, constant_row)

    def read() -> tuple[Observation, ...]:
        studies = read_vivado_study(
            directory, cases, source=source, device_profiles=(profile,), version="2025.2"
        )
        return studies[profile[0]]

    accepted = read()
    assert accepted[0].internal_period_ns == 3.0
    assert accepted[1].case.constant_bits == 255
    assert vivado_observation(path, part=profile[0], version="2025.2", clock_mhz=100) == accepted[0]
    with pytest.raises(ValueError, match="names a different device part"):
        vivado_observation(path, part="xczu3eg-sbva484-1-e", version="2025.2", clock_mhz=100)
    with pytest.raises(ValueError, match="Missing 1 observations, starting at index 1"):
        ordered_observations(accepted[:1], cases)
    with pytest.raises(ValueError, match="repeated device parts"):
        read_vivado_study(
            directory, cases, source=source, device_profiles=(profile, profile), version="2025.2"
        )

    for key, value, reason in (
        ("base", "6" * 40, "different compiler revision"),
        ("engine_sha256", "6" * 64, "different native engine"),
        ("clock_mhz", 125, "different reference clock"),
        ("observations", 1, "planned number of observations"),
        ("parts", [], "different device inventory"),
    ):
        _write_json(report, {**summary, key: value})
        with pytest.raises(ValueError, match=reason):
            read()
    _write_json(report, summary)

    for changes, reason in (
        ({"exit_status": 1, "error": "no outcome file"}, "before recording a native outcome"),
        ({"device": [profile[0], profile[1], "BUFGCE"]}, "different device profile"),
        ({"route": {**route, "version": "2024.2"}}, "tool version"),
        ({"route": {**route, "clock_site": "BUFGCE_X0Y0"}}, "clock site"),
        ({"route": {**route, "requirement_ns": 9.0}}, "clock constraint"),
        ({"route": {**route, "path": "unknown"}}, "synchronous path disposition"),
        ({"route": {**route, "slack_ns": "NaN"}}, "setup slack must be a finite number"),
        ({"effective_period_ns": 2.0}, "effective period"),
        ({"rtl_sha256": "unverified"}, "RTL must be a lowercase SHA-256 digest"),
        ({"resources": []}, "Vivado core utilization must be a JSON object"),
        ({"role": ""}, "role must be a non-empty string"),
        ({"kind": "unknown"}, "Unknown FPGA observation kind"),
        ({"kind": "structural", "family": "recurrent"}, "Unmeasured structural family"),
        ({"operator": "mul"}, "Unmeasured word operation"),
        ({"signed": "true"}, "signed must be a Boolean"),
        ({"data_width": True}, "data_width must be a finite number"),
        ({"data_width": 0}, "data_width must be positive"),
        ({"data_width": 7}, "Word width is outside the calibration corpus"),
        ({"constant_bits": 1}, "constant bits without a constant operand"),
        ({"form": "constant", "constant_bits": 1}, "must specify which operand"),
        (
            {"resources": {"luts": 8, "registers": 0, "bram36_tiles": 0.25, "dsps": 0}},
            "half-tile increments",
        ),
        (
            {"resources": {"luts": 8.5, "registers": 0, "bram36_tiles": 0, "dsps": 0}},
            "CLB or Slice LUTs must be a non-negative integer",
        ),
    ):
        _write_json(path, {**row, **changes})
        with pytest.raises(ValueError, match=reason):
            read()
    _write_json(path, row)

    for changed_constant, reason in (
        ({"id": 0}, "Observation 0 is duplicated"),
        ({"id": 2}, "outside the planned case inventory"),
        ({"role": "fit"}, "differs from the planned design or role"),
        ({"form": "rhs_ones"}, "differs from the planned design or role"),
        ({"constant_bits": 254}, "differs from the planned design or role"),
        ({"constant_bits": 256}, "between zero and the word mask"),
    ):
        _write_json(constant_path, {**constant_row, **changed_constant})
        with pytest.raises(ValueError, match=reason):
            read()
    _write_json(constant_path, constant_row)

    _write_json(path, {**row, "route": {**route, "path": "unavailable"}})
    _write_json(report, {**summary, "missing_internal_path": 1})
    untimed = read()[0]
    assert untimed.resources == ResourceCounts(8, 0, 0, 0)
    assert untimed.error is None and untimed.internal_period_ns is None


def _write_control_rows(
    root: Path, cases: list[dict[str, object]], profiles: tuple[tuple[str, str, str], ...]
) -> dict[Path, dict[str, object]]:
    """Write controlled ECP5 rows and return the matching Vivado rows."""
    ecp5 = root / "ecp5-observations"
    zynq = root / "zynq-observations"
    ecp5.mkdir(exist_ok=True)
    zynq.mkdir(exist_ok=True)
    vivado_rows: dict[Path, dict[str, object]] = {}
    for index, case in enumerate(cases):
        width = case.get("data_width", 8)
        assert isinstance(width, int)
        rtl_digest = sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
        body: dict[str, object] = {
            **case,
            "id": index,
            "rtl_sha256": rtl_digest,
            "harness_sha256": "5" * 64,
        }
        _write_json(
            ecp5 / f"{index:04d}.json",
            {
                **body,
                "resources": {"TRELLIS_COMB": width, "TRELLIS_FF": 0, "DP16KD": 0, "MULT18X18D": 0},
                "capacity": {
                    "TRELLIS_COMB": 24_288,
                    "TRELLIS_FF": 24_288,
                    "DP16KD": 56,
                    "MULT18X18D": 28,
                },
                "routes": [
                    {
                        "seed": seed,
                        "clock": {"constraint": 100, "achieved": 1_000.0 / width},
                        "report_sha256": "6" * 64,
                    }
                    for seed in (1, 2, 3)
                ],
            },
        )
        for profile in profiles:
            vivado_rows[zynq / f"{profile[0]}_{index:04d}.json"] = {
                **body,
                "device": profile,
                "resources": {"luts": width, "registers": 0, "bram36_tiles": 0, "dsps": 0},
                "route": {
                    "version": "2025.2",
                    "clock_site": f"{profile[2]}_X0Y0",
                    "path": "present",
                    "requirement_ns": 10.0,
                    "slack_ns": 10.0 - width / 2,
                },
                "effective_period_ns": width / 2,
            }
    return vivado_rows


def _synapse_case(length: int, role: str) -> dict[str, object]:
    """Describe one synapse length in the authored plan."""
    return {
        "name": f"{role}_synapse_{length}",
        "family": "synapse",
        "parameters": {"stream_length": length},
        "role": role,
    }


def _dense_case(inputs: int, neurons: int, width: int, role: str) -> dict[str, object]:
    """Describe one Dense design in the authored plan."""
    return {
        "name": f"dense_{inputs}x{neurons}_w{width}",
        "family": "dense",
        "role": role,
        "weight_pattern": "fit",
        "parameters": {"n_inputs": inputs, "n_neurons": neurons, "data_width": width},
    }


@pytest.mark.parametrize(
    ("include_synapses", "include_dense"), [(False, False), (True, False), (False, True)]
)
def test_export_cli_checks_receipts_before_replacing_output(
    tmp_path: Path, include_synapses: bool, include_dense: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise full receipt-to-Rust export and preserve output on an incomplete run."""
    profiles = (
        ("xc7z020clg400-1", "zynq7:xc7z020clg400-1", "BUFGCTRL"),
        ("xczu3eg-sbva484-1-e", "zynq-ultrascale-plus:ZU3EG", "BUFGCE"),
    )
    word_cases: list[dict[str, object]] = [
        {
            "operator": "add",
            "data_width": width,
            "signed": False,
            "form": "ports",
            "constant_bits": None,
            "role": role,
        }
        for width, role in ((8, "fit"), (16, "fit"), (12, "held_width"))
    ]
    structural = (
        [_synapse_case(length, role) for length, role in ((64, "fit"), (256, "fit"), (128, "held"))]
        if include_synapses
        else []
    )
    if include_dense:
        structural = [
            _dense_case(inputs, neurons, width, "fit")
            for inputs, neurons, width in (
                (2, 2, 12),
                (4, 2, 12),
                (2, 4, 12),
                (4, 4, 12),
                (2, 2, 16),
            )
        ] + [_dense_case(4, 3, 14, "held")]
    cases = [{**row, "kind": "structural"} for row in structural] + [
        {**row, "kind": "word"} for row in word_cases
    ]
    corpus = tmp_path / "designs.json"
    corpus_contents: dict[str, object] = {
        "designs": structural,
        "word_calibration": {"cases": word_cases},
    }
    _write_json(corpus, corpus_contents)
    zynq = tmp_path / "zynq-observations"
    zynq.mkdir()
    source = StudySource("1" * 40, "2" * 64, 100)
    ecp5_part = "LFE5U-25F-CABGA381-6"
    corpus_sha256 = sha256(corpus.read_bytes()).hexdigest()
    plan = zynq / "selection.json"
    structural_names = [row["name"] for row in structural]
    selection: dict[str, object] = {
        "base": source.revision,
        "device_parts": profiles,
        "structural_cases": structural_names,
        "word_cases": word_cases,
    }
    _write_json(plan, selection)
    shared: dict[str, object] = {
        "base": source.revision,
        "engine_sha256": source.engine_sha256,
        "clock_mhz": 100,
        "refusals": 0,
    }
    _write_json(
        tmp_path / "ecp5-exact-run.json",
        {
            **shared,
            "device": ecp5_part,
            "seeds": [1, 2, 3],
            "corpus_sha256": corpus_sha256,
            "yosys_sha256": "3" * 64,
            "nextpnr_sha256": "4" * 64,
            "observations": len(cases),
            "missing_internal_clock": 0,
        },
    )
    _write_json(
        tmp_path / "zynq-exact-run.json",
        {
            **shared,
            "parts": profiles,
            "observations": len(cases) * len(profiles),
            "missing_internal_path": 0,
        },
    )
    vivado_rows = _write_control_rows(tmp_path, cases, profiles)
    output = tmp_path / "fpga_calibration_data.rs"
    output.write_text("previous artifact\n", encoding="utf-8")
    args = [
        "--root",
        str(tmp_path),
        "--corpus",
        str(corpus),
        "--output",
        str(output),
        "--source-revision",
        source.revision,
        "--engine-sha256",
        source.engine_sha256,
        "--corpus-sha256",
        corpus_sha256,
        "--yosys-sha256",
        "3" * 64,
        "--nextpnr-sha256",
        "4" * 64,
        "--vivado-plan-sha256",
        sha256(plan.read_bytes()).hexdigest(),
    ]
    with pytest.raises(SystemExit) as incomplete:
        export_main(args)
    assert incomplete.value.code == 2
    assert output.read_text(encoding="utf-8") == "previous artifact\n"
    for path, row in vivado_rows.items():
        _write_json(path, row)
    if include_synapses:
        with pytest.raises(SystemExit) as missing_plan:
            export_main(args)
        assert missing_plan.value.code == 2
        assert output.read_text(encoding="utf-8") == "previous artifact\n"
        _complete_synapse_control(tmp_path, args, profiles, source, capsys)
        _complete_timing_floor_control(tmp_path, args, profiles[1], source, capsys)
    assert export_main(args) == 0
    generated = output.read_text(encoding="utf-8")
    if include_dense:
        _complete_dense_control(tmp_path, output, args, source, capsys)
        generated = output.read_text(encoding="utf-8")
    for device in ("Ecp5", "Zynq7000", "ZynqUltraScalePlus"):
        assert f"CalibrationDevice::{device}" in generated
    if include_synapses:
        assert generated.count("synapse_shape(115, true)") == 3
        assert generated.count("synapse_shape(301, true)") == 1
        assert generated.count("division_timing_floor_ns: Some(4.8)") == 1
    else:
        _assert_export_refuses(
            [*args, "--synapse-plan-sha256", "8" * 64],
            output,
            generated,
            "A synapse supplement requires original synapse designs",
            capsys,
        )
    _assert_export_refuses(
        [
            *args,
            "--dense-supplement",
            str(tmp_path / "missing-dense-supplement"),
            "8" * 64,
            "9" * 64,
        ],
        output,
        generated,
        "missing-dense-supplement",
        capsys,
    )
    _write_json(plan, {"device_parts": []})
    with pytest.raises(SystemExit) as mismatch:
        export_main(args)
    assert mismatch.value.code == 2
    assert output.read_text(encoding="utf-8") == generated

    if include_synapses:
        bad_selections = (
            ({"base": "9" * 40}, "selection describes a different source or devices"),
            ({"structural_cases": [1]}, "structural selection must name its corpus designs"),
            ({"structural_cases": ["missing_design"]}, "absent or repeated structural design"),
            (
                {"structural_cases": [*structural_names, structural_names[0]]},
                "absent or repeated structural design",
            ),
            (
                {"word_cases": [*word_cases, {**word_cases[0], "data_width": 13}]},
                "absent or repeated word design",
            ),
            (
                {"word_cases": [*word_cases, word_cases[0]]},
                "absent or repeated word design",
            ),
        )
        digest_index = args.index("--vivado-plan-sha256") + 1
        options = args.copy()
        for updated, reason in bad_selections:
            _write_json(plan, {**selection, **updated})
            options[digest_index] = sha256(plan.read_bytes()).hexdigest()
            _assert_export_refuses(options, output, generated, reason, capsys)
        _write_json(plan, selection)
        options = args.copy()
        digest_index = args.index("--corpus-sha256") + 1
        for changed_corpus, reason in (
            ({"designs": ["missing object"]}, "structural corpus must be an array of case objects"),
            ({"word_calibration": None}, "Calibration corpus lacks its word designs"),
            (
                {"designs": [*structural, structural[0]]},
                "Structural corpus has duplicate design labels",
            ),
        ):
            _write_json(corpus, {**corpus_contents, **changed_corpus})
            options[digest_index] = sha256(corpus.read_bytes()).hexdigest()
            _assert_export_refuses(options, output, generated, reason, capsys)


def test_dense_supplement_requires_new_geometries_and_exact_receipts(tmp_path: Path) -> None:
    """Bind both device buckets to distinct authored structural cases and exact bytes."""

    def case(inputs: int, role: str) -> dict[str, object]:
        return {"kind": "structural", **_dense_case(inputs, 8, 22, role)}

    source = StudySource("9" * 40, "8" * 64, 100)
    devices = _VIVADO_PROFILES
    original = {}
    original_cases = _write_control_rows(tmp_path, [case(3, "fit")], devices)
    for (part, _, _), (path, raw) in zip(devices, original_cases.items(), strict=True):
        _write_json(path, raw)
        original[part] = (vivado_observation(path, part=part, version="2025.2", clock_mhz=100),)
    directory = tmp_path / "dense"
    directory.mkdir()
    observations = directory / "observations"
    observations.mkdir()
    cases = [case(4, "fit"), case(5, "held_dense_supplement")]
    checks = _write_control_rows(directory, cases, devices)
    for path, raw in checks.items():
        _write_json(observations / path.name, raw)
    plan = directory / "plan.json"
    receipt = directory / "result.json"
    specification: dict[str, object] = {
        "base": source.revision,
        "clock_mhz": source.clock_mhz,
        "parts": devices,
        "inputs_sha256": {"native": source.engine_sha256},
        "cases": cases,
    }
    _write_json(plan, specification)
    plan_digest = sha256(plan.read_bytes()).hexdigest()
    digests = {path.name: sha256(path.read_bytes()).hexdigest() for path in observations.iterdir()}
    payload: dict[str, object] = {
        "plan_sha256": plan_digest,
        "observations": len(digests),
        "observations_sha256": digests,
    }
    _write_json(receipt, payload)
    pinned = sha256(receipt.read_bytes()).hexdigest()
    measured = _read_dense_cases(directory, plan_digest, pinned, source, original)
    fit, held = measured[devices[0][0]]
    assert dense_vivado_path_features(fit.case) == (1.0, 4.0, 8.0, 32.0, 176.0, 0.0, 3872.0)
    assert dense_vivado_path_features(held.case) == (1.0, 5.0, 8.0, 40.0, 176.0, 5832.0, 3872.0)
    for changes, message in (
        ({"inputs_sha256": {"native": "7" * 64}}, "differs from the source or device profiles"),
        ({"cases": [cases[0], case(5, "fit")]}, "needs separate fitting and held Dense designs"),
        ({"cases": [case(3, "fit"), cases[1]]}, "requires new geometries"),
    ):
        _write_json(plan, {**specification, **changes})
        with pytest.raises(ValueError, match=message):
            _read_dense_cases(
                directory, sha256(plan.read_bytes()).hexdigest(), pinned, source, original
            )
    _write_json(plan, specification)
    part = devices[0][0]
    fixture = directory / "zynq-observations"
    first = observations / f"{part}_0000.json"
    held_path = observations / f"{part}_0001.json"
    first_raw = checks[fixture / first.name]
    held_raw = checks[fixture / held_path.name]
    first.write_text(first.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its pinned SHA-256"):
        _read_dense_cases(directory, plan_digest, pinned, source, original)
    _write_json(first, first_raw)

    def read_changed_receipt(changes: dict[str, object], message: str) -> None:
        _write_json(receipt, {**payload, **changes})
        with pytest.raises(ValueError, match=message):
            _read_dense_cases(
                directory, plan_digest, sha256(receipt.read_bytes()).hexdigest(), source, original
            )

    read_changed_receipt({"observations": len(digests) - 1}, "receipt differs from its pinned plan")
    wrong_names = {name: digest for name, digest in digests.items() if name != first.name}
    wrong_names["unplanned.json"] = digests[first.name]
    read_changed_receipt({"observations_sha256": wrong_names}, "digest inventory differs")

    route = held_raw["route"]
    assert isinstance(route, dict)
    for row_changes, message in (
        ({"route": {**route, "path": "unavailable"}}, "incomplete Dense supplement measurement"),
        ({"rtl_sha256": first_raw["rtl_sha256"]}, "must emit distinct RTL"),
    ):
        _write_json(held_path, {**held_raw, **row_changes})
        updated = {**digests, held_path.name: sha256(held_path.read_bytes()).hexdigest()}
        read_changed_receipt({"observations_sha256": updated}, message)


def _complete_dense_control(
    root: Path,
    output: Path,
    args: list[str],
    source: StudySource,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify the complete Dense CLI path and atomic refusal of an underbound."""
    directory = root / "dense-supplement"
    directory.mkdir()
    observed = directory / "observations"
    observed.mkdir()
    cases = [
        _dense_case(5, 5, 22, "fit"),
        _dense_case(8, 3, 24, "fit"),
        _dense_case(7, 3, 26, "held_dense_supplement"),
    ]
    profiles = _VIVADO_PROFILES
    rows = _write_control_rows(
        directory, [{**case, "kind": "structural"} for case in cases], profiles
    )
    for path, row in rows.items():
        _write_json(observed / path.name, row)
    plan = directory / "plan.json"
    _write_json(
        plan,
        {
            "base": source.revision,
            "clock_mhz": source.clock_mhz,
            "parts": profiles,
            "inputs_sha256": {"native": source.engine_sha256},
            "cases": cases,
        },
    )
    plan_digest = sha256(plan.read_bytes()).hexdigest()
    receipt = directory / "result.json"

    def pinned() -> list[str]:
        _write_json(
            receipt,
            {
                "plan_sha256": plan_digest,
                "observations": len(rows),
                "observations_sha256": {
                    path.name: sha256((observed / path.name).read_bytes()).hexdigest()
                    for path in rows
                },
            },
        )
        return [
            *args,
            "--dense-supplement",
            str(directory),
            plan_digest,
            sha256(receipt.read_bytes()).hexdigest(),
        ]

    assert export_main(pinned()) == 0
    table = output.read_text(encoding="utf-8")
    assert table.count("dense_vivado_paths: true") == 2
    assert len(re.findall(r"dense_shape\(\s*7,\s*3,\s*26,", table)) == 2
    held = directory / "zynq-observations" / f"{profiles[0][0]}_0002.json"
    _write_json(
        observed / held.name,
        {
            **rows[held],
            "resources": {"luts": 999, "registers": 0, "bram36_tiles": 0, "dsps": 0},
        },
    )
    _assert_export_refuses(
        pinned(), output, table, "Calibration failed independent validation", capsys
    )


def _assert_export_refuses(
    args: list[str],
    output: Path,
    previous: str,
    reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Observe the CLI failure while checking that the prior table survives."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as invalid:
        export_main(args)
    assert invalid.value.code == 2
    assert reason in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == previous


def _complete_synapse_control(
    root: Path,
    args: list[str],
    profiles: tuple[tuple[str, str, str], ...],
    source: StudySource,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise the division-plan and measurement receipt checks through the CLI."""
    directory = root / "synapse-division-study"
    directory.mkdir()
    plan = directory / "plan.json"
    cases = [
        _synapse_case(length, role)
        for length, role in ((80, "fit"), (135, "fit"), (115, "held_division"))
    ]
    valid_plan: dict[str, object] = {
        "schema_version": 1,
        "source": source.revision,
        "clock_mhz": source.clock_mhz,
        "ecp5_seeds": [1, 2, 3],
        "margin": 1.2,
        "features": [
            "constant",
            "counter_bit_width",
            "non_power_of_two_divisor",
            "non_power_of_two_odd_factor_bit_width",
        ],
        "cases": cases,
    }
    output = root / "fpga_calibration_data.rs"
    previous = "previous artifact\n"
    lif = {**cases[2], "family": "lif", "parameters": {"data_width": 16}}
    for changed, reason in (
        ({"margin": 1.05}, "differs from the calibration protocol"),
        ({"cases": [*cases[:2], lif]}, "includes a different graph family"),
        (
            {"cases": [*cases[:2], _synapse_case(115, "fit")]},
            "needs separate fitting and independent designs",
        ),
        (
            {"cases": [*cases[:2], _synapse_case(80, "held_division")]},
            "repeats an original or new length",
        ),
        (
            {"cases": [*cases[:2], _synapse_case(512, "held_division")]},
            "division by non-power-of-two lengths",
        ),
    ):
        _write_json(plan, {**valid_plan, **changed})
        options = [*args, "--synapse-plan-sha256", sha256(plan.read_bytes()).hexdigest()]
        _assert_export_refuses(options, output, previous, reason, capsys)

    _write_json(plan, valid_plan)
    digest = sha256(plan.read_bytes()).hexdigest()
    args.extend(["--synapse-plan-sha256", digest])
    vivado_rows = _write_control_rows(
        directory, [{**case, "kind": "structural"} for case in cases], profiles
    )
    for path, row in vivado_rows.items():
        _write_json(path, row)
    receipt = {"base": source.revision, "clock_mhz": source.clock_mhz, "plan_sha256": digest}
    _write_json(directory / "ecp5-receipt.json", {**receipt, "measurements": len(cases)})
    native_receipt = directory / "zynq-receipt.json"
    complete = len(profiles) * len(cases)
    _write_json(native_receipt, {**receipt, "measurements": complete - 1})
    _assert_export_refuses(args, output, previous, "receipt differs from its pinned plan", capsys)
    _write_json(native_receipt, {**receipt, "measurements": complete})
    path = next(iter(vivado_rows))
    row = vivado_rows[path]
    _write_json(path, {**row, "error": "placement failed"})
    _assert_export_refuses(
        args, output, previous, "incomplete synapse supplement measurement", capsys
    )
    _write_json(path, row)


def _complete_timing_floor_control(
    root: Path,
    args: list[str],
    profile: tuple[str, str, str],
    source: StudySource,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refuse invalid fresh holdouts even when their digests match."""
    directory = root / "zynq-timing-floor-study"
    directory.mkdir()
    plan = directory / "plan.json"
    cases = [_synapse_case(length, "held_timing_floor") for length in range(301, 324, 2)]
    valid_plan: dict[str, object] = {
        "schema_version": 1,
        "source": source.revision,
        "clock_mhz": source.clock_mhz,
        "part": profile[0],
        "tool_version": "2025.2",
        "cases": cases,
    }
    rows = _write_control_rows(
        directory, [{**case, "kind": "structural"} for case in cases], (profile,)
    )
    for path, row in rows.items():
        _write_json(path, row)
    receipt = directory / "zynq-receipt.json"

    def pinned_options(**changes: object) -> list[str]:
        plan_digest = sha256(plan.read_bytes()).hexdigest()
        _write_json(
            receipt,
            {
                "base": source.revision,
                "clock_mhz": source.clock_mhz,
                "part": profile[0],
                "plan_sha256": plan_digest,
                "measurements": len(cases),
                "observations_sha256": {
                    path.name: sha256(path.read_bytes()).hexdigest() for path in rows
                },
                **changes,
            },
        )
        return [
            "--timing-floor-plan-sha256",
            plan_digest,
            "--timing-floor-receipt-sha256",
            sha256(receipt.read_bytes()).hexdigest(),
        ]

    def refuse(options: list[str], reason: str) -> None:
        _assert_export_refuses(
            [*args, *options],
            root / "fpga_calibration_data.rs",
            "previous artifact\n",
            reason,
            capsys,
        )

    for plan_changes, reason in (
        ({"tool_version": "2024.2"}, "plan differs from the source or device"),
        ({"cases": cases[:-1]}, "requires twelve fresh independent synapse cases"),
        ({"cases": [*cases[:-1], cases[0]]}, "disjoint non-power-of-two lengths"),
        (
            {"cases": [*cases[:-1], _synapse_case(128, "held_timing_floor")]},
            "disjoint non-power-of-two lengths",
        ),
    ):
        _write_json(plan, {**valid_plan, **plan_changes})
        refuse(pinned_options(), reason)

    _write_json(plan, valid_plan)
    path, other = list(rows)[:2]
    row = rows[path]
    route = row["route"]
    assert isinstance(route, dict)
    refuse(
        pinned_options(observations_sha256={}),
        "Vivado timing holdout receipt differs from its pinned plan",
    )
    intact = pinned_options()
    refuse(intact[:2], "requires both plan and receipt digests")
    _write_json(path, {**row, "role": "fit"})
    refuse(intact, "does not match its pinned SHA-256")
    for row_changes, reason in (
        ({"device": [*profile[:2], "BUFGCTRL"]}, "used a different device profile"),
        ({"route": {**route, "path": "unavailable"}}, "lacks a routed timing holdout result"),
        ({"rtl_sha256": rows[other]["rtl_sha256"]}, "must emit distinct RTL"),
        (
            {"resources": {"luts": 999, "registers": 0, "bram36_tiles": 0, "dsps": 0}},
            "Calibration failed independent validation",
        ),
    ):
        _write_json(path, {**row, **row_changes})
        refuse(pinned_options(), reason)

    _write_json(path, row)
    args.extend(pinned_options())
