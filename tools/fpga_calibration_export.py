# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA calibration export

"""Fit a verified device cohort and render the corresponding Rust model table."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from typing import Literal, cast

from tools.fpga_calibration_model import (
    CoveredShape,
    Envelope,
    GraphShape,
    ResourceEnvelopes,
    calibration_features,
    covered_shapes,
    dense_vivado_path_features,
    fit_internal_timing,
    fit_resource_envelopes,
    fit_synapse_division_timing,
)
from tools.fpga_calibration_observations import (
    Ecp5Study,
    Observation,
    StudySource,
    _case_identity,
    load_object,
    read_ecp5_study,
    read_synapse_supplement,
    read_vivado_dense_supplement,
    read_vivado_study,
    read_vivado_timing_holdouts,
)
from tools.header_year import settled_text

_DEVICES: dict[str, tuple[str, Literal[1, 2]]] = {
    "LFE5U-25F-CABGA381-6": ("Ecp5", 1),
    "xc7z020clg400-1": ("Zynq7000", 2),
    "xczu3eg-sbva484-1-e": ("ZynqUltraScalePlus", 2),
}
_FEATURE_COUNT = {"dense": 5, "lif": 3, "synapse": 4, "word_add": 2, "word_sub": 2}
_VIVADO_PROFILES = (
    ("xc7z020clg400-1", "zynq7:xc7z020clg400-1", "BUFGCTRL"),
    ("xczu3eg-sbva484-1-e", "zynq-ultrascale-plus:ZU3EG", "BUFGCE"),
)
_WORD_FIELDS = ("data_width", "operator", "signed", "form", "constant_bits", "role")
_ECP5_TOOLCHAIN = "Yosys 0.70+post and nextpnr-ecp5 0.6-3build5"
_VIVADO_VERSION = "2025.2"
_ZYNQ_TIMING_FLOOR_PROFILE = _VIVADO_PROFILES[1]
_MARGIN = 1.20
_SYNAPSE_FEATURES = [
    "constant",
    "counter_bit_width",
    "non_power_of_two_divisor",
    "non_power_of_two_odd_factor_bit_width",
]

_HEADER = """// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Validated FPGA calibration data

//! Generated FPGA fit coefficients and measured graph coverage.

"""


@dataclass(frozen=True, slots=True)
class FittedCalibration:
    """One graph family's validated fit and explicit runtime coverage."""

    part: str
    toolchain: str
    reference_clock_mhz: int
    resources: ResourceEnvelopes
    timing: Envelope | None
    shapes: tuple[CoveredShape, ...]
    division_timing_floor_ns: float | None = None
    dense_vivado_paths: bool = False


def fit_calibration(
    observations: Sequence[Observation],
    *,
    part: str,
    toolchain: str,
    reference_clock_mhz: int,
    resource_margin: float,
    timing_margin: float,
    use_synapse_timing_floor: bool = False,
    use_dense_vivado_paths: bool = False,
) -> FittedCalibration:
    """Fit one device and graph family from the verified study readers."""
    families = {row.case.family for row in observations}
    _feature_width(families)
    _, memory_units = _device(part)
    if use_dense_vivado_paths and (families != {"dense"} or memory_units != 2):
        raise ValueError("Dense Vivado path features require a Vivado Dense cohort")
    path_features = dense_vivado_path_features if use_dense_vivado_paths else calibration_features
    resources = fit_resource_envelopes(
        observations,
        memory_units_per_block=memory_units,
        margin=resource_margin,
        logic_features=path_features,
    )
    timing: Envelope | None
    floor = None
    if use_synapse_timing_floor:
        timing, floor = fit_synapse_division_timing(observations, margin=timing_margin)
    else:
        timing = fit_internal_timing(observations, margin=timing_margin, features=path_features)
    return FittedCalibration(
        part,
        toolchain,
        reference_clock_mhz,
        resources,
        timing,
        covered_shapes(observations, timing=timing),
        floor,
        use_dense_vivado_paths,
    )


def _device(part: str) -> tuple[str, Literal[1, 2]]:
    if part not in _DEVICES:
        raise ValueError(f"No FPGA calibration device for {part!r}")
    return _DEVICES[part]


def _feature_width(families: set[str]) -> int:
    if len(families) != 1:
        raise ValueError("A fit must contain exactly one graph family")
    (family,) = families
    if family not in _FEATURE_COUNT:
        raise ValueError(f"Unsupported calibration graph family {family!r}")
    return _FEATURE_COUNT[family]


def _shape_key(shape: GraphShape) -> tuple[str, tuple[int, ...], str, int, int, bytes]:
    return (
        shape.family,
        shape.geometry,
        shape.operand_form or "",
        -1 if shape.signed is None else int(shape.signed),
        -1 if shape.constant_bits is None else shape.constant_bits,
        shape.dense_weight_digest or b"",
    )


def _shape_expression(shape: GraphShape, *, has_internal_path: bool) -> str:
    if any(dimension <= 0 for dimension in shape.geometry):
        raise ValueError("Graph geometry must be positive")
    timed = str(has_internal_path).lower()
    if shape.family == "dense":
        inputs, neurons, width = shape.geometry
        digest = shape.dense_weight_digest
        if digest is None or len(digest) != 32:
            raise ValueError("A measured dense block needs its encoded weight digest")
        return f"dense_shape({inputs}, {neurons}, {width}, {list(digest)}, {timed})"
    if shape.family == "lif":
        (width,) = shape.geometry
        return f"lif_shape({width}, {timed})"
    if shape.family == "synapse":
        (length,) = shape.geometry
        return f"synapse_shape({length}, {timed})"
    if shape.family not in {"word_add", "word_sub"} or shape.signed is None:
        raise ValueError(f"Unsupported graph shape {shape.family!r}")
    return _word_expression(shape, timed)


def _word_expression(shape: GraphShape, timed: str) -> str:
    (width,) = shape.geometry
    bits = shape.constant_bits
    operator = "Add" if shape.family == "word_add" else "Sub"
    if shape.operand_form in {"ports", "alias"} and bits is None:
        operands = "DistinctPorts" if shape.operand_form == "ports" else "SamePort"
    elif (
        shape.operand_form in {"lhs", "rhs"}
        and bits is not None
        and 0 <= bits < (1 << min(width, 64))
    ):
        side = "Left" if shape.operand_form == "lhs" else "Right"
        operands = f"Constant{side}({bits})"
    else:
        raise ValueError("Word shape has an invalid operand identity")
    return f"word_shape(WordBinaryOp::{operator}, {width}, {str(shape.signed).lower()}, {operands}, {timed})"


def _coefficients(envelope: Envelope, width: int) -> str:
    values = envelope.coefficients
    if (
        len(values) != width
        or envelope.fit_count < width
        or envelope.validation_count < 1
        or any(not math.isfinite(value) or value < 0 for value in values)
    ):
        raise ValueError("An envelope lacks valid independent calibration coefficients")
    return "&[" + ", ".join(repr(float(value)) for value in values) + "]"


def _render_block(calibration: FittedCalibration) -> str:
    device, memory_units = _device(calibration.part)
    memory = "Block" if memory_units == 1 else "HalfBlock"
    if calibration.resources.memory_units_per_block != memory_units:
        raise ValueError("Fit uses a different memory unit from its device")
    width = _feature_width({item.graph.family for item in calibration.shapes})
    path_width = width + 2 if calibration.dense_vivado_paths else width
    if not 0 < calibration.reference_clock_mhz <= 4_294_967_295:
        raise ValueError("Reference clock must be a positive 32-bit integer")
    if not calibration.toolchain or any(
        not 32 <= ord(char) <= 126 for char in calibration.toolchain
    ):
        raise ValueError("Toolchain provenance must be printable ASCII")
    estimates = calibration.resources
    timing = calibration.timing
    floor = calibration.division_timing_floor_ns
    if floor is not None and (
        timing is None
        or not math.isfinite(floor)
        or floor <= 0
        or {item.graph.family for item in calibration.shapes} != {"synapse"}
    ):
        raise ValueError("A constant-division timing floor requires validated synapse timing")
    lines = [
        "    TargetCalibration {",
        f"        device: CalibrationDevice::{device},",
        f"        toolchain: {json.dumps(calibration.toolchain)},",
        f"        dense_vivado_paths: {str(calibration.dense_vivado_paths).lower()},",
        (
            "        division_timing_floor_ns: None,"
            if floor is None
            else f"        division_timing_floor_ns: Some({float(floor)!r}),"
        ),
        "        shapes: &[",
    ]
    for case in sorted(calibration.shapes, key=lambda item: _shape_key(item.graph)):
        if case.has_internal_path and timing is None:
            raise ValueError("A timed graph has no validated internal path model")
        expression = _shape_expression(case.graph, has_internal_path=case.has_internal_path)
        lines.append(f"            {expression},")
    lines.extend(
        [
            "        ],",
            "        model: FpgaCalibrationModel {",
            f"            memory_unit: MemoryUnit::{memory},",
            f"            reference_clock_mhz: {calibration.reference_clock_mhz},",
            f"            logic: {_coefficients(estimates.logic, path_width)},",
            f"            registers: {_coefficients(estimates.registers, width)},",
            f"            memory_units: {_coefficients(estimates.memory_units, width)},",
            f"            dsps: {_coefficients(estimates.dsps, width)},",
            (
                "            internal_period_ns: None,"
                if timing is None
                else f"            internal_period_ns: Some({_coefficients(timing, path_width)}),"
            ),
            "        },",
            "    },",
        ]
    )
    return "\n".join(lines)


def render_calibrations(calibrations: Sequence[FittedCalibration]) -> str:
    """Render a deterministic Rust table with a single fit per covered shape."""
    if not calibrations or any(not entry.shapes for entry in calibrations):
        raise ValueError("Calibration export requires covered graph shapes")
    included: set[tuple[str, GraphShape]] = set()
    for entry in calibrations:
        for case in entry.shapes:
            key = (entry.part, case.graph)
            if key in included:
                raise ValueError("A device's calibrated runtime shape is duplicated")
            included.add(key)
    sorted_entries = sorted(
        calibrations,
        key=lambda entry: (entry.part, min(_shape_key(case.graph) for case in entry.shapes)),
    )
    families = {
        "word" if shape.family.startswith("word_") else shape.family for _, shape in included
    }
    constructors = ", ".join(f"{family}_shape" for family in sorted(families))
    domain_types = (
        "{CalibrationDevice, WordOperands::*}" if "word" in families else "CalibrationDevice"
    )
    imports = [
        f"use super::fpga_calibration_domain::{domain_types};",
        "use super::fpga_calibration_model::{FpgaCalibrationModel, MemoryUnit};",
        f"use super::fpga_calibration_report::{{{constructors}, TargetCalibration}};",
    ]
    if "word" in families:
        imports.append("use super::word::WordBinaryOp;")
    start = (
        "\n".join(imports)
        + "\n\npub(super) static CALIBRATIONS: &[TargetCalibration<'static>] = &[\n"
    )
    return _HEADER + start + "\n".join(_render_block(entry) for entry in sorted_entries) + "\n];\n"


def _case_rows(value: object, name: str) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list) or not all(
        isinstance(row, dict) and all(isinstance(key, str) for key in row) for row in value
    ):
        raise ValueError(f"{name} must be an array of case objects")
    return tuple(cast(Sequence[Mapping[str, object]], value))


def _planned_cases(
    corpus: Path,
    selection: Path,
    expected: Ecp5Study,
    vivado_plan_sha256: str,
) -> tuple[tuple[Mapping[str, object], ...], tuple[Mapping[str, object], ...]]:
    source = load_object(corpus, expected_sha256=expected.corpus_sha256)
    structural = _case_rows(source.get("designs"), "structural corpus")
    word_section = source.get("word_calibration")
    if not isinstance(word_section, dict):
        raise ValueError("Calibration corpus lacks its word designs")
    word = _case_rows(word_section.get("cases"), "word corpus")
    design_by_name = {case.get("name"): case for case in structural}
    if len(design_by_name) != len(structural):
        raise ValueError("Structural corpus has duplicate design labels")
    chosen = load_object(selection, expected_sha256=vivado_plan_sha256)
    if chosen.get("base") != expected.source.revision or chosen.get("device_parts") != [
        list(profile) for profile in _VIVADO_PROFILES
    ]:
        raise ValueError("Vivado selection describes a different source or devices")
    names = chosen.get("structural_cases")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Vivado structural selection must name its corpus designs")
    if len(names) != len(set(names)) or any(name not in design_by_name for name in names):
        raise ValueError("Vivado names an absent or repeated structural design")
    selected_words = _case_rows(chosen.get("word_cases"), "Vivado word selection")
    word_keys = {tuple(row[field] for field in _WORD_FIELDS) for row in word}
    selected_keys = {tuple(row[field] for field in _WORD_FIELDS) for row in selected_words}
    if len(selected_keys) != len(selected_words) or not selected_keys <= word_keys:
        raise ValueError("Vivado names an absent or repeated word design")
    return (
        tuple({"kind": "structural", **row} for row in structural)
        + tuple({"kind": "word", **row} for row in word),
        tuple({"kind": "structural", **design_by_name[name]} for name in names)
        + tuple({"kind": "word", **row} for row in selected_words),
    )


def _synapse_supplement_cases(
    plan: Path, expected: Ecp5Study, digest: str, original_lengths: set[int]
) -> tuple[Mapping[str, object], ...]:
    source = load_object(plan, expected_sha256=digest)
    if (
        source.get("schema_version") != 1
        or source.get("source") != expected.source.revision
        or source.get("clock_mhz") != expected.source.clock_mhz
        or source.get("ecp5_seeds") != list(expected.seeds)
        or source.get("margin") != _MARGIN
        or source.get("features") != _SYNAPSE_FEATURES
    ):
        raise ValueError("Synapse supplement plan differs from the calibration protocol")
    cases = tuple(
        {**row, "kind": "structural"}
        for row in _case_rows(source.get("cases"), "synapse supplement")
    )
    identities = tuple(_case_identity(row) for row in cases)
    if any(case.family != "synapse" for case in identities):
        raise ValueError("Synapse supplement includes a different graph family")
    if {case.role for case in identities} != {"fit", "held_division"}:
        raise ValueError("Synapse supplement needs separate fitting and independent designs")
    lengths = {case.geometry[0] for case in identities}
    if len(lengths) != len(cases) or lengths & original_lengths:
        raise ValueError("Synapse supplement repeats an original or new length")
    if any(length & (length - 1) == 0 for length in lengths):
        raise ValueError("Synapse supplement must exercise division by non-power-of-two lengths")
    return cases


def _read_dense_cases(
    directory: Path,
    plan_sha256: str,
    receipt_sha256: str,
    source: StudySource,
    original: Mapping[str, tuple[Observation, ...]],
) -> dict[str, tuple[Observation, ...]]:
    plan = load_object(directory / "plan.json", expected_sha256=plan_sha256)
    inputs = plan.get("inputs_sha256")
    if (
        plan.get("base") != source.revision
        or plan.get("clock_mhz") != source.clock_mhz
        or plan.get("parts") != [list(profile) for profile in _VIVADO_PROFILES]
        or not isinstance(inputs, dict)
        or source.engine_sha256 not in inputs.values()
    ):
        raise ValueError("Vivado Dense plan differs from the source or device profiles")
    rows = _case_rows(plan.get("cases"), "Vivado Dense supplement")
    cases = tuple({**row, "kind": "structural"} for row in rows)
    identities = tuple(_case_identity(row) for row in cases)
    if any(case.family != "dense" for case in identities) or {case.role for case in identities} != {
        "fit",
        "held_dense_supplement",
    }:
        raise ValueError("Vivado Dense supplement needs separate fitting and held Dense designs")
    geometry = {case.geometry for case in identities}
    dense_by_part = {
        part: tuple(row for row in rows if row.case.family == "dense")
        for part, rows in original.items()
    }
    original_geometry = {row.case.geometry for rows in dense_by_part.values() for row in rows}
    if (
        not all(dense_by_part.values())
        or len(geometry) != len(cases)
        or geometry & original_geometry
    ):
        raise ValueError("Vivado Dense supplement requires new geometries beside the primary study")
    fresh = read_vivado_dense_supplement(
        directory,
        cases,
        source=source,
        plan_sha256=plan_sha256,
        receipt_sha256=receipt_sha256,
        device_profiles=_VIVADO_PROFILES,
        version=_VIVADO_VERSION,
    )
    for part, measurements in fresh.items():
        logic = {row.logic_sha256 for row in measurements}
        if len(logic) != len(measurements) or logic & {
            row.logic_sha256 for row in dense_by_part[part]
        }:
            raise ValueError("Vivado Dense supplement must emit distinct RTL")
    return fresh


def export_studies(
    root: Path,
    corpus: Path,
    *,
    expected_ecp5: Ecp5Study,
    vivado_plan_sha256: str,
    synapse_plan_sha256: str | None = None,
    timing_floor_plan_sha256: str | None = None,
    timing_floor_receipt_sha256: str | None = None,
    dense_supplement: tuple[Path, str, str] | None = None,
) -> str:
    """Read both complete studies and render all independently validated families."""
    vivado_directory = root / "zynq-observations"
    ecp5_plan, vivado_plan = _planned_cases(
        corpus, vivado_directory / "selection.json", expected_ecp5, vivado_plan_sha256
    )
    ecp5_rows = read_ecp5_study(root / "ecp5-observations", ecp5_plan, expected=expected_ecp5)
    vivado_rows = read_vivado_study(
        vivado_directory,
        vivado_plan,
        source=expected_ecp5.source,
        device_profiles=_VIVADO_PROFILES,
        version=_VIVADO_VERSION,
    )
    studies = [(expected_ecp5.part, _ECP5_TOOLCHAIN, ecp5_rows)]
    supplemental_dense = (
        {}
        if dense_supplement is None
        else _read_dense_cases(*dense_supplement, expected_ecp5.source, vivado_rows)
    )
    studies.extend((part, f"Vivado {_VIVADO_VERSION}", rows) for part, rows in vivado_rows.items())
    original_lengths = {
        row.case.geometry[0]
        for _, _, rows in studies
        for row in rows
        if row.case.family == "synapse"
    }
    if original_lengths:
        if synapse_plan_sha256 is None:
            raise ValueError("Synapse calibration requires its pinned division supplement")
        supplement = root / "synapse-division-study"
        additional_cases = _synapse_supplement_cases(
            supplement / "plan.json", expected_ecp5, synapse_plan_sha256, original_lengths
        )
        additional = read_synapse_supplement(
            supplement,
            additional_cases,
            expected=expected_ecp5,
            plan_sha256=synapse_plan_sha256,
            device_profiles=_VIVADO_PROFILES,
            version=_VIVADO_VERSION,
        )
        studies = [(part, toolchain, rows + additional[part]) for part, toolchain, rows in studies]
    elif synapse_plan_sha256 is not None:
        raise ValueError("A synapse supplement requires original synapse designs")
    if (timing_floor_plan_sha256 is None) != (timing_floor_receipt_sha256 is None):
        raise ValueError("Vivado timing validation requires both plan and receipt digests")
    fresh: tuple[Observation, ...] = ()
    if timing_floor_plan_sha256 is not None and timing_floor_receipt_sha256 is not None:
        fresh = _read_timing_floor_cases(
            root / "zynq-timing-floor-study",
            expected_ecp5.source,
            timing_floor_plan_sha256,
            timing_floor_receipt_sha256,
            tuple(row for _, _, rows in studies for row in rows if row.case.family == "synapse"),
        )
    models: list[FittedCalibration] = []
    failures: list[str] = []
    for part, toolchain, rows in studies:
        by_family: dict[str, list[Observation]] = {}
        for row in rows:
            by_family.setdefault(row.case.family, []).append(row)
        for family, cohort in sorted(by_family.items()):
            try:
                use_floor = (
                    bool(fresh) and part == _ZYNQ_TIMING_FLOOR_PROFILE[0] and family == "synapse"
                )
                additional_dense = supplemental_dense.get(part, ()) if family == "dense" else ()
                models.append(
                    fit_calibration(
                        (*cohort, *(fresh if use_floor else additional_dense)),
                        part=part,
                        toolchain=toolchain,
                        reference_clock_mhz=expected_ecp5.source.clock_mhz,
                        resource_margin=_MARGIN,
                        timing_margin=_MARGIN,
                        use_synapse_timing_floor=use_floor,
                        use_dense_vivado_paths=bool(additional_dense),
                    )
                )
            except ValueError as error:
                failures.append(f"{part} {family}: {error}")
    if failures:
        raise ValueError("Calibration failed independent validation\n" + "\n".join(failures))
    return render_calibrations(models)


def _read_timing_floor_cases(
    directory: Path,
    source: StudySource,
    plan_digest: str,
    receipt_digest: str,
    original: Sequence[Observation],
) -> tuple[Observation, ...]:
    plan = load_object(directory / "plan.json", expected_sha256=plan_digest)
    part = _ZYNQ_TIMING_FLOOR_PROFILE[0]
    if (
        not original
        or plan.get("schema_version") != 1
        or plan.get("source") != source.revision
        or plan.get("clock_mhz") != source.clock_mhz
        or plan.get("part") != part
        or plan.get("tool_version") != _VIVADO_VERSION
    ):
        raise ValueError("Vivado timing holdout plan differs from the source or device")
    cases = tuple(
        {**row, "kind": "structural"}
        for row in _case_rows(plan.get("cases"), "Vivado timing holdouts")
    )
    identities = tuple(_case_identity(row) for row in cases)
    if len(identities) != 12 or any(
        case.family != "synapse" or case.role != "held_timing_floor" for case in identities
    ):
        raise ValueError("The timing floor requires twelve fresh independent synapse cases")
    lengths = {case.geometry[0] for case in identities}
    if (
        len(lengths) != len(identities)
        or lengths & {row.case.geometry[0] for row in original}
        or any(length & (length - 1) == 0 for length in lengths)
    ):
        raise ValueError("Vivado timing holdouts must use disjoint non-power-of-two lengths")
    rows = read_vivado_timing_holdouts(
        directory,
        cases,
        source=source,
        plan_sha256=plan_digest,
        receipt_sha256=receipt_digest,
        device_profile=_ZYNQ_TIMING_FLOOR_PROFILE,
        version=_VIVADO_VERSION,
    )
    new_rtl = {row.logic_sha256 for row in rows}
    if len(new_rtl) != len(rows) or new_rtl & {row.logic_sha256 for row in original}:
        raise ValueError("Vivado timing holdouts must emit distinct RTL")
    return rows


def _write_formatted_table(output: Path, source: str) -> None:
    formatted = subprocess.run(
        ["rustfmt", "--edition", "2021", "--emit", "stdout"],
        input=source,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(settled_text(formatted, output))
            stream.close()
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Export a Rust calibration table through the verified study entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Native study artifact directory")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--yosys-sha256", required=True)
    parser.add_argument("--nextpnr-sha256", required=True)
    parser.add_argument("--vivado-plan-sha256", required=True)
    parser.add_argument(
        "--synapse-plan-sha256",
        help="Pinned plan for the required division measurements when fitting synapses",
    )
    parser.add_argument("--timing-floor-plan-sha256", help="Pinned independent Vivado timing plan")
    parser.add_argument(
        "--timing-floor-receipt-sha256", help="Pinned Vivado timing holdout receipt"
    )
    parser.add_argument(
        "--dense-supplement",
        nargs=3,
        metavar=("DIR", "PLAN_SHA256", "RECEIPT_SHA256"),
        help="Complete Vivado Dense supplement and independently pinned digests",
    )
    args = parser.parse_args(argv)
    source = StudySource(args.source_revision, args.engine_sha256, 100)
    expected = Ecp5Study(
        source,
        "LFE5U-25F-CABGA381-6",
        (1, 2, 3),
        args.corpus_sha256,
        args.yosys_sha256,
        args.nextpnr_sha256,
    )
    try:
        dense_supplement = None
        if args.dense_supplement is not None:
            directory, plan_sha256, receipt_sha256 = args.dense_supplement
            dense_supplement = (Path(directory), plan_sha256, receipt_sha256)
        rendered = export_studies(
            args.root,
            args.corpus,
            expected_ecp5=expected,
            vivado_plan_sha256=args.vivado_plan_sha256,
            synapse_plan_sha256=args.synapse_plan_sha256,
            timing_floor_plan_sha256=args.timing_floor_plan_sha256,
            timing_floor_receipt_sha256=args.timing_floor_receipt_sha256,
            dense_supplement=dense_supplement,
        )
        _write_formatted_table(args.output, rendered)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
