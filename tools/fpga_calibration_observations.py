# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA calibration observations

"""Read packed resource counts and constrained timing from native FPGA runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from typing import cast

_Object = Mapping[str, object]
_DIGEST = re.compile(r"[0-9a-f]{64}")
_STRUCTURAL_GEOMETRY: dict[str, tuple[str, ...]] = {
    "dense": ("n_inputs", "n_neurons", "data_width"),
    "lif": ("data_width",),
    "synapse": ("stream_length",),
}


def _dense_weights(pattern: str, name: str, count: int) -> list[float]:
    """Rebuild the exact constant weights authored in the calibration corpus."""
    if pattern == "fit":
        return [0.05 + 0.9 * ((i * 7) % 11) / 10 for i in range(count)]
    if pattern == "random":
        rng = random.Random(name)
        return [(1 + rng.randrange(256)) / 256 for _ in range(count)]
    if pattern == "folded":
        return [((i * 7) % 11 - 5) / 10 for i in range(count)]
    raise ValueError(f"Unknown calibration weight pattern {pattern!r}")


@dataclass(frozen=True, slots=True)
class ResourceCounts:
    """Implementation resource counts using the part's own units."""

    logic: int
    registers: int
    memory: float
    dsps: int


@dataclass(frozen=True, slots=True)
class CaseIdentity:
    """Authored design features and its fixed fitting or validation assignment."""

    family: str
    geometry: tuple[int, ...]
    role: str
    name: str | None
    weight_pattern: str | None
    form: str | None
    signed: bool | None
    constant_bits: int | None


@dataclass(frozen=True, slots=True)
class Observation:
    """One emitted design and the outcomes of its native measurements."""

    index: int
    case: CaseIdentity
    logic_sha256: str | None
    harness_sha256: str | None
    resources: ResourceCounts | None
    internal_period_ns: float | None
    error: str | None


@dataclass(frozen=True, slots=True)
class StudySource:
    """Expected compiler revision, native engine digest and reference constraint."""

    revision: str
    engine_sha256: str
    clock_mhz: int


@dataclass(frozen=True, slots=True)
class Ecp5Study:
    """Expected identity of one pinned Yosys and nextpnr study."""

    source: StudySource
    part: str
    seeds: tuple[int, ...]
    corpus_sha256: str
    yosys_sha256: str
    nextpnr_sha256: str


def load_object(path: Path, *, expected_sha256: str | None = None) -> _Object:
    """Read a JSON object, optionally requiring an independently pinned digest."""
    payload = path.read_bytes()
    if expected_sha256 is not None and sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name} does not match its pinned SHA-256")
    loaded: object = json.loads(payload.decode("utf-8"))
    return _object(loaded, str(path))


def _object(value: object, name: str) -> _Object:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return cast(_Object, value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _route_error(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("A native refusal must record a string error")
    error = value.strip()
    # subprocess.TimeoutExpired means the runner stopped the tool before it
    # produced a verdict. Do not admit it as a failed placement or route.
    if error.startswith("Command ") and " timed out after " in error:
        raise ValueError("A runner timeout must be retried before calibration")
    return error or "Native measurement failed without a diagnostic"


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _count(value: object, name: str) -> int:
    number = _number(value, name)
    if number < 0 or not number.is_integer():
        raise ValueError(f"{name} must be a non-negative integer")
    return int(number)


def _geometry_value(value: object, name: str) -> int:
    result = _count(value, name)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _geometry(row: _Object) -> tuple[str, tuple[int, ...], str | None, bool | None]:
    if row.get("kind") == "word":
        operator = _text(row.get("operator"), "operator")
        if operator not in {"add", "sub"}:
            raise ValueError(f"Unmeasured word operation {operator!r}")
        signed = row.get("signed")
        if not isinstance(signed, bool):
            raise ValueError("signed must be a Boolean")
        form = _text(row.get("form"), "word operand form")
        width = _geometry_value(row.get("data_width"), "data_width")
        if not 8 <= width <= 32:
            raise ValueError("Word width is outside the calibration corpus")
        return f"word_{operator}", (width,), form, signed
    if row.get("kind") != "structural":
        raise ValueError("Unknown FPGA observation kind")
    family = _text(row.get("family"), "family")
    if family not in _STRUCTURAL_GEOMETRY:
        raise ValueError(f"Unmeasured structural family {family!r}")
    parameters = _object(row.get("parameters"), "parameters")
    geometry = tuple(
        _geometry_value(parameters.get(key), key) for key in _STRUCTURAL_GEOMETRY[family]
    )
    return family, geometry, None, None


def _constant_bits(form: str | None, bits: object, geometry: tuple[int, ...]) -> int | None:
    if form is None or form in ("ports", "alias"):
        if bits is not None:
            raise ValueError("Observation has constant bits without a constant operand")
        return None
    if not form.startswith(("lhs_", "rhs_")):
        raise ValueError("A word constant must specify which operand it represents")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 0 <= bits < (1 << geometry[0]):
        raise ValueError("Word constant bits must be an integer between zero and the word mask")
    return bits


def _case_identity(row: _Object) -> CaseIdentity:
    family, geometry, form, signed = _geometry(row)
    return CaseIdentity(
        family=family,
        geometry=geometry,
        role=_text(row.get("role"), "role"),
        name=_text(row.get("name"), "design name") if form is None else None,
        weight_pattern=(
            _text(row.get("weight_pattern"), "dense weight pattern") if family == "dense" else None
        ),
        form=form,
        signed=signed,
        constant_bits=_constant_bits(form, row.get("constant_bits"), geometry),
    )


def ordered_observations(
    measurements: Iterable[Observation], planned_cases: Sequence[_Object]
) -> tuple[Observation, ...]:
    """Restore the planned order after checking that every case was attempted.

    Refusals and unavailable timing remain in the result. An omitted, repeated,
    or changed case raises an error before observations can constrain a model.
    """
    observed: dict[int, Observation] = {}
    for measurement in measurements:
        index = measurement.index
        if not 0 <= index < len(planned_cases):
            raise ValueError(f"Observation {index} is outside the planned case inventory")
        if index in observed:
            raise ValueError(f"Observation {index} is duplicated")
        if measurement.case != _case_identity(planned_cases[index]):
            raise ValueError(f"Observation {index} differs from the planned design or role")
        observed[index] = measurement
    if len(observed) != len(planned_cases):
        missing = sorted(set(range(len(planned_cases))).difference(observed))
        raise ValueError(f"Missing {len(missing)} observations, starting at index {missing[0]}")
    return tuple(observed[index] for index in range(len(planned_cases)))


def _digest(value: object, name: str, *, optional: bool) -> str | None:
    if value is None and optional:
        return None
    result = _text(value, name)
    if _DIGEST.fullmatch(result) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return result


def _observation(
    row: _Object,
    counts: ResourceCounts | None,
    period_ns: float | None,
    error: str | None,
) -> Observation:
    return Observation(
        index=_count(row.get("id"), "id"),
        case=_case_identity(row),
        logic_sha256=_digest(row.get("rtl_sha256"), "RTL", optional=error is not None),
        harness_sha256=_digest(row.get("harness_sha256"), "harness", optional=error is not None),
        resources=counts,
        internal_period_ns=period_ns,
        error=error,
    )


def _packed_counts(row: _Object) -> ResourceCounts | None:
    if row.get("resources") is None:
        return None
    used = _object(row["resources"], "ECP5 packed resources")
    capacity = _object(row.get("capacity"), "ECP5 part capacity")
    names = ("TRELLIS_COMB", "TRELLIS_FF", "DP16KD", "MULT18X18D")
    logic, registers, memory, dsps = (_count(used.get(name), name) for name in names)
    for name, value in zip(names, (logic, registers, memory, dsps), strict=True):
        if value > _geometry_value(capacity.get(name), f"{name} capacity"):
            raise ValueError(f"Packed {name} exceeds the reported device capacity")
    return ResourceCounts(logic, registers, float(memory), dsps)


def _ecp5_periods(value: object, expected_seeds: tuple[int, ...], clock_mhz: float) -> list[float]:
    if not isinstance(value, list):
        raise ValueError("ECP5 successful observation must carry its routes")
    seeds: list[int] = []
    periods: list[float] = []
    for entry in value:
        route = _object(entry, "route")
        seeds.append(_geometry_value(route.get("seed"), "route seed"))
        _digest(route.get("report_sha256"), "route report", optional=False)
        if route.get("clock") is None:
            continue
        clock = _object(route["clock"], "routed clock")
        if _number(clock.get("constraint"), "route clock") != clock_mhz:
            raise ValueError("nextpnr clock constraint differs from the calibration clock")
        frequency = _number(clock.get("achieved"), "achieved clock")
        if frequency <= 0:
            raise ValueError("nextpnr must report a positive achieved clock")
        periods.append(1_000.0 / frequency)
    if tuple(seeds) != expected_seeds:
        raise ValueError("ECP5 route seeds differ from the calibration manifest")
    return periods if len(periods) == len(seeds) else []


def ecp5_observation(path: Path, *, seeds: tuple[int, ...], clock_mhz: float) -> Observation:
    """Read one ECP5 pack-and-route observation at its recorded constraint.

    Counts come from core-only packing. Timing is available when every declared
    seed supplies an internal clock path through the wrapped design.
    """
    row = load_object(path)
    counts = _packed_counts(row)
    if "error" in row:
        return _observation(row, counts, None, _route_error(row["error"]))
    if counts is None:
        raise ValueError("ECP5 successful observation must carry packed counts")
    periods = _ecp5_periods(row.get("routes"), seeds, clock_mhz)
    return _observation(row, counts, max(periods, default=None), None)


def _vivado_counts(value: object) -> ResourceCounts:
    used = _object(value, "Vivado core utilisation")
    ram = _number(used.get("bram36_tiles"), "Block RAM tiles")
    if ram < 0 or not (2 * ram).is_integer():
        raise ValueError("Vivado Block RAM tiles must be counted in half-tile increments")
    return ResourceCounts(
        logic=_count(used.get("luts"), "CLB or Slice LUTs"),
        registers=_count(used.get("registers"), "CLB or Slice registers"),
        memory=ram,
        dsps=_count(used.get("dsps"), "DSPs"),
    )


def vivado_observation(path: Path, *, part: str, version: str, clock_mhz: float) -> Observation:
    """Read one Vivado utilisation and synchronous internal-path observation.

    The effective routed period is the required clock period minus setup slack.
    An unavailable path produces no timing value.
    """
    return _vivado_observation(load_object(path), part=part, version=version, clock_mhz=clock_mhz)


def _vivado_observation(
    row: _Object,
    *,
    part: str,
    version: str,
    clock_mhz: float,
    clock_primitive: str | None = None,
) -> Observation:
    device = row.get("device")
    if not isinstance(device, list) or len(device) != 3 or device[0] != part:
        raise ValueError("Vivado observation names a different device part")
    if "exit_status" in row:
        raise ValueError("Vivado ended before recording a native outcome")
    if "error" in row:
        return _observation(row, None, None, _route_error(row["error"]))
    counts = _vivado_counts(row.get("resources"))
    route = _object(row.get("route"), "Vivado route")
    if route.get("version") != version:
        raise ValueError("Vivado tool version differs from the calibration manifest")
    clock_site = _text(route.get("clock_site"), "clock site")
    if clock_primitive is not None and not clock_site.startswith(f"{clock_primitive}_X"):
        raise ValueError("Vivado route used a different clock site type")
    if route.get("path") == "unavailable":
        return _observation(row, counts, None, None)
    if route.get("path") != "present" or clock_mhz <= 0:
        raise ValueError("Invalid Vivado synchronous path disposition or target clock")
    requirement = _number(route.get("requirement_ns"), "path clock requirement")
    if not math.isclose(requirement, 1_000.0 / clock_mhz, abs_tol=0.0005):
        raise ValueError("Vivado path clock constraint differs from the calibration clock")
    period = requirement - _number(route.get("slack_ns"), "setup slack")
    recorded = _number(row.get("effective_period_ns"), "effective path period")
    if period <= 0 or not math.isclose(period, recorded, abs_tol=0.0005):
        raise ValueError("Vivado effective period does not agree with the route")
    return _observation(row, counts, period, None)


def _study_summary(path: Path, source: StudySource, observations: int) -> _Object:
    summary = load_object(path)
    if summary.get("base") != source.revision:
        raise ValueError("Study used a different compiler revision")
    if (
        _digest(summary.get("engine_sha256"), "native engine", optional=False)
        != source.engine_sha256
    ):
        raise ValueError("Study used a different native engine")
    if source.clock_mhz <= 0 or _count(summary.get("clock_mhz"), "clock") != source.clock_mhz:
        raise ValueError("Study used a different reference clock")
    if observations <= 0 or _count(summary.get("observations"), "observations") != observations:
        raise ValueError("Study receipt does not cover the planned number of observations")
    return summary


def _case_files(directory: Path, expected: set[str], *, metadata: set[str]) -> None:
    recorded = {path.name for path in directory.glob("*.json") if path.is_file()}
    if recorded - metadata != expected:
        raise ValueError("Study directory differs from its planned inventory")


def _check_outcomes(
    summary: _Object, rows: Sequence[Observation], *, missing_path_key: str
) -> None:
    refused = sum(row.error is not None for row in rows)
    untimed = sum(row.error is None and row.internal_period_ns is None for row in rows)
    if _count(summary.get("refusals"), "refusals") != refused:
        raise ValueError("Study refusal count disagrees with its observations")
    if _count(summary.get(missing_path_key), "missing paths") != untimed:
        raise ValueError("Study untimed count disagrees with its observations")


def read_ecp5_study(
    directory: Path, planned_cases: Sequence[_Object], *, expected: Ecp5Study
) -> tuple[Observation, ...]:
    """Read the complete ECP5 study after its pinned runtime produces the receipt."""
    if not expected.seeds or len(expected.seeds) != len(set(expected.seeds)):
        raise ValueError("ECP5 study must use distinct route seeds")
    length = len(planned_cases)
    summary = _study_summary(directory.parent / "ecp5-exact-run.json", expected.source, length)
    if summary.get("device") != expected.part or summary.get("seeds") != list(expected.seeds):
        raise ValueError("ECP5 study used a different part or different route seeds")
    for key, digest in (
        ("corpus_sha256", expected.corpus_sha256),
        ("yosys_sha256", expected.yosys_sha256),
        ("nextpnr_sha256", expected.nextpnr_sha256),
    ):
        if _digest(summary.get(key), key, optional=False) != digest:
            raise ValueError(f"ECP5 study has a different {key}")
    rows = _read_ecp5_rows(directory, planned_cases, expected=expected)
    _check_outcomes(summary, rows, missing_path_key="missing_internal_clock")
    return rows


def _read_ecp5_rows(
    directory: Path, planned_cases: Sequence[_Object], *, expected: Ecp5Study
) -> tuple[Observation, ...]:
    names = {f"{index:04d}.json" for index in range(len(planned_cases))}
    _case_files(directory, names, metadata=set())
    return ordered_observations(
        (
            ecp5_observation(
                directory / name, seeds=expected.seeds, clock_mhz=expected.source.clock_mhz
            )
            for name in sorted(names)
        ),
        planned_cases,
    )


def read_vivado_study(
    directory: Path,
    planned_cases: Sequence[_Object],
    *,
    source: StudySource,
    device_profiles: tuple[tuple[str, str, str], ...],
    version: str,
) -> dict[str, tuple[Observation, ...]]:
    """Read exact Vivado results for each planned device and clock primitive."""
    if len({profile[0] for profile in device_profiles}) != len(device_profiles):
        raise ValueError("Vivado study has repeated device parts")
    length = len(planned_cases)
    summary = _study_summary(
        directory.parent / "zynq-exact-run.json", source, observations=length * len(device_profiles)
    )
    if summary.get("parts") != [list(profile) for profile in device_profiles]:
        raise ValueError("Vivado study used a different device inventory")
    results = _read_vivado_rows(
        directory,
        planned_cases,
        source=source,
        device_profiles=device_profiles,
        version=version,
        metadata={"selection.json"},
    )
    total = tuple(row for rows in results.values() for row in rows)
    _check_outcomes(summary, total, missing_path_key="missing_internal_path")
    return results


def _read_vivado_rows(
    directory: Path,
    planned_cases: Sequence[_Object],
    *,
    source: StudySource,
    device_profiles: tuple[tuple[str, str, str], ...],
    version: str,
    metadata: set[str],
    file_digests: Mapping[str, str] | None = None,
) -> dict[str, tuple[Observation, ...]]:
    length = len(planned_cases)
    names = {
        f"{part}_{index:04d}.json" for part, _, _ in device_profiles for index in range(length)
    }
    _case_files(directory, names, metadata=metadata)
    if file_digests is not None and set(file_digests) != names:
        raise ValueError("Vivado receipt digest inventory differs from the planned cases")
    results: dict[str, tuple[Observation, ...]] = {}
    for profile in device_profiles:
        part = profile[0]
        rows = []
        for index in range(length):
            name = f"{part}_{index:04d}.json"
            digest = None if file_digests is None else file_digests[name]
            row = load_object(directory / name, expected_sha256=digest)
            if row.get("device") != list(profile):
                raise ValueError("Vivado observation used a different device profile")
            rows.append(
                _vivado_observation(
                    row,
                    part=part,
                    version=version,
                    clock_mhz=source.clock_mhz,
                    clock_primitive=profile[2],
                )
            )
        results[part] = ordered_observations(rows, planned_cases)
    return results


def read_vivado_dense_supplement(
    directory: Path,
    planned_cases: Sequence[_Object],
    *,
    source: StudySource,
    plan_sha256: str,
    receipt_sha256: str,
    device_profiles: tuple[tuple[str, str, str], ...],
    version: str,
) -> dict[str, tuple[Observation, ...]]:
    """Verify complete Dense measurements and bind each file to its pinned receipt."""
    receipt = load_object(directory / "result.json", expected_sha256=receipt_sha256)
    digests = _object(receipt.get("observations_sha256"), "Dense observation digests")
    count = len(planned_cases) * len(device_profiles)
    if (
        receipt.get("plan_sha256") != plan_sha256
        or _count(receipt.get("observations"), "observations") != count
        or len(digests) != count
    ):
        raise ValueError("Vivado Dense receipt differs from its pinned plan")
    file_digests = {}
    for name, value in digests.items():
        digest = _digest(value, name, optional=False)
        assert digest is not None
        file_digests[name] = digest
    results = _read_vivado_rows(
        directory / "observations",
        planned_cases,
        source=source,
        device_profiles=device_profiles,
        version=version,
        metadata=set(),
        file_digests=file_digests,
    )
    for part, rows in results.items():
        if any(
            row.error is not None or row.resources is None or row.internal_period_ns is None
            for row in rows
        ):
            raise ValueError(f"{part} has an incomplete Dense supplement measurement")
    return results


def read_synapse_supplement(
    directory: Path,
    planned_cases: Sequence[_Object],
    *,
    expected: Ecp5Study,
    plan_sha256: str,
    device_profiles: tuple[tuple[str, str, str], ...],
    version: str,
) -> dict[str, tuple[Observation, ...]]:
    """Verify all measurements and receipts for the added non-power-of-two cases."""
    for tool, count in (
        ("ecp5", len(planned_cases)),
        ("zynq", len(planned_cases) * len(device_profiles)),
    ):
        receipt = load_object(directory / f"{tool}-receipt.json")
        if (
            receipt.get("base") != expected.source.revision
            or _count(receipt.get("clock_mhz"), "clock") != expected.source.clock_mhz
            or receipt.get("plan_sha256") != plan_sha256
            or _count(receipt.get("measurements"), "measurements") != count
        ):
            raise ValueError(f"{tool} synapse receipt differs from its pinned plan")
    ecp5 = _read_ecp5_rows(directory / "ecp5-observations", planned_cases, expected=expected)
    zynq = _read_vivado_rows(
        directory / "zynq-observations",
        planned_cases,
        source=expected.source,
        device_profiles=device_profiles,
        version=version,
        metadata=set(),
    )
    results = {expected.part: ecp5, **zynq}
    for part, rows in results.items():
        if any(row.error is not None or row.resources is None for row in rows):
            raise ValueError(f"{part} has an incomplete synapse supplement measurement")
    return results


def read_vivado_timing_holdouts(
    directory: Path,
    planned_cases: Sequence[_Object],
    *,
    source: StudySource,
    plan_sha256: str,
    receipt_sha256: str,
    device_profile: tuple[str, str, str],
    version: str,
) -> tuple[Observation, ...]:
    """Read independently timed designs bound to a frozen plan and file digests."""
    part, _, primitive = device_profile
    records = directory / "zynq-observations"
    names = tuple(f"{part}_{index:04d}.json" for index in range(len(planned_cases)))
    receipt = load_object(directory / "zynq-receipt.json", expected_sha256=receipt_sha256)
    digests = _object(receipt.get("observations_sha256"), "timing holdout digests")
    if (
        receipt.get("base") != source.revision
        or receipt.get("plan_sha256") != plan_sha256
        or receipt.get("part") != part
        or _count(receipt.get("clock_mhz"), "clock") != source.clock_mhz
        or _count(receipt.get("measurements"), "measurements") != len(planned_cases)
        or set(digests) != set(names)
    ):
        raise ValueError("Vivado timing holdout receipt differs from its pinned plan")
    _case_files(records, set(names), metadata=set())
    measurements = []
    for name in names:
        digest = _digest(digests[name], name, optional=False)
        assert digest is not None
        row = load_object(records / name, expected_sha256=digest)
        if row.get("device") != list(device_profile):
            raise ValueError("Vivado timing holdout used a different device profile")
        observed = _vivado_observation(
            row, part=part, version=version, clock_mhz=source.clock_mhz, clock_primitive=primitive
        )
        if (
            observed.error is not None
            or observed.resources is None
            or observed.internal_period_ns is None
        ):
            raise ValueError(f"{name} lacks a routed timing holdout result")
        measurements.append(observed)
    return ordered_observations(measurements, planned_cases)
