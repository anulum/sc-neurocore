# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Replayable comparison of FPGA rail captures

"""Bind repetitions of rail captures to the exact compiler sweep and RTL."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import NotRequired, TypedDict, cast

from ._power_readback import ReadbackContract, VerifiedReadback
from ._power_trace import CaptureLimits, WindowEnergy, integrate_busy_windows


@dataclass(frozen=True)
class _Variant:
    """RTL hash and expected execution geometry for one wrapped design."""

    rtl_sha256: str
    cycles: int
    transactions: int
    readback: ReadbackContract | None


class _MeanEnergy(TypedDict):
    """Mean energy per transaction and its acquisition bounds."""

    energy_j: float
    lower_j: float
    upper_j: float


class _Capture(TypedDict):
    """One verified raw capture and its reduced busy windows."""

    path: str
    sha256: str
    capture_id: str
    rtl_sha256: str
    windows: list[WindowEnergy]
    mean: _MeanEnergy
    readback: NotRequired[VerifiedReadback]


class _ReducedDesign(TypedDict):
    """Verified capture entries and mean per-transaction rail energy."""

    captures: list[_Capture]
    mean: _MeanEnergy


class PowerReduction(TypedDict):
    """Provenance and rail-energy comparison for a single stochastic variant."""

    schema: str
    sweep_sha256: str
    manifest_sha256: str
    source_kind: str
    provenance: dict[str, str]
    clock_hz: float
    limits: dict[str, float]
    scope: str
    bounds: str
    point: dict[str, object]
    binary: _ReducedDesign
    stochastic: _ReducedDesign
    binary_minus_stochastic: _MeanEnergy


def _object(value: object, label: str) -> dict[str, object]:
    """Require a JSON object and retain typed keys for field access."""
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return dict(value)


def _array(value: object, label: str) -> list[object]:
    """Require a JSON array."""
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return list(value)


def _text(value: object, label: str) -> str:
    """Require a non-empty string for a capture reference."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _count(value: object, label: str) -> int:
    """Require a strictly positive integer, excluding JSON booleans."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _number(value: object, label: str) -> float:
    """Require a finite non-negative numeric input, excluding booleans."""
    if type(value) not in (int, float) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _variant(row: dict[str, object], readback: ReadbackContract | None) -> _Variant:
    """Verify the wrapped source bytes and read the co-simulation dimensions."""
    rtl = _text(row.get("rtl"), "wrapped RTL")
    digest = sha256(rtl.encode("utf-8")).hexdigest()
    if row.get("rtl_sha256") != digest:
        raise ValueError("Wrapped RTL SHA-256 differs from the sweep record")
    return _Variant(
        digest,
        _count(row.get("busy_cycles"), "busy_cycles"),
        _count(row.get("verified_transactions"), "verified_transactions"),
        readback,
    )


def _sweep_variants(
    sweep: dict[str, object], point: int, *, instrument: bool
) -> tuple[_Variant, _Variant, dict[str, object]]:
    """Bind the binary wrapper and the selected stochastic point."""
    if type(point) is not int:
        raise ValueError("Stochastic point must be an integer index")
    if sweep.get("schema") != "sc-neurocore.stochastic-dot-sweep/v1":
        raise ValueError("Expected a stochastic dot-product sweep report")
    harness = _object(sweep.get("measurement_harness"), "measurement_harness")
    if harness.get("top") != "sc_dot_measurement":
        raise ValueError("Expected the serial dot-product measurement harness")
    points = _array(sweep.get("points"), "points")
    wrappers = _array(harness.get("stochastic"), "stochastic harnesses")
    if not 0 <= point < len(points) or len(points) != len(wrappers):
        raise ValueError("Stochastic point is out of range or its harness is missing")
    selected = _object(points[point], "stochastic point")
    stochastic = _object(wrappers[point], "stochastic harness")
    length = _count(selected.get("length"), "length")
    policy = _text(selected.get("seed_policy"), "seed_policy")
    if stochastic.get("length") != length or stochastic.get("seed_policy") != policy:
        raise ValueError("Stochastic wrapper does not match the selected sweep point")
    binary_wrapper = _object(harness.get("binary"), "binary harness")
    workload = _object(sweep.get("workload"), "workload")
    binary_readback = stochastic_readback = None
    if instrument:
        binary_core = _object(sweep.get("binary_baseline"), "binary baseline")
        route = _object(selected.get("representative_route"), "representative route")
        stochastic_core = _object(route.get("score_interface"), "stochastic score interface")
        binary_readback = ReadbackContract.from_sweep(
            workload, binary_core, binary_wrapper.get("core_rtl_sha256")
        )
        stochastic_readback = ReadbackContract.from_sweep(
            workload, stochastic_core, stochastic.get("core_rtl_sha256")
        )
    binary = _variant(binary_wrapper, binary_readback)
    other = _variant(stochastic, stochastic_readback)
    rows = len(_array(workload.get("inputs"), "workload inputs"))
    if binary.transactions != rows or other.transactions != rows:
        raise ValueError("Verified wrapper transaction counts do not match the workload")
    if binary.cycles != 3 or other.cycles != 2 * length + 1:
        raise ValueError("Busy cycle counts do not match the serial wrapper protocol")
    return binary, other, {"index": point, "length": length, "seed_policy": policy}


def _mean(windows: list[_MeanEnergy] | list[WindowEnergy]) -> _MeanEnergy:
    """Average the readings and their bounds with equal weight per reading."""
    return _MeanEnergy(
        energy_j=fmean(window["energy_j"] for window in windows),
        lower_j=fmean(window["lower_j"] for window in windows),
        upper_j=fmean(window["upper_j"] for window in windows),
    )


@dataclass
class _CaptureReader:
    """Read repetitions with one clock, calibration and capture namespace."""

    directory: Path
    clock_hz: float
    limits: CaptureLimits
    paths: set[Path]
    capture_ids: set[str]

    def read(
        self, value: object, variant: _Variant, *, campaign_paths: set[Path] | None = None
    ) -> list[_Capture]:
        """Validate and integrate all repetitions of one design."""
        entries = _array(value, "capture repetitions")
        if len(entries) < 2:
            raise ValueError("At least two captures are required for each design")
        expected_s = variant.cycles / self.clock_hz
        captures = []
        for entry in entries:
            row = _object(entry, "capture entry")
            relative = _text(row.get("path"), "capture path")
            path = self.directory / relative
            if Path(relative).is_absolute() or not (resolved := path.resolve()).is_relative_to(
                self.directory
            ):
                raise ValueError("Capture path must stay inside the manifest directory")
            capture_id = _text(row.get("capture_id"), "capture_id")
            if resolved in self.paths or capture_id in self.capture_ids:
                raise ValueError("Capture paths and capture IDs must be unique")
            if campaign_paths is not None and resolved in campaign_paths:
                raise ValueError("A stochastic capture path is already used by another point")
            if row.get("rtl_sha256") != variant.rtl_sha256:
                raise ValueError(f"{relative}: capture RTL SHA-256 differs from the sweep")
            data = resolved.read_bytes()
            digest = sha256(data).hexdigest()
            if row.get("sha256") != digest:
                raise ValueError(f"{relative}: capture SHA-256 differs from the manifest")
            try:
                windows = integrate_busy_windows(
                    data, self.limits, variant.transactions, expected_s
                )
            except (ValueError, csv.Error, OverflowError) as error:
                raise ValueError(f"{relative}: {error}") from error
            self.paths.add(resolved)
            if campaign_paths is not None:
                campaign_paths.add(resolved)
            self.capture_ids.add(capture_id)
            capture = _Capture(
                path=relative,
                sha256=digest,
                capture_id=capture_id,
                rtl_sha256=variant.rtl_sha256,
                windows=windows,
                mean=_mean(windows),
            )
            if variant.readback is not None:
                capture["readback"] = variant.readback.verify(
                    row.get("readback"),
                    capture_id=capture_id,
                    rail_sha256=digest,
                    rtl_sha256=variant.rtl_sha256,
                )
            captures.append(capture)
        if variant.readback is not None:
            images = {capture["readback"]["program_image_sha256"] for capture in captures}
            if len(images) != 1:
                raise ValueError("Repetitions must share the same programming image")
        return captures


def reduce_power_captures(sweep: Path, manifest: Path, *, point: int = 0) -> PowerReduction:
    """Compare fixed-point and stochastic rail captures for one compiled workload.

    Parameters
    ----------
    sweep : pathlib.Path
        JSON emitted by the stochastic sweep with the measurement harness.
    manifest : pathlib.Path
        JSON naming the capture clock, calibration, uncertainties and raw CSV files.
    point : int, optional
        Zero-based index of the stochastic variant in the sweep.

    Returns
    -------
    PowerReduction
        Gross busy-window energy, per-capture and across-repeat means with bounds,
        and the binary-minus-stochastic interval. Source provenance is declared
        by the capture operator. A programming image digest identifies one
        wrapper RTL digest across instrument captures.
    """
    sweep_bytes = sweep.read_bytes()
    return _reduce_power_captures(
        _object(json.loads(sweep_bytes), "sweep"), sha256(sweep_bytes).hexdigest(), manifest, point
    )


def _reduce_power_captures(
    sweep: dict[str, object],
    sweep_digest: str,
    manifest: Path,
    point: int,
    *,
    campaign_paths: set[Path] | None = None,
    campaign_images: dict[str, str] | None = None,
) -> PowerReduction:
    """Reduce captures against a single caller-owned snapshot of the compiled sweep."""
    manifest_bytes = manifest.read_bytes()
    setup = _object(json.loads(manifest_bytes), "capture manifest")
    if setup.get("schema") != "sc-neurocore.power-capture/v1":
        raise ValueError("Expected a version 1 power capture manifest")
    if setup.get("sweep_sha256") != sweep_digest:
        raise ValueError("Sweep SHA-256 differs from the capture manifest")
    source = setup.get("source_kind")
    if not isinstance(source, str) or source not in ("synthetic", "instrument"):
        raise ValueError("source_kind must be synthetic or instrument")
    binary, stochastic, selected = _sweep_variants(sweep, point, instrument=source == "instrument")
    provenance = {
        key: _text(setup.get(key), key)
        for key in ("board_id", "rail_id", "instrument_id", "calibration_reference")
    }
    clock_hz = _number(setup.get("clock_hz"), "clock_hz")
    gap = _number(setup.get("max_sample_gap_s"), "max_sample_gap_s")
    if clock_hz == 0 or gap == 0 or not isfinite(max(binary.cycles, stochastic.cycles) / clock_hz):
        raise ValueError("Clock and sample gap must be positive and yield finite durations")
    limits = CaptureLimits(
        gap,
        _number(setup.get("voltage_error_v"), "voltage_error_v"),
        _number(setup.get("current_error_a"), "current_error_a"),
        _number(setup.get("trigger_error_s"), "trigger_error_s"),
    )
    reader = _CaptureReader(manifest.parent.resolve(), clock_hz, limits, set(), set())
    binary_runs = reader.read(setup.get("binary"), binary)
    stochastic_runs = reader.read(
        setup.get("stochastic"), stochastic, campaign_paths=campaign_paths
    )
    if source == "instrument":
        images = {} if campaign_images is None else campaign_images
        for runs in (binary_runs, stochastic_runs):
            first = runs[0]
            # Both designs of an instrument sweep are read back; a capture without it fails here.
            image = cast(VerifiedReadback, first.get("readback"))["program_image_sha256"]
            rtl = first["rtl_sha256"]
            if images.setdefault(image, rtl) != rtl:
                raise ValueError("A programming image cannot identify different RTL wrappers")
    reference = _mean([run["mean"] for run in binary_runs])
    alternative = _mean([run["mean"] for run in stochastic_runs])
    return {
        "schema": "sc-neurocore.power-capture-reduction/v1",
        "sweep_sha256": sweep_digest,
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "source_kind": source,
        "provenance": provenance,
        "clock_hz": clock_hz,
        "limits": asdict(limits),
        "scope": "gross energy of the declared rail while busy; serial load and read excluded",
        "bounds": "sample channel errors and trigger brackets under linear sample-power interpolation",
        "point": selected,
        "binary": {"captures": binary_runs, "mean": reference},
        "stochastic": {"captures": stochastic_runs, "mean": alternative},
        "binary_minus_stochastic": {
            "energy_j": reference["energy_j"] - alternative["energy_j"],
            "lower_j": reference["lower_j"] - alternative["upper_j"],
            "upper_j": reference["upper_j"] - alternative["lower_j"],
        },
    }
