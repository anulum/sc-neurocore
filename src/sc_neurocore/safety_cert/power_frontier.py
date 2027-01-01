# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pareto comparison of verified FPGA rail captures

"""Join rail energy and bit-true score quality for the exact acquired designs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain
from pathlib import Path
from statistics import fmean

from .power_capture import (
    PowerReduction,
    _array,
    _count,
    _number,
    _object,
    _reduce_power_captures,
    _text,
)


@dataclass(frozen=True)
class _Objectives:
    """Metrics of the acquired implementation, with all costs to be minimised."""

    cycles: int
    mean_absolute_dot_error: float
    classification_error: float | None
    energy_lower_j: float
    energy_upper_j: float

    def dominates(self, other: _Objectives) -> bool:
        """Require separated or touching energy bounds and one strict improvement."""
        costs = (self.cycles, self.mean_absolute_dot_error, self.classification_error or 0)
        other_costs = (
            other.cycles,
            other.mean_absolute_dot_error,
            other.classification_error or 0,
        )
        return (
            self.energy_upper_j <= other.energy_lower_j
            and all(left <= right for left, right in zip(costs, other_costs, strict=True))
            and (costs != other_costs or self.energy_upper_j < other.energy_lower_j)
        )


def _trial_metrics(
    sweep: dict[str, object], point: dict[str, object], wrapper: dict[str, object]
) -> tuple[float, float | None, list[object]]:
    """Use the bit-true trial whose compact core is inside the acquired wrapper."""
    trials = _array(point.get("seed_trials"), "seed trials")
    if not trials:
        raise ValueError("The selected wrapper has no representative trial")
    trial = _object(trials[0], "representative trial")
    core = _text(wrapper.get("core_rtl_sha256"), "wrapped core hash")
    if trial.get("score_rtl_sha256") != core:
        raise ValueError("The representative score trial differs from the measured core")
    workload = _object(sweep.get("workload"), "workload")
    pairs = _array(trial.get("dot_errors"), "representative dot error rows")
    row_count = len(_array(workload.get("inputs"), "workload inputs"))
    scores = len(_array(workload.get("weights"), "workload weights"))
    rows = [_array(row, "representative dot error row") for row in pairs]
    if not scores or len(rows) != row_count or any(len(row) != scores for row in rows):
        raise ValueError("The representative dot errors do not match the workload shape")
    errors = [_number(abs(error), "absolute dot error") for row in rows for error in _signed(row)]
    classification_error = None
    if "labels" in workload:
        classification = _object(trial.get("classification"), "representative classification")
        accuracy = _number(classification.get("accuracy"), "representative accuracy")
        if accuracy > 1:
            raise ValueError("Representative accuracy must be at most one")
        classification_error = 1 - accuracy
    return fmean(errors), classification_error, _array(trial.get("seeds"), "representative seeds")


def _signed(row: list[object]) -> list[float]:
    """Read signed dot errors from one row of the real sweep report."""
    values = []
    for value in row:
        if not isinstance(value, (float, int)) or isinstance(value, bool):
            raise ValueError("Representative dot errors must be numbers")
        values.append(float(value))
    return values


def _capture_identity(summary: PowerReduction) -> set[tuple[str, str, str, str | None]]:
    """Identify each reusable baseline acquisition independently of its file location."""
    return {
        (
            row["capture_id"],
            row["sha256"],
            row["rtl_sha256"],
            row["readback"]["sha256"] if "readback" in row else None,
        )
        for row in summary["binary"]["captures"]
    }


def _same_setup(reference: PowerReduction, current: PowerReduction) -> bool:
    """Require the same instrument, calibration, limits and binary baseline."""
    return (
        reference["source_kind"] == current["source_kind"]
        and reference["provenance"] == current["provenance"]
        and reference["clock_hz"] == current["clock_hz"]
        and reference["limits"] == current["limits"]
        and _capture_identity(reference) == _capture_identity(current)
    )


def _manifest_path(directory: Path, entry: object) -> Path:
    """Resolve one capture manifest within the campaign directory."""
    relative = Path(_text(entry, "capture manifest path"))
    manifest = (directory / relative).resolve()
    if relative.is_absolute() or not manifest.is_relative_to(directory):
        raise ValueError("Capture manifests must stay inside the campaign directory")
    return manifest


def compare_power_frontier(sweep_path: Path, campaign_path: Path) -> dict[str, object]:
    """Find the uncertainty-aware rail-energy frontier of one compiled sweep.

    Parameters
    ----------
    sweep_path : Path
        Exact stochastic-dot sweep with verified measurement wrappers.
    campaign_path : Path
        Versioned JSON mapping every feasible point index to its capture manifest.

    Returns
    -------
    dict[str, object]
        Per-point representative score quality and bounded rail energy,
        the fixed-point reference, and the undominated stochastic indices.
        Across instrument captures, any reused programming image digest
        must refer to the same wrapper RTL.

    Raises
    ------
    ValueError
        If the campaign has another version or belongs to another sweep, there is not exactly one
        capture for each passing point, the binary reference did not pass, or the points differ in
        their setup or share an acquisition.
    """
    sweep_bytes, campaign_bytes = sweep_path.read_bytes(), campaign_path.read_bytes()
    sweep = _object(json.loads(sweep_bytes), "sweep")
    campaign = _object(json.loads(campaign_bytes), "capture campaign")
    sweep_digest = sha256(sweep_bytes).hexdigest()
    if campaign.get("schema") != "sc-neurocore.power-campaign/v1":
        raise ValueError("Expected a version 1 power capture campaign")
    if campaign.get("sweep_sha256") != sweep_digest:
        raise ValueError("The campaign sweep SHA-256 differs from the supplied sweep")
    points = [_object(row, "sweep point") for row in _array(sweep.get("points"), "points")]
    accepted = [index for index, point in enumerate(points) if point.get("verdict") == "pass"]
    manifests = _object(campaign.get("captures"), "capture manifests by point")
    if not accepted or set(manifests) != {str(index) for index in accepted}:
        raise ValueError("Supply exactly one capture manifest per passing stochastic point")
    if _object(sweep.get("binary_baseline"), "binary baseline").get("verdict") != "pass":
        raise ValueError("The compiled binary baseline must pass")
    harness = _object(sweep.get("measurement_harness"), "measurement harness")
    wrappers = _array(harness.get("stochastic"), "stochastic wrappers")
    directory = campaign_path.parent.resolve()
    paths: set[Path] = set()
    images: dict[str, str] = {}
    reductions = (
        (
            index,
            _reduce_power_captures(
                sweep,
                sweep_digest,
                _manifest_path(directory, manifests[str(index)]),
                index,
                campaign_paths=paths,
                campaign_images=images,
            ),
        )
        for index in accepted
    )
    first = next(reductions)
    _, baseline = first
    candidates: dict[int, _Objectives] = {}
    rows = []
    stochastic_capture_ids: set[str] = set()
    for index, reduction in chain((first,), reductions):
        if not _same_setup(baseline, reduction):
            raise ValueError("All points must share the capture setup and binary reference")
        captures = reduction["stochastic"]["captures"]
        capture_ids = {capture["capture_id"] for capture in captures}
        if stochastic_capture_ids.intersection(capture_ids):
            raise ValueError("Stochastic acquisition IDs must be unique across points")
        stochastic_capture_ids.update(capture_ids)
        wrapper = _object(wrappers[index], "stochastic wrapper")
        error, classification_error, seeds = _trial_metrics(sweep, points[index], wrapper)
        energy = reduction["stochastic"]["mean"]
        objective = _Objectives(
            _count(wrapper.get("busy_cycles"), "busy cycles"),
            error,
            classification_error,
            energy["lower_j"],
            energy["upper_j"],
        )
        candidates[index] = objective
        rows.append(
            {
                **reduction["point"],
                **asdict(objective),
                "seeds": seeds,
                "manifest_sha256": reduction["manifest_sha256"],
                "energy_j": energy["energy_j"],
                "captures": captures,
            }
        )
    return {
        "schema": "sc-neurocore.power-frontier/v1",
        "sweep_sha256": sweep_digest,
        "campaign_sha256": sha256(campaign_bytes).hexdigest(),
        "source_kind": baseline["source_kind"],
        "provenance": baseline["provenance"],
        "clock_hz": baseline["clock_hz"],
        "limits": baseline["limits"],
        "energy_scope": baseline["scope"],
        "score_scope": "bit-true representative seed tuple on the compiled workload",
        "binary_reference": baseline["binary"],
        "points": rows,
        "frontier_indices": [
            index
            for index, objective in candidates.items()
            if not any(
                other_index != index and other.dominates(objective)
                for other_index, other in candidates.items()
            )
        ],
    }
