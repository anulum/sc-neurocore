# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio simulation run manifests

"""Path-free reproducibility manifests for Studio simulation runs.

Version 2 of the manifest separates the digest of the complete raw result from
the digest of the returned payload, and records the observation clock, the
state-layout source and whether the recorded state is the complete declared
state. Version 1 manifests remain readable by evidence consumers as history.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from sc_neurocore.studio.evidence_receipt import EVIDENCE_RECEIPT_KEY
from sc_neurocore.studio.evidence_classification import (
    StudioEvidenceClassification,
    StudioEvidenceStatus,
    validate_studio_evidence_classification,
    validate_studio_evidence_status,
)

STUDIO_SIMULATION_RUN_SCHEMA_VERSION = "studio.simulation-run.v2"
STUDIO_SIMULATION_RUN_SCHEMA_V1 = "studio.simulation-run.v1"
SUPPORTED_SIMULATION_RUN_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {STUDIO_SIMULATION_RUN_SCHEMA_V1, STUDIO_SIMULATION_RUN_SCHEMA_VERSION}
)

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
SimulationSource: TypeAlias = Literal["ode", "model"]


@dataclass(frozen=True, slots=True)
class StudioSimulationRunManifest:
    """Path-free metadata for one Studio simulation result.

    Attributes
    ----------
    source : SimulationSource
        Simulation surface that produced the result.
    input_sha256 : str
        SHA-256 digest of the canonical request payload.
    result_sha256 : str
        SHA-256 digest of the canonical result payload without this manifest.
    raw_sha256 : str
        SHA-256 digest of the canonical ``raw`` block (full-resolution traces,
        spikes and clock rules), empty when the result carries no raw block.
    dt : float
        Effective simulation time step in milliseconds.
    n_steps : int
        Number of executed simulation steps.
    sample_count : int
        Number of display samples returned in ``time``.
    spike_count : int
        Number of spikes detected during the simulation.
    state_variables : tuple[str, ...]
        Sorted names of the state variables recorded at every step.
    raw_included : bool
        Whether the raw block carries the full-resolution traces.
    layout_source : str
        Where the state layout came from (``descriptor``, ``equations`` or
        ``undeclared``), empty for a result without a layout.
    state_custody_complete : bool
        Whether every declared variable was recorded and nothing undeclared
        changed during the run.
    observation_clock : str
        Clock rule of the recorded samples (``post-step``), empty when the
        result carries none.
    experiment_sha256 : str, default=""
        SHA-256 digest of the resolved experiment specification
        (``studio.experiment-spec.v2``), empty when the result carries none.
    trial : str, default=""
        ``replay`` (deterministic replay of a recorded trial) or ``fresh``
        (independent stochastic trial with a drawn seed), empty when absent.
    evidence_classification : StudioEvidenceClassification, default="simulation"
        Stable evidence lane label for simulation runs.
    status : StudioEvidenceStatus, default="completed"
        Terminal status for this simulation evidence object.
    """

    source: SimulationSource
    input_sha256: str
    result_sha256: str
    raw_sha256: str
    dt: float
    n_steps: int
    sample_count: int
    spike_count: int
    state_variables: tuple[str, ...]
    raw_included: bool
    layout_source: str
    state_custody_complete: bool
    observation_clock: str
    experiment_sha256: str = ""
    trial: str = ""
    evidence_classification: StudioEvidenceClassification = "simulation"
    status: StudioEvidenceStatus = "completed"

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the public, path-free simulation run manifest."""
        return {
            "dt": self.dt,
            "evidence_classification": validate_studio_evidence_classification(
                self.evidence_classification
            ),
            "experiment_sha256": self.experiment_sha256,
            "input_sha256": self.input_sha256,
            "layout_source": self.layout_source,
            "n_steps": self.n_steps,
            "observation_clock": self.observation_clock,
            "raw_included": self.raw_included,
            "raw_sha256": self.raw_sha256,
            "result_sha256": self.result_sha256,
            "sample_count": self.sample_count,
            "schema_version": STUDIO_SIMULATION_RUN_SCHEMA_VERSION,
            "source": self.source,
            "spike_count": self.spike_count,
            "state_custody_complete": self.state_custody_complete,
            "status": validate_studio_evidence_status(self.status),
            "state_variables": list(self.state_variables),
            "trial": self.trial,
        }


def build_simulation_run_manifest(
    *,
    source: SimulationSource,
    request_payload: Mapping[str, Any],
    result_payload: Mapping[str, Any],
) -> StudioSimulationRunManifest:
    """Build digest-backed reproducibility metadata for a simulation result.

    Parameters
    ----------
    source : SimulationSource
        Simulation surface that produced the result.
    request_payload : Mapping[str, Any]
        Request body used to run the simulation.
    result_payload : Mapping[str, Any]
        Result payload after classification, without relying on local paths.

    Returns
    -------
    StudioSimulationRunManifest
        Path-free metadata suitable for UI display, exported JSON, and evidence
        bundles.

    Raises
    ------
    ValueError
        If request or result payloads cannot be encoded as portable JSON.
    """
    states = result_payload.get("states")
    time = result_payload.get("time")
    raw = result_payload.get("raw")
    layout = result_payload.get("state_layout")
    observation = result_payload.get("observation")
    experiment = result_payload.get("experiment")
    # The receipt describes the result; it is not part of it, so it is excluded
    # here exactly as the metadata block is.
    result_without_manifest = {
        key: value
        for key, value in result_payload.items()
        if key not in ("run_metadata", EVIDENCE_RECEIPT_KEY)
    }
    recorded: list[str]
    if isinstance(layout, Mapping) and isinstance(layout.get("recorded"), list):
        recorded = sorted(str(name) for name in layout["recorded"])
    elif isinstance(states, dict):
        recorded = sorted(states)
    else:
        recorded = []
    return StudioSimulationRunManifest(
        source=source,
        input_sha256=_sha256_json(request_payload),
        result_sha256=_sha256_json(result_without_manifest),
        raw_sha256=_sha256_json(raw) if isinstance(raw, Mapping) else "",
        dt=_float_field(result_payload, "dt"),
        n_steps=_int_field(result_payload, "n_steps"),
        sample_count=len(time) if isinstance(time, list) else 0,
        spike_count=_int_field(result_payload, "spike_count"),
        state_variables=tuple(recorded),
        raw_included=bool(raw.get("included")) if isinstance(raw, Mapping) else False,
        layout_source=str(layout.get("source", "")) if isinstance(layout, Mapping) else "",
        state_custody_complete=(
            bool(layout.get("complete")) if isinstance(layout, Mapping) else False
        ),
        observation_clock=(
            str(observation.get("clock", "")) if isinstance(observation, Mapping) else ""
        ),
        experiment_sha256=(
            str(experiment.get("experiment_sha256", "")) if isinstance(experiment, Mapping) else ""
        ),
        trial=(
            str(experiment.get("randomness", {}).get("trial", ""))
            if isinstance(experiment, Mapping) and isinstance(experiment.get("randomness"), Mapping)
            else ""
        ),
    )


def _sha256_json(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest over portable canonical JSON."""
    try:
        encoded = json.dumps(
            payload,
            allow_nan=False,
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Simulation manifest payload must be portable JSON.") from exc
    return hashlib.sha256(encoded).hexdigest()


def _float_field(payload: Mapping[str, Any], key: str) -> float:
    """Read a numeric manifest field from a simulation result payload."""
    value = payload.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _int_field(payload: Mapping[str, Any], key: str) -> int:
    """Read an integer manifest field from a simulation result payload."""
    value = payload.get(key)
    return int(value) if isinstance(value, int) else 0
