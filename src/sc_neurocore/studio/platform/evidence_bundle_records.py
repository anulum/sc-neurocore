# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Records of a Studio evidence bundle

"""Check and seal the records of an evidence bundle before anything is written.

The route that accepts the records and the worker that writes them use the same
function. A record that cannot go into a bundle is therefore refused while its
sender still waits for the answer, with the reason and the place of the record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio import evidence_scope
from sc_neurocore.studio.evidence_chain import EvidenceChainReport, verify_evidence_chain
from sc_neurocore.studio.evidence_receipt import (
    EvidenceDependency,
    attach_evidence_receipt,
    read_evidence_receipt,
)
from sc_neurocore.studio.evidence_refusals import EvidenceRecordRefused
from sc_neurocore.studio.platform.evidence_bundle_payloads import (
    JsonValue,
    _analysis_result_payload,
    _default_flow_attestation_payload,
    _default_flow_fingerprints,
    _default_flow_key,
    _default_flow_run_payload,
    _json_object,
    _model_scan_payload,
    _project_workspace_payload,
    _simulation_result_payload,
    _weight_restore_attach_payload,
    _weight_restore_payload,
)

_Payload: TypeAlias = dict[str, JsonValue]
_Dependencies: TypeAlias = Callable[[Mapping[str, object]], Sequence[EvidenceDependency]]


@dataclass(frozen=True, slots=True)
class SealedEvidenceRecord:
    """A checked record as it goes into the bundle.

    Attributes
    ----------
    entry_type : str
        Kind of the record in the manifest of the bundle.
    path : str
        Path of the record in the bundle.
    classification : str
        Evidence class of the record.
    payload : _Payload
        The record with its evidence receipt.
    """

    entry_type: str
    path: str
    classification: str
    payload: _Payload


def _no_dependencies(payload: Mapping[str, object]) -> Sequence[EvidenceDependency]:
    return ()


@dataclass(frozen=True, slots=True)
class _Kind:
    """How one argument of the bundle writer is checked, sealed and placed."""

    source: str
    entry_type: str
    folder: str
    classification: str
    check: Callable[[Mapping[str, object]], _Payload]
    scope: Callable[[Mapping[str, object]], dict[str, str]]
    depends_on: _Dependencies = _no_dependencies

    def seal(
        self, record: Mapping[str, object], path: str, index: int | None
    ) -> SealedEvidenceRecord:
        """Check one record and give it a receipt if it has none.

        A record that already carries a produced receipt keeps it: a new seal would
        replace an attestation of what ran with one of what was handed over.
        """
        try:
            payload = self.check(record)
            if read_evidence_receipt(payload) is None:
                payload = cast(
                    _Payload,
                    attach_evidence_receipt(
                        payload,
                        lane=self.classification,
                        status="completed",
                        binding="exported",
                        scope=self.scope(payload),
                        depends_on=self.depends_on(payload),
                    ),
                )
        except AuthoredRefusal as refusal:
            raise EvidenceRecordRefused(str(refusal), source=self.source, index=index) from refusal
        return SealedEvidenceRecord(self.entry_type, path, self.classification, payload)


_PROJECT = _Kind(
    "project_payload",
    "project",
    "",
    "project_workspace",
    _project_workspace_payload,
    evidence_scope.project_scope,
)
_SIMULATION = _Kind(
    "simulation_payloads",
    "simulation_result",
    "simulations",
    "simulation",
    _simulation_result_payload,
    evidence_scope.simulation_scope,
)
_ANALYSIS = _Kind(
    "analysis_payloads",
    "analysis_result",
    "analyses",
    "analysis",
    _analysis_result_payload,
    lambda payload: evidence_scope.analysis_scope(payload, {}),
)
_MODEL_SCAN = _Kind(
    "model_scan_payloads",
    "model_scan_result",
    "model-scans",
    "analysis",
    _model_scan_payload,
    evidence_scope.model_scan_scope,
)
_WEIGHT_RESTORE = _Kind(
    "weight_restore_payloads",
    "training_weight_restore_result",
    "training-weight-restores",
    "training",
    _weight_restore_payload,
    evidence_scope.weight_restore_scope,
    evidence_scope.weight_restore_dependencies,
)
_WEIGHT_ATTACH = _Kind(
    "weight_restore_attach_payloads",
    "training_weight_restore_attach_result",
    "training-weight-restore-attaches",
    "training",
    _weight_restore_attach_payload,
    evidence_scope.weight_restore_attach_scope,
    evidence_scope.weight_restore_attach_dependencies,
)
_FLOW_RUN = _Kind(
    "default_flow_runs",
    "default_flow_run",
    "default-flows/runs",
    "default_flow",
    _default_flow_run_payload,
    evidence_scope.default_flow_run_scope,
)


def seal_evidence_records(
    *,
    project_payload: Mapping[str, object] | None = None,
    simulation_payloads: Sequence[Mapping[str, object]] = (),
    analysis_payloads: Sequence[Mapping[str, object]] = (),
    model_scan_payloads: Sequence[Mapping[str, object]] = (),
    weight_restore_payloads: Sequence[Mapping[str, object]] = (),
    weight_restore_attach_payloads: Sequence[Mapping[str, object]] = (),
    default_flow_runs: Sequence[Mapping[str, object]] = (),
    default_flow_attestations: Sequence[Mapping[str, object]] = (),
) -> tuple[SealedEvidenceRecord, ...]:
    """Check every classified record of a bundle and give it a receipt.

    Parameters
    ----------
    project_payload : Mapping[str, object] | None, default=None
        The project, as :func:`write_studio_evidence_bundle` takes it.
    simulation_payloads : Sequence[Mapping[str, object]], default=()
        Records of simulations, likewise.
    analysis_payloads : Sequence[Mapping[str, object]], default=()
        Records of analyses.
    model_scan_payloads : Sequence[Mapping[str, object]], default=()
        Records of model scans.
    weight_restore_payloads : Sequence[Mapping[str, object]], default=()
        Records of restored training weights.
    weight_restore_attach_payloads : Sequence[Mapping[str, object]], default=()
        Records of weights that a training run took over.
    default_flow_runs : Sequence[Mapping[str, object]], default=()
        Records of guided flows.
    default_flow_attestations : Sequence[Mapping[str, object]], default=()
        Attestations of guided flows. One is compared with the run of the same preset and
        flow, if that run is among the records.

    Returns
    -------
    tuple[SealedEvidenceRecord, ...]
        The records in the order in which the bundle lists them.

    Raises
    ------
    EvidenceRecordRefused
        If a record cannot go into a bundle. It names the argument and the position.
    """
    records = []
    if project_payload is not None:
        records.append(_PROJECT.seal(project_payload, "evidence/project.json", None))
    for kind, payloads in (
        (_SIMULATION, simulation_payloads),
        (_ANALYSIS, analysis_payloads),
        (_MODEL_SCAN, model_scan_payloads),
        (_WEIGHT_RESTORE, weight_restore_payloads),
        (_WEIGHT_ATTACH, weight_restore_attach_payloads),
        (_FLOW_RUN, default_flow_runs),
    ):
        records += _seal_all(kind, payloads)
    fingerprints = {
        _default_flow_key(record.payload): _default_flow_fingerprints(record.payload)
        for record in records
        if record.entry_type == _FLOW_RUN.entry_type
    }
    attestation = _Kind(
        "default_flow_attestations",
        "default_flow_attestation",
        "default-flows/attestations",
        "default_flow",
        lambda payload: _default_flow_attestation_payload(payload, run_fingerprints=fingerprints),
        evidence_scope.default_flow_attestation_scope,
        evidence_scope.default_flow_attestation_dependencies,
    )
    return (*records, *_seal_all(attestation, default_flow_attestations))


def _seal_all(kind: _Kind, payloads: Sequence[Mapping[str, object]]) -> list[SealedEvidenceRecord]:
    return [
        kind.seal(payload, f"evidence/{kind.folder}/{index:03d}.json", index)
        for index, payload in enumerate(payloads)
    ]


def bundle_json_object(payload: Mapping[str, object], source: str) -> _Payload:
    """Return an unclassified part of the bundle as portable JSON.

    Parameters
    ----------
    payload : Mapping[str, object]
        The audit excerpt or the replay metadata.
    source : str
        Argument of the bundle writer that holds it.

    Returns
    -------
    _Payload
        The same values.

    Raises
    ------
    EvidenceRecordRefused
        If a value is not finite or not JSON.
    """
    reason = f"Studio {source.replace('_', ' ')} must be JSON."
    try:
        return _json_object(payload, reason)
    except AuthoredRefusal as refusal:
        raise EvidenceRecordRefused(reason, source=source) from refusal


def refuse_contradictions(chain: EvidenceChainReport) -> None:
    """Refuse a bundle whose records contradict each other.

    Parameters
    ----------
    chain : EvidenceChainReport
        Verdicts over the records.

    Raises
    ------
    EvidenceRecordRefused
        With the path, the verdict and the reason of every contradicting record.
    """
    contradicted = chain.contradicted()
    if contradicted:
        raise EvidenceRecordRefused(
            "Studio evidence bundle contradicts itself: "
            + "; ".join(f"{entry.name} {entry.verdict} — {entry.reason}" for entry in contradicted),
            source="",
        )


def check_evidence_records(inputs: Mapping[str, object]) -> None:
    """Refuse records that the bundle writer would refuse, before a job is started.

    Parameters
    ----------
    inputs : Mapping[str, object]
        Arguments of the bundle writer without job records and readers.

    Raises
    ------
    EvidenceRecordRefused
        If a record cannot go into a bundle or the records contradict each other.
    """
    records = dict(inputs)
    for source in ("audit_export", "command_replay"):
        payload = records.pop(source, None)
        if payload is not None:
            bundle_json_object(cast(Mapping[str, object], payload), source)
    sealed = seal_evidence_records(**cast(dict[str, Any], records))
    refuse_contradictions(verify_evidence_chain({entry.path: entry.payload for entry in sealed}))
