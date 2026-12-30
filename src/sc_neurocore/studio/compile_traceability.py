# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio compile traceability

"""Path-free source-to-RTL traceability contracts for Studio compile results."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

from sc_neurocore.compiler.verilog_compiler_config import FUNCTION_LOWERINGS
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.event_detection import (
    DEFAULT_EVENT_DETECTION,
    EventDetection,
    stated_detection,
)
from sc_neurocore.studio.evidence_classification import (
    StudioEvidenceClassification,
    StudioEvidenceStatus,
    validate_studio_evidence_classification,
    validate_studio_evidence_status,
)
from sc_neurocore.studio.model_numeric_contracts import DEFAULT_FUNCTION_LOWERING

STUDIO_COMPILE_TRACEABILITY_SCHEMA_VERSION = "studio.compile-traceability.v1"

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
FloatMap: TypeAlias = Mapping[str, float]


@dataclass(frozen=True, slots=True)
class StudioCompileTraceability:
    """Path-free source-to-RTL provenance for a Studio compile result.

    Attributes
    ----------
    equations : tuple[str, ...]
        ODE equation strings submitted by the operator.
    threshold : str | None
        Optional spike-threshold expression.
    reset : str | None
        Optional reset expression.
    params : dict[str, float]
        Numeric parameter overrides used by the compiler.
    init : dict[str, float]
        Initial state values supplied with the request.
    module_name : str
        RTL module name requested by the operator.
    verilog : str
        Generated Verilog/SystemVerilog source.
    source : str, default="ode"
        Stable source-kind label for the compile request.
    output_language : str, default="verilog"
        RTL language emitted by the backend compiler.
    evidence_classification : StudioEvidenceClassification, default="compile"
        Evidence lane label consumed by Studio evidence bundles.
    status : StudioEvidenceStatus, default="completed"
        Terminal status for this compile traceability object.
    source_payload_override : dict[str, JsonValue] | None, default=None
        Optional path-free payload for non-ODE sources such as catalogue models.
    detection : EventDetection, default=DEFAULT_EVENT_DETECTION
        Event rule of the compiled equations, stated only where it is not level.
    """

    equations: tuple[str, ...]
    threshold: str | None
    reset: str | None
    params: dict[str, float]
    init: dict[str, float]
    module_name: str
    verilog: str
    source: str = "ode"
    output_language: str = "verilog"
    evidence_classification: StudioEvidenceClassification = "compile"
    status: StudioEvidenceStatus = "completed"
    source_payload_override: dict[str, JsonValue] | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the public, path-free traceability payload."""
        source_payload = self.source_payload_override or {
            "equations": list(self.equations),
            "init": cast(dict[str, JsonValue], self.init),
            "params": cast(dict[str, JsonValue], self.params),
            "reset": self.reset,
            "threshold": self.threshold,
            **stated_detection(self.detection),
        }
        output_payload: dict[str, JsonValue] = {
            "language": self.output_language,
            "module_name": self.module_name,
            "rtl_chars": len(self.verilog),
            "rtl_sha256": _sha256_text(self.verilog),
        }
        payload: dict[str, JsonValue] = {
            "evidence_classification": validate_studio_evidence_classification(
                self.evidence_classification
            ),
            "input_sha256": _sha256_json(source_payload),
            "output": output_payload,
            "schema_version": STUDIO_COMPILE_TRACEABILITY_SCHEMA_VERSION,
            "source": self.source,
            "source_payload": source_payload,
            "status": validate_studio_evidence_status(self.status),
        }
        payload["traceability_sha256"] = _sha256_json(payload)
        return payload


def build_compile_traceability(
    *,
    equations: Sequence[str],
    threshold: str | None,
    reset: str | None,
    params: FloatMap | None,
    init: FloatMap | None,
    module_name: str,
    verilog: str,
    detection: EventDetection = DEFAULT_EVENT_DETECTION,
) -> StudioCompileTraceability:
    """Build path-free traceability for an equation-to-RTL compile result.

    Parameters
    ----------
    equations : Sequence[str]
        ODE equation strings submitted by the operator.
    threshold : str | None
        Optional spike-threshold expression.
    reset : str | None
        Optional reset expression.
    params : FloatMap | None
        Numeric parameter overrides used by the compiler.
    init : FloatMap | None
        Initial state values supplied with the request.
    module_name : str
        RTL module name requested by the operator.
    verilog : str
        Generated Verilog/SystemVerilog source.
    detection : EventDetection, default=DEFAULT_EVENT_DETECTION
        Event rule that the equations were compiled with.

    Returns
    -------
    StudioCompileTraceability
        Immutable traceability record with stable public JSON conversion.

    Raises
    ------
    ValueError
        If no equations are supplied.
    """
    if not equations:
        raise ValueError("At least one equation is required for compile traceability.")
    return StudioCompileTraceability(
        equations=tuple(equations),
        threshold=threshold,
        reset=reset,
        params=dict(params or {}),
        init=dict(init or {}),
        module_name=module_name,
        verilog=verilog,
        detection=detection,
    )


def build_model_compile_traceability(
    *,
    model_name: str,
    schema_name: str,
    schema_sha256: str,
    params: FloatMap | None,
    dt: float,
    integrator: str,
    q_format: str,
    module_name: str,
    verilog: str,
    rng_seed: int | None = None,
    function_lowering: str = DEFAULT_FUNCTION_LOWERING,
) -> StudioCompileTraceability:
    """Build path-free traceability for catalogue-model RTL compilation.

    Parameters
    ----------
    model_name : str
        Catalogue name selected in Studio.
    schema_name : str
        Name of the schema used to construct the neuron.
    schema_sha256 : str
        SHA-256 digest of the schema's canonical JSON.
    params : FloatMap | None
        Overrides in the schema's units, or None to use its defaults.
    dt : float
        Integration step in the model's time units.
    integrator : str
        Method used to advance the model by one step.
    q_format : str
        Fixed-point layout of the emitted circuit.
    module_name : str
        Verilog module that implements the model.
    verilog : str
        Source text emitted for these settings.
    rng_seed : int | None, default=None
        Initial LFSR state for a stochastic circuit. Deterministic circuits
        omit the seed from the recorded input.
    function_lowering : str, default=DEFAULT_FUNCTION_LOWERING
        Function units (``v2``) or lookup tables (``lut-v1``). The input
        records even the default so a later change cannot alter its meaning.

    Returns
    -------
    StudioCompileTraceability
        Record binding the chosen inputs to the digest of the emitted source.

    Raises
    ------
    ValueError
        The model or schema name is empty, the schema digest has the wrong length
        or the compiler does not support the requested function implementation.
    """
    if not model_name or not schema_name or len(schema_sha256) != 64:
        raise ValueError("Model, schema, and schema digest are required for compile traceability.")
    if function_lowering not in FUNCTION_LOWERINGS:
        raise ValueError("Traceability requires function_lowering to be 'v2' or 'lut-v1'.")
    source_payload: dict[str, JsonValue] = {
        "dt": dt,
        "function_lowering": function_lowering,
        "integrator": integrator,
        "model_name": model_name,
        "params": cast(dict[str, JsonValue], dict(params or {})),
        "q_format": q_format,
        "schema_name": schema_name,
        "schema_sha256": schema_sha256,
    }
    if rng_seed is not None:
        source_payload["rng_seed"] = rng_seed
    return StudioCompileTraceability(
        equations=(),
        threshold=None,
        reset=None,
        params=dict(params or {}),
        init={},
        module_name=module_name,
        verilog=verilog,
        source="model",
        source_payload_override=source_payload,
    )


def _sha256_text(value: str) -> str:
    """Return a SHA-256 digest for UTF-8 text."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(payload: Mapping[str, JsonValue]) -> str:
    """Return a stable SHA-256 digest over canonical JSON."""
    encoded = json.dumps(
        payload,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _matching_trace_digest(reference: object, rtl: object, run: str) -> str:
    """Return the shared lowercase SHA-256 of the two traces for one run."""
    if not isinstance(reference, str) or not re.fullmatch("[0-9a-f]{64}", reference):
        raise AuthoredRefusal(f"Invalid {run} reference evidence digest.")
    if not isinstance(rtl, str) or not re.fullmatch("[0-9a-f]{64}", rtl):
        raise AuthoredRefusal(f"Invalid {run} RTL evidence digest.")
    if reference != rtl:
        raise AuthoredRefusal(f"The {run} trace digests disagree.")
    return reference


def validated_cosim_trace_digest(report: Mapping[str, object]) -> str:
    """Check the internal consistency of a successful co-simulation report.

    Parameters
    ----------
    report : Mapping[str, object]
        Requested traces and optional stress evidence from the same simulation.

    Returns
    -------
    str
        Common requested trace digest. This check does not replay the simulation.

    Raises
    ------
    AuthoredRefusal
        If the success claim lacks matching evidence for any reported run.
    """
    if report.get("schema_version") != "studio.cosim-parity.v1":
        raise AuthoredRefusal("Expected co-simulation schema studio.cosim-parity.v1.")
    if (
        report.get("status") != "completed"
        or report.get("bit_exact") is not True
        or report.get("first_mismatch") is not None
    ):
        raise AuthoredRefusal("Selected RTL co-simulation is not bit-exact and completed.")
    if "stress" in report:
        stress = report["stress"]
        if (
            not isinstance(stress, Mapping)
            or stress.get("bit_exact") is not True
            or stress.get("first_mismatch") is not None
        ):
            raise AuthoredRefusal("Inconsistent stress evidence.")
        _matching_trace_digest(
            stress.get("reference_trace_sha256"), stress.get("rtl_trace_sha256"), "stress"
        )
    reference, rtl = report.get("reference"), report.get("rtl")
    return _matching_trace_digest(
        reference.get("trace_sha256") if isinstance(reference, Mapping) else None,
        rtl.get("trace_sha256") if isinstance(rtl, Mapping) else None,
        "requested",
    )
