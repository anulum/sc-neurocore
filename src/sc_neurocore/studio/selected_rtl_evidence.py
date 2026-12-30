# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — evidence that a selected RTL source brings to synthesis

"""Judge the compile and co-simulation records that come with a selected RTL source.

Synthesis and place and route run only for RTL that the Studio compiled from a known
source and whose traces equal those of the bit-true kernel. Both records are documents of
the caller, so every field is checked here, and each refusal is an authored sentence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from sc_neurocore.compiler.verilog_compiler_config import FUNCTION_LOWERINGS
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.compile_traceability import (
    STUDIO_COMPILE_TRACEABILITY_SCHEMA_VERSION,
    validated_cosim_trace_digest,
)

#: Fields of a catalogue model that the compiled and the simulated circuit share.
_SHARED_FIELDS = (
    "dt",
    "function_lowering",
    "integrator",
    "model_name",
    "q_format",
    "rng_seed",
    "schema_name",
    "schema_sha256",
)


def selected_rtl_chain(
    verilog_source: str,
    *,
    compile_traceability: Mapping[str, object],
    cosim_parity: Mapping[str, object],
) -> dict[str, object]:
    """Return the digests that bind an RTL source to its compile and co-simulation records.

    Parameters
    ----------
    verilog_source : str
        The RTL that is to be synthesised.
    compile_traceability : Mapping[str, object]
        The record of the compiler for this source, ``studio.compile-traceability.v1``.
    cosim_parity : Mapping[str, object]
        The report of its bit-exact co-simulation, ``studio.cosim-parity.v1``.

    Returns
    -------
    dict[str, object]
        Digests of the source, the compile input, both records and the common trace, with
        the names of the model and the module.

    Raises
    ------
    AuthoredRefusal
        The source is no encodable text, or a record is malformed, incomplete, altered or
        belongs to another source.
    """
    try:
        source = verilog_source.encode("utf-8")
    except UnicodeEncodeError:
        raise AuthoredRefusal("Selected RTL holds half of a surrogate pair.") from None
    rtl_sha256 = hashlib.sha256(source).hexdigest()
    source_payload, output, trace_sha256 = _compile_record(compile_traceability, rtl_sha256)
    trace_digest = validated_cosim_trace_digest(cosim_parity)
    rtl = cosim_parity.get("rtl")
    configuration = cosim_parity.get("configuration")
    if not isinstance(rtl, Mapping) or not isinstance(configuration, Mapping):
        raise AuthoredRefusal("Selected RTL co-simulation evidence is malformed.")
    if rtl.get("source_sha256") != rtl_sha256:
        raise AuthoredRefusal("Selected RTL does not match the co-simulated source digest.")
    if compile_traceability["source"] == "model":
        _require_matching_model_configuration(configuration, source_payload)
    elif configuration.get("compile_input_sha256") != compile_traceability["input_sha256"]:
        raise AuthoredRefusal("Selected authored RTL compile/co-simulation inputs do not match.")
    if cosim_parity.get("module_name") != output.get("module_name"):
        raise AuthoredRefusal("Selected RTL compile/co-simulation module does not match.")
    return {
        "compile_input_sha256": compile_traceability["input_sha256"],
        "compile_traceability_sha256": trace_sha256,
        "cosim_reference_trace_sha256": trace_digest,
        "cosim_rtl_trace_sha256": trace_digest,
        "model_name": source_payload.get("model_name"),
        "module_name": output.get("module_name"),
        "rtl_sha256": rtl_sha256,
    }


def _compile_record(
    record: Mapping[str, object], rtl_sha256: str
) -> tuple[Mapping[str, object], Mapping[str, object], str]:
    """Return source payload, output and digest of a sound compile record of this RTL."""
    if record.get("schema_version") != STUDIO_COMPILE_TRACEABILITY_SCHEMA_VERSION:
        raise AuthoredRefusal(
            "Selected RTL terminal requires studio.compile-traceability.v1 evidence."
        )
    source = record.get("source")
    if source not in ("model", "authored-equation"):
        raise AuthoredRefusal(
            "Selected RTL terminal requires catalogue-model or authored-equation compile evidence."
        )
    if record.get("status") != "completed":
        raise AuthoredRefusal("Selected RTL compile evidence is not completed.")
    output = record.get("output")
    source_payload = record.get("source_payload")
    if not isinstance(output, Mapping) or not isinstance(source_payload, Mapping):
        raise AuthoredRefusal("Selected RTL compile evidence is malformed.")
    if output.get("rtl_sha256") != rtl_sha256:
        raise AuthoredRefusal("Selected RTL does not match the compile output digest.")
    sealed = _browser_stable_source(source_payload) if source == "model" else source_payload
    if record.get("input_sha256") != _record_sha256(sealed):
        raise AuthoredRefusal("Selected RTL compile input digest is invalid.")
    content = {key: value for key, value in record.items() if key != "traceability_sha256"}
    digest = _record_sha256({**content, "source_payload": sealed})
    if record.get("traceability_sha256") != digest:
        raise AuthoredRefusal("Selected RTL compile traceability digest is invalid.")
    return source_payload, output, digest


def _require_matching_model_configuration(
    configuration: Mapping[str, object], source_payload: Mapping[str, object]
) -> None:
    """Require the full selected catalogue configuration to match both records."""
    for key in _SHARED_FIELDS:
        if configuration.get(key) != source_payload.get(key):
            raise AuthoredRefusal(
                f"Selected RTL compile/co-simulation field {key!r} does not match."
            )
    # Earlier records omitted the choice on both sides. Do not reinterpret them
    # using the default of the compiler installed today.
    if "function_lowering" in source_payload or "function_lowering" in configuration:
        choice = source_payload.get("function_lowering")
        contract = configuration.get("numeric_contract")
        if (
            choice not in FUNCTION_LOWERINGS
            or not isinstance(contract, Mapping)
            or contract.get("function_lowering") != choice
        ):
            raise AuthoredRefusal(
                "Selected RTL function_lowering disagrees with its numeric contract."
            )


def _browser_stable_source(source_payload: Mapping[str, object]) -> dict[str, object]:
    """Restore the float fields of a model after the JSON round trip of a browser."""
    dt = _as_float(source_payload.get("dt"))
    if dt is None:
        raise AuthoredRefusal("Selected RTL compile source dt is invalid.")
    params = source_payload.get("params")
    if not isinstance(params, Mapping):
        raise AuthoredRefusal("Selected RTL compile source parameters are invalid.")
    values = {
        name: _as_float(value) if isinstance(name, str) else None for name, value in params.items()
    }
    if None in values.values():
        raise AuthoredRefusal("Selected RTL compile source parameters are invalid.")
    return {**source_payload, "dt": dt, "params": values}


def _as_float(value: object) -> float | None:
    """Return a JSON number as a float, or nothing for another value or one without a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _record_sha256(payload: Mapping[str, object]) -> str:
    """Return the digest that the compiler states over the canonical JSON of a record."""
    try:
        text = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError, RecursionError):
        raise AuthoredRefusal(
            "Selected RTL compile evidence holds a value that JSON cannot carry."
        ) from None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = ["selected_rtl_chain"]
