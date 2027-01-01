# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic backpropagation SC-NIR export manifest

"""Export a trained stochastic product as SC-NIR metadata and as Verilog.

The export manifest describes the training run and its three streams: the input, the
weight and their product. The handoff directory holds the circuit that multiplies the
input stream with one of the trained weights: two generated stream sources, a ROM with
the weights and a top module that counts the ones of the product.

The two sources of the circuit are independent. The trained correlation is the limit the
SC-NIR document sets for them, not something the circuit adds; it moves the expected
product by at most its own size.
A bias is added after the count is read and is not part of the circuit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, cast

from sc_neurocore.ir.scnir_handoff_audit import (
    SCNIR_HDL_HANDOFF_MANIFEST_VERSION,
    SCNIRHDLHandoffAuditReport,
    audit_scnir_hdl_handoff,
)
from sc_neurocore.ir.scnir_schema import (
    SCNIR_SCHEMA_VERSION,
    SCNIRDocument,
    scnir_from_dict,
    scnir_to_dict,
    validate_scnir_dict,
)

from ._sc_streams import LFSR_TAP_MASKS
from ._stochastic_product_hdl import StochasticProductCircuit, build_stochastic_product_circuit
from .sc_estimators import DifferentiableSCConfig

STOCHASTIC_BACKPROP_EXPORT_SCHEMA_VERSION = "sc-neurocore.stochastic-backprop-export.v1"
STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY = "local_simulation_and_executable_hdl_parity"
_INPUT_STREAM = "stochastic_backprop.input"
_WEIGHT_STREAM = "stochastic_backprop.weight"
_PRODUCT_STREAM = "stochastic_backprop.product"
_SOURCE_KINDS = {
    "sobol": "sobol",
    "low_discrepancy": "sobol",
    "halton": "halton",
    "lfsr": "lfsr",
    "bernoulli": "replay",
}
_VERILOG_HEADER = "\n".join(
    [
        "// SPDX-License-Identifier: AGPL-3.0-or-later",
        "// Commercial license available",
        "// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.",
        "// © Code 2020–2026 Miroslav Šotek. All rights reserved.",
        "// ORCID: 0009-0009-3560-0851",
        "// Contact: www.anulum.li | protoscience@anulum.li",
        "// SC-NeuroCore — Generated stochastic backpropagation SC-NIR handoff HDL",
        "",
    ]
)


def build_stochastic_backprop_export_manifest(
    benchmark_report: Mapping[str, Any],
    sc_config: DifferentiableSCConfig,
    *,
    producer: str = "sc-neurocore.training.stochastic_backprop_export",
    replay_uri: str = "benchmarks/results/stochastic_backprop_benchmark.json",
) -> dict[str, Any]:
    """Describe a training run and its three streams as an SC-NIR export manifest.

    Parameters
    ----------
    benchmark_report : Mapping[str, Any]
        Report of ``build_stochastic_backprop_benchmark``.
    sc_config : DifferentiableSCConfig
        Configuration the run ended with; it must agree with the report.
    producer : str, default="sc-neurocore.training.stochastic_backprop_export"
        Name the SC-NIR document gives as its producer.
    replay_uri : str, default="benchmarks/results/stochastic_backprop_benchmark.json"
        Where the product stream of the run is recorded.

    Returns
    -------
    dict[str, Any]
        JSON-ready manifest with the training setup, the trained parameters, the
        evidence and the SC-NIR document.

    Raises
    ------
    ValueError
        If the report misses a part, claims a hardware measurement or disagrees with the
        configuration.
    """
    _validate_benchmark_matches_config(benchmark_report, sc_config)
    scnir_document = _build_scnir_document(sc_config, producer=producer, replay_uri=replay_uri)
    validate_scnir_dict(scnir_document)

    stream_evidence = _mapping(benchmark_report["stream_evidence"], "stream_evidence")
    loss = _mapping(benchmark_report["loss"], "loss")
    objective_terms = _mapping(benchmark_report["objective_terms"], "objective_terms")
    training = _mapping(benchmark_report["training"], "training")

    manifest = {
        "schema_version": STOCHASTIC_BACKPROP_EXPORT_SCHEMA_VERSION,
        "evidence_boundary": STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY,
        "scnir_schema_version": SCNIR_SCHEMA_VERSION,
        "training": {
            "bitstream_length": sc_config.bitstream_length,
            "encoding": sc_config.encoding,
            "generator": sc_config.generator,
            "estimator": sc_config.estimator,
            "input_seed": sc_config.input_seed,
            "weight_seed": sc_config.weight_seed,
            "correlation": sc_config.correlation,
            "steps": training["steps"],
            "learning_rate": training["learning_rate"],
            "joint_design": _joint_design_export(benchmark_report, sc_config),
            "trained_parameters": dict(
                _mapping(benchmark_report["trained_parameters"], "trained_parameters")
            ),
        },
        "evidence": {
            "benchmark_schema_version": benchmark_report["schema_version"],
            "evidence_class": benchmark_report["evidence_class"],
            "evidence_boundary": benchmark_report["evidence_boundary"],
            "hardware_measurement_claimed": benchmark_report["hardware_measurement_claimed"],
            "initial_loss": loss["initial"],
            "final_loss": loss["final"],
            "sampled_product_mae": stream_evidence["sampled_product_mae"],
            "input_max_abs_correlation": stream_evidence["input_max_abs_correlation"],
            "weight_max_abs_correlation": stream_evidence["weight_max_abs_correlation"],
            "objective_total": objective_terms["total"],
            "estimator_variance": _estimator_variance_export(benchmark_report),
        },
        "scnir_document": scnir_document,
    }
    _validate_manifest(manifest)
    return manifest


def _estimator_variance_export(benchmark_report: Mapping[str, Any]) -> dict[str, Any]:
    raw_estimator_variance = benchmark_report.get("estimator_variance")
    if raw_estimator_variance is None:
        return {"available": False}
    estimator_variance = _mapping(raw_estimator_variance, "estimator_variance")
    estimators = _mapping(estimator_variance["estimators"], "estimator_variance.estimators")
    exported_estimators: dict[str, dict[str, Any]] = {}
    for estimator_name in ("pathwise_relaxation", "straight_through", "score_function"):
        estimator = _mapping(estimators[estimator_name], f"estimator_variance.{estimator_name}")
        exported_estimators[estimator_name] = {
            "assumption": estimator["assumption"],
            "mean": estimator["mean"],
            "variance": estimator["variance"],
            "absolute_bias": estimator["absolute_bias"],
        }
    return {
        "available": True,
        "sample_count": estimator_variance["sample_count"],
        "bitstream_length": estimator_variance["bitstream_length"],
        "reference": estimator_variance["reference"],
        "estimators": exported_estimators,
    }


def _joint_design_export(
    benchmark_report: Mapping[str, Any],
    sc_config: DifferentiableSCConfig,
) -> dict[str, Any]:
    raw_joint_design = benchmark_report.get("joint_design")
    if raw_joint_design is None:
        return {"enabled": False}
    joint_design = _mapping(raw_joint_design, "joint_design")
    final = _mapping(joint_design["final"], "joint_design.final")
    selected_length = int(final["selected_bitstream_length"])
    selected_encoding = str(final["selected_encoding"])
    selected_correlation = float(final["correlation"])
    if selected_length != sc_config.bitstream_length:
        raise ValueError("joint_design final selected_bitstream_length must match sc_config")
    if selected_encoding != sc_config.encoding:
        raise ValueError("joint_design final selected_encoding must match sc_config")
    if selected_correlation != float(sc_config.correlation):
        raise ValueError("joint_design final correlation must match sc_config")
    return {
        "enabled": bool(joint_design["enabled"]),
        "selected_bitstream_length": selected_length,
        "selected_encoding": selected_encoding,
        "correlation": selected_correlation,
        "expected_bitstream_length": float(final["expected_bitstream_length"]),
        "length_probabilities": list(final["length_probabilities"]),
        "encoding_probabilities": list(final["encoding_probabilities"]),
    }


def write_stochastic_backprop_export_manifest(
    path: str | Path,
    benchmark_report: Mapping[str, Any],
    sc_config: DifferentiableSCConfig,
    *,
    producer: str = "sc-neurocore.training.stochastic_backprop_export",
    replay_uri: str = "benchmarks/results/stochastic_backprop_benchmark.json",
) -> Path:
    """Write the export manifest of a training run as canonical JSON.

    Parameters
    ----------
    path : str | Path
        File to write; missing parent directories are created.
    benchmark_report : Mapping[str, Any]
        Report of ``build_stochastic_backprop_benchmark``.
    sc_config : DifferentiableSCConfig
        Configuration the run ended with.
    producer : str, default="sc-neurocore.training.stochastic_backprop_export"
        Name the SC-NIR document gives as its producer.
    replay_uri : str, default="benchmarks/results/stochastic_backprop_benchmark.json"
        Where the product stream of the run is recorded.

    Returns
    -------
    Path
        The written file.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = build_stochastic_backprop_export_manifest(
        benchmark_report,
        sc_config,
        producer=producer,
        replay_uri=replay_uri,
    )
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def write_stochastic_backprop_handoff_bundle(
    export_manifest: Mapping[str, Any],
    output_dir: str | Path,
    *,
    module_name: str = "stochastic_backprop_handoff",
) -> SCNIRHDLHandoffAuditReport:
    """Write the circuit of the trained product and audit the directory.

    The top module takes a signed Q1.15 input and the address of a weight, runs for one
    bitstream after reset and holds the number of ones of the product in
    ``product_ones`` once ``done`` is high. Nothing is written unless the whole circuit
    can be generated.

    Parameters
    ----------
    export_manifest : Mapping[str, Any]
        Manifest of :func:`build_stochastic_backprop_export_manifest`.
    output_dir : str | Path
        Directory to write; it is created when it is missing.
    module_name : str, default="stochastic_backprop_handoff"
        Name of the top module and of its file.

    Returns
    -------
    SCNIRHDLHandoffAuditReport
        Audit of the written directory.

    Raises
    ------
    ValueError
        If the manifest is not supported or holds no joint design, or if the trained
        product has no hardware form: the ``bernoulli`` and ``halton`` generators and the
        32-bit register have no generated source, and some register seeds that suit the
        software give dependent streams in the hardware.
    """
    _validate_manifest(export_manifest)
    training = _mapping(export_manifest["training"], "training")
    parameters = _mapping(training["trained_parameters"], "training.trained_parameters")
    document = _hardware_document(export_manifest)
    circuit = build_stochastic_product_circuit(
        document, parameters["weight"], module_name=module_name
    )
    parity = _trained_design_parity(training, circuit)
    texts = {
        "scnir_document.json": _json_text(scnir_to_dict(document)),
        "scnir_source_manifest.json": _json_text(
            _source_manifest(document, circuit, module_name=module_name)
        ),
        "stochastic_backprop_trained_design_parity.json": _json_text(parity),
        "stochastic_backprop_trained_design.v": _trained_design_module(parity),
        **{
            f"{name}.v": f"{_VERILOG_HEADER}{source.rstrip()}\n"
            for name, source in circuit.modules.items()
        },
    }
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (root / name).write_bytes(text.encode("utf-8"))
    return audit_scnir_hdl_handoff(root)


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _hardware_document(export_manifest: Mapping[str, Any]) -> SCNIRDocument:
    """Return the document of the two streams that have a source of their own."""
    document = scnir_from_dict(_mapping(export_manifest["scnir_document"], "scnir_document"))
    streams = {stream.stream_id: stream for stream in document.streams}
    if set(streams) != {_INPUT_STREAM, _WEIGHT_STREAM, _PRODUCT_STREAM}:
        raise ValueError("scnir_document must hold the input, weight and product streams")
    return replace(document, streams=(streams[_INPUT_STREAM], streams[_WEIGHT_STREAM]))


def _source_manifest(
    document: SCNIRDocument, circuit: StochasticProductCircuit, *, module_name: str
) -> dict[str, Any]:
    input_stream, weight_stream = document.streams
    return {
        "schema_version": SCNIR_HDL_HANDOFF_MANIFEST_VERSION,
        "module_name": module_name,
        "bitstream_length": input_stream.bitstream_length,
        "source_kind": input_stream.source.kind,
        "interconnect": "direct",
        "q_format": "Q1.15",
        "total_neurons": 0,
        "total_synapses": sum(map(len, circuit.weight_words)),
        "scnir_stream_count": len(circuit.sources),
        "scnir_signal_kinds": {input_stream.signal_kind: 1, weight_stream.signal_kind: 1},
        "scnir_signal_routes": {
            "spike": "direct_wire",
            "weight": "stochastic_source_module",
        },
        "scnir_external_inputs": [],
        "scnir_hierarchy_instance_count": 0,
        "scnir_hierarchy_port_count": 0,
        "sources": [source.as_dict() for source in circuit.sources],
    }


def _validate_benchmark_matches_config(
    benchmark_report: Mapping[str, Any],
    sc_config: DifferentiableSCConfig,
) -> None:
    for key in (
        "schema_version",
        "evidence_class",
        "evidence_boundary",
        "hardware_measurement_claimed",
        "sc_config",
        "training",
        "loss",
        "objective_terms",
        "stream_evidence",
        "trained_parameters",
    ):
        if key not in benchmark_report:
            raise ValueError(f"benchmark_report missing {key}")
    if benchmark_report["hardware_measurement_claimed"] is not False:
        raise ValueError("benchmark_report must not claim hardware measurement")
    if benchmark_report["evidence_boundary"] != STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY:
        raise ValueError(
            f"benchmark_report evidence_boundary must be {STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY!r}"
        )

    report_config = _mapping(benchmark_report["sc_config"], "sc_config")
    expected = {
        "bitstream_length": sc_config.bitstream_length,
        "encoding": sc_config.encoding,
        "generator": sc_config.generator,
        "estimator": sc_config.estimator,
        "input_seed": sc_config.input_seed,
        "weight_seed": sc_config.weight_seed,
        "correlation": sc_config.correlation,
    }
    for key, expected_value in expected.items():
        if report_config.get(key) != expected_value:
            raise ValueError(
                f"benchmark_report sc_config {key} mismatch: "
                f"expected {expected_value!r}, got {report_config.get(key)!r}"
            )


def _trained_design_parity(
    training: Mapping[str, Any], circuit: StochasticProductCircuit
) -> dict[str, Any]:
    joint_design = _mapping(training["joint_design"], "training.joint_design")
    if joint_design.get("enabled") is not True:
        raise ValueError("training.joint_design must be enabled for trained-design parity")
    encoding = str(joint_design["selected_encoding"])
    return {
        "SPDX-License-Identifier": "AGPL-3.0-or-later",
        "schema_version": "sc-neurocore.stochastic-backprop-trained-design-parity.v1",
        "hardware_measurement_claimed": False,
        "module_name": "stochastic_backprop_trained_design",
        "selected_bitstream_length": int(joint_design["selected_bitstream_length"]),
        "selected_encoding": encoding,
        "expected_bitstream_length_q16": _q16(float(joint_design["expected_bitstream_length"])),
        "correlation_q16": _q16(float(joint_design["correlation"])),
        "encoding_bipolar": encoding == "bipolar",
        "weight_q15": [list(row) for row in circuit.weight_words],
    }


def _trained_design_module(parity: Mapping[str, Any]) -> str:
    length = parity["selected_bitstream_length"]
    expected_length = parity["expected_bitstream_length_q16"]
    return "\n".join(
        [
            _VERILOG_HEADER.rstrip(),
            "module stochastic_backprop_trained_design (",
            "    output [31:0] selected_bitstream_length,",
            "    output [31:0] expected_bitstream_length_q16,",
            "    output signed [31:0] correlation_q16,",
            "    output encoding_bipolar",
            ");",
            f"localparam [31:0] SELECTED_BITSTREAM_LENGTH = 32'd{length};",
            f"localparam [31:0] EXPECTED_BITSTREAM_LENGTH_Q16 = 32'd{expected_length};",
            f"localparam signed [31:0] CORRELATION_Q16 = {_signed_word(parity['correlation_q16'])};",
            f"localparam ENCODING_BIPOLAR = 1'b{int(parity['encoding_bipolar'])};",
            "assign selected_bitstream_length = SELECTED_BITSTREAM_LENGTH;",
            "assign expected_bitstream_length_q16 = EXPECTED_BITSTREAM_LENGTH_Q16;",
            "assign correlation_q16 = CORRELATION_Q16;",
            "assign encoding_bipolar = ENCODING_BIPOLAR;",
            "endmodule",
            "",
        ]
    )


def _signed_word(value: int) -> str:
    return f"-32'sd{-value}" if value < 0 else f"32'sd{value}"


def _q16(value: float) -> int:
    return int(round(value * 65_536.0))


def _build_scnir_document(
    sc_config: DifferentiableSCConfig,
    *,
    producer: str,
    replay_uri: str,
) -> dict[str, Any]:
    trained_limit = abs(float(sc_config.correlation))
    streams = [
        _stream(
            sc_config,
            stream_id=_INPUT_STREAM,
            signal_kind="spike",
            source=_generated_source(sc_config, seed=sc_config.input_seed, dimension=1),
            constraints=[_constraint(_WEIGHT_STREAM, trained_limit)],
        ),
        _stream(
            sc_config,
            stream_id=_WEIGHT_STREAM,
            signal_kind="weight",
            source=_generated_source(sc_config, seed=sc_config.weight_seed, dimension=2),
            constraints=[_constraint(_INPUT_STREAM, trained_limit)],
        ),
        _stream(
            sc_config,
            stream_id=_PRODUCT_STREAM,
            signal_kind="spike",
            source={**_empty_source(), "kind": "replay", "replay_uri": replay_uri},
            constraints=[_constraint(_INPUT_STREAM, 1.0), _constraint(_WEIGHT_STREAM, 1.0)],
        ),
    ]
    return {
        "schema_version": SCNIR_SCHEMA_VERSION,
        "producer": producer,
        "streams": streams,
        "hierarchy": [],
    }


def _stream(
    sc_config: DifferentiableSCConfig,
    *,
    stream_id: str,
    signal_kind: str,
    source: Mapping[str, Any],
    constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "stream_id": stream_id,
        "layer": "stochastic_backprop_training",
        "bitstream_length": sc_config.bitstream_length,
        "encoding": sc_config.encoding,
        "signal_kind": signal_kind,
        "precision": {
            "signed": sc_config.encoding == "bipolar",
            "total_bits": 16,
            "fractional_bits": 15,
            "accumulator_bits": 32,
            "rounding": "stochastic",
            "overflow": "saturate",
        },
        "source": dict(source),
        "delay_steps": 0,
        "transforms": [],
        "correlation_constraints": constraints,
        "online_learning": None,
    }


def _constraint(peer_stream_id: str, max_abs_correlation: float) -> dict[str, Any]:
    return {
        "peer_stream_id": peer_stream_id,
        "policy": "max_correlation",
        "max_abs_correlation": max_abs_correlation,
        "seed_domain": "stochastic_backprop_training",
    }


def _empty_source() -> dict[str, Any]:
    return {
        "seed": None,
        "lfsr_polynomial": None,
        "tap_mask": None,
        "sobol_dimension": None,
        "halton_base": None,
        "replay_uri": None,
        "hardware_id": None,
    }


def _generated_source(
    sc_config: DifferentiableSCConfig, *, seed: int, dimension: int
) -> dict[str, Any]:
    kind = _SOURCE_KINDS[sc_config.generator]
    specific: dict[str, Any]
    if kind == "sobol":
        specific = {"sobol_dimension": dimension}
    elif kind == "halton":
        specific = {"halton_base": 2 if dimension == 1 else 3}
    elif kind == "lfsr":
        polynomial = str(sc_config.lfsr_polynomial)
        specific = {
            "lfsr_polynomial": polynomial.replace("+", " + "),
            "tap_mask": LFSR_TAP_MASKS[polynomial],
        }
    else:
        specific = {"replay_uri": "deterministic_bernoulli_training_replay"}
    return {**_empty_source(), "kind": kind, "seed": seed, **specific}


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest["schema_version"] != STOCHASTIC_BACKPROP_EXPORT_SCHEMA_VERSION:
        raise ValueError("manifest schema_version is unsupported")
    if manifest["evidence_boundary"] != STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY:
        raise ValueError("manifest evidence_boundary is unsupported")
    if manifest["scnir_schema_version"] != SCNIR_SCHEMA_VERSION:
        raise ValueError("manifest scnir_schema_version is unsupported")
    validate_scnir_dict(_mapping(manifest["scnir_document"], "scnir_document"))


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return cast(Mapping[str, Any], value)
