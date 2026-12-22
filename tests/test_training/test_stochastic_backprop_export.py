# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for stochastic backpropagation export manifest
"""Tests of the training export: its SC-NIR manifest and the circuit it writes."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, get_args

import pytest

# torch is an optional extra (`training`, `research`, `full`). This module
# cannot run without it, so it skips rather than failing collection in an
# environment installed with `dev` alone.
pytest.importorskip("torch")

from sc_neurocore.benchmarks.stochastic_backprop import build_stochastic_backprop_benchmark
from sc_neurocore.ir.scnir_handoff_audit import audit_scnir_hdl_handoff
from sc_neurocore.ir.scnir_schema import SCNIR_SCHEMA_VERSION, validate_scnir_dict
from sc_neurocore.training._sc_streams import (
    LFSR_TAP_MASKS,
    PRODUCT_TOLERANCE,
    SCGenerator,
    generated_lfsr_seeds_are_independent,
)
from sc_neurocore.training.sc_estimators import DifferentiableSCConfig
from sc_neurocore.training.stochastic_backprop_export import (
    STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY,
    STOCHASTIC_BACKPROP_EXPORT_SCHEMA_VERSION,
    build_stochastic_backprop_export_manifest,
    write_stochastic_backprop_export_manifest,
    write_stochastic_backprop_handoff_bundle,
)

SIXTEEN = "x^16+x^14+x^13+x^11+1"
THIRTY_TWO = "x^32+x^22+x^2+x+1"
TOP = "stochastic_backprop_handoff"

needs_icarus = pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog runs the generated circuit",
)


@pytest.fixture(scope="module")
def trained() -> dict[str, Any]:
    """Return the report of one short training run."""
    return build_stochastic_backprop_benchmark(bitstream_length=256, steps=8)


def _config(report: Mapping[str, Any], polynomial: str | None = None) -> DifferentiableSCConfig:
    return DifferentiableSCConfig(**report["sc_config"], lfsr_polynomial=polynomial)


def _designed(
    trained: Mapping[str, Any],
    *,
    weight: list[Any] | None = None,
    polynomial: str | None = None,
    **config: Any,
) -> dict[str, Any]:
    """Return the manifest of the run with another selected design or other weights."""
    report = deepcopy(dict(trained))
    report["sc_config"].update(config)
    design = report["sc_config"]
    report["joint_design"]["final"].update(
        selected_bitstream_length=design["bitstream_length"],
        selected_encoding=design["encoding"],
        correlation=design["correlation"],
    )
    if weight is not None:
        report["trained_parameters"]["weight"] = weight
    return build_stochastic_backprop_export_manifest(report, _config(report, polynomial))


def _run_verilog(directory: Path, testbench: list[str]) -> list[str]:
    """Run a testbench over every module of a directory and return what it prints."""
    bench = directory / "bench.sv"
    bench.write_bytes("\n".join(["module bench;", *testbench, "endmodule", ""]).encode())
    program = directory / "bench.vvp"
    sources = sorted(str(path) for path in directory.glob("*.v"))
    subprocess.run(
        ["iverilog", "-g2012", "-s", "bench", "-o", str(program), *sources, str(bench)],
        check=True,
        capture_output=True,
        text=True,
    )
    finished = subprocess.run(["vvp", str(program)], check=True, capture_output=True, text=True)
    return [line for line in finished.stdout.splitlines() if not line.startswith(str(bench))]


def _products(directory: Path, cases: list[tuple[int, int]], address_bits: int) -> list[int]:
    """Run one bitstream per input word and weight address and return the counts of ones."""
    steps = [
        f"    rst_n = 0; value = {word}; address = {address}; @(negedge clk);"
        " rst_n = 1; wait (done); repeat (3) @(negedge clk);"
        ' $display("%0d", ones);'
        for word, address in cases
    ]
    printed = _run_verilog(
        directory,
        [
            "  reg clk = 0, rst_n = 0; reg signed [15:0] value;",
            f"  reg [{address_bits - 1}:0] address; wire bit_out, done; wire [31:0] ones;",
            f"  {TOP} dut (.clk(clk), .rst_n(rst_n), .input_value(value),",
            "    .weight_address(address), .product_bit(bit_out), .product_ones(ones),",
            "    .done(done));",
            "  always #1 clk = ~clk;",
            "  initial begin",
            *steps,
            "    $finish;",
            "  end",
        ],
    )
    return [int(line) for line in printed]


def test_export_manifest_contains_valid_scnir_stream_metadata(trained: dict[str, Any]) -> None:
    """The manifest carries the run, its parameters, its evidence and three streams."""
    manifest = build_stochastic_backprop_export_manifest(trained, _config(trained))
    scnir_document = manifest["scnir_document"]

    assert manifest["schema_version"] == STOCHASTIC_BACKPROP_EXPORT_SCHEMA_VERSION
    assert manifest["evidence_boundary"] == STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY
    assert manifest["scnir_schema_version"] == SCNIR_SCHEMA_VERSION
    training = manifest["training"]
    assert training["estimator"] == "pathwise_relaxation"
    assert training["trained_parameters"] == trained["trained_parameters"]
    assert training["joint_design"]["enabled"] is True
    assert training["joint_design"]["selected_bitstream_length"] == 256
    evidence = manifest["evidence"]
    assert evidence["benchmark_schema_version"] == trained["schema_version"]
    assert evidence["evidence_boundary"] == STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY
    assert evidence["hardware_measurement_claimed"] is False
    assert evidence["sampled_product_mae"] == trained["stream_evidence"]["sampled_product_mae"]
    variance = evidence["estimator_variance"]
    assert variance["sample_count"] == trained["estimator_variance"]["sample_count"]
    assert variance["estimators"]["score_function"]["variance"] > 0.0
    validate_scnir_dict(scnir_document)

    streams = {stream["stream_id"]: stream for stream in scnir_document["streams"]}
    assert set(streams) == {
        "stochastic_backprop.input",
        "stochastic_backprop.weight",
        "stochastic_backprop.product",
    }
    assert streams["stochastic_backprop.input"]["source"]["kind"] == "sobol"
    assert streams["stochastic_backprop.input"]["source"]["seed"] == 101
    assert streams["stochastic_backprop.weight"]["signal_kind"] == "weight"
    assert streams["stochastic_backprop.weight"]["source"]["seed"] == 211
    product = streams["stochastic_backprop.product"]
    assert product["source"]["kind"] == "replay"
    peer = product["correlation_constraints"][0]["peer_stream_id"]
    assert peer == "stochastic_backprop.input"


SOURCES: dict[str, tuple[str | None, dict[str, Any], dict[str, Any]]] = {
    "sobol": (None, {"sobol_dimension": 1}, {"sobol_dimension": 2}),
    "low_discrepancy": (None, {"sobol_dimension": 1}, {"sobol_dimension": 2}),
    "halton": (None, {"halton_base": 2}, {"halton_base": 3}),
    "bernoulli": (
        None,
        {"replay_uri": "deterministic_bernoulli_training_replay"},
        {"replay_uri": "deterministic_bernoulli_training_replay"},
    ),
    "lfsr": (
        THIRTY_TWO,
        {"lfsr_polynomial": "x^32 + x^22 + x^2 + x + 1", "tap_mask": 0x8020_0003},
        {"lfsr_polynomial": "x^32 + x^22 + x^2 + x + 1", "tap_mask": 0x8020_0003},
    ),
}


@pytest.mark.parametrize("generator", get_args(SCGenerator))
def test_every_generator_is_described_by_its_own_source(
    trained: dict[str, Any], generator: str
) -> None:
    """Both operands name the source the training read, with its own parameters."""
    polynomial, for_input, for_weight = SOURCES[generator]

    manifest = _designed(trained, generator=generator, polynomial=polynomial)

    kinds = {"low_discrepancy": "sobol", "bernoulli": "replay"}
    streams = manifest["scnir_document"]["streams"]
    for stream, seed, expected in zip(streams, (101, 211), (for_input, for_weight), strict=False):
        named = {key: value for key, value in stream["source"].items() if value is not None}
        assert named == {"kind": kinds.get(generator, generator), "seed": seed, **expected}


def test_the_tap_mask_belongs_to_the_polynomial(trained: dict[str, Any]) -> None:
    """The sixteen-bit register is not described with the taps of the other one."""
    manifest = _designed(trained, generator="lfsr", polynomial=SIXTEEN)

    masks = [stream["source"]["tap_mask"] for stream in manifest["scnir_document"]["streams"]]
    assert masks == [LFSR_TAP_MASKS[SIXTEEN], LFSR_TAP_MASKS[SIXTEEN], None]


def test_a_report_without_optional_parts_is_exported_as_such(trained: dict[str, Any]) -> None:
    """A run without a joint design or variance study says so in the manifest."""
    report = {
        key: value
        for key, value in trained.items()
        if key not in {"joint_design", "estimator_variance"}
    }

    manifest = build_stochastic_backprop_export_manifest(report, _config(report))

    assert manifest["training"]["joint_design"] == {"enabled": False}
    assert manifest["evidence"]["estimator_variance"] == {"available": False}


@pytest.mark.parametrize(
    "part",
    [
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
    ],
)
def test_a_report_that_misses_a_part_is_refused(trained: dict[str, Any], part: str) -> None:
    """The missing part is named."""
    report = {key: value for key, value in trained.items() if key != part}

    with pytest.raises(ValueError, match=f"benchmark_report missing {part}"):
        build_stochastic_backprop_export_manifest(report, _config(trained))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"evidence_boundary": "physical_hardware_measurement"}, "evidence_boundary must be"),
        ({"hardware_measurement_claimed": True}, "must not claim hardware measurement"),
        ({"loss": [0.4, 0.1]}, "loss must be a mapping"),
        ({"trained_parameters": [[0.5]]}, "trained_parameters must be a mapping"),
    ],
)
def test_unsupported_evidence_is_refused(
    trained: dict[str, Any], change: dict[str, Any], message: str
) -> None:
    """A claim of a hardware measurement or a part of the wrong shape stops the export."""
    with pytest.raises(ValueError, match=message):
        build_stochastic_backprop_export_manifest({**trained, **change}, _config(trained))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bitstream_length", 128),
        ("encoding", "unipolar"),
        ("generator", "bernoulli"),
        ("estimator", "score_function"),
        ("input_seed", 102),
        ("weight_seed", 212),
        ("correlation", 0.1),
    ],
)
def test_a_configuration_that_is_not_the_one_of_the_report_is_refused(
    trained: dict[str, Any], field: str, value: Any
) -> None:
    """Each field of the configuration must agree with the report."""
    config = DifferentiableSCConfig(**{**trained["sc_config"], field: value})

    with pytest.raises(ValueError, match=f"sc_config {field} mismatch"):
        build_stochastic_backprop_export_manifest(trained, config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selected_bitstream_length", 512),
        ("selected_encoding", "unipolar"),
        ("correlation", 0.5),
    ],
)
def test_a_joint_design_that_is_not_the_configured_one_is_refused(
    trained: dict[str, Any], field: str, value: Any
) -> None:
    """The selected design and the configuration describe the same circuit."""
    report = deepcopy(trained)
    report["joint_design"]["final"][field] = value

    with pytest.raises(ValueError, match=f"joint_design final {field} must match sc_config"):
        build_stochastic_backprop_export_manifest(report, _config(report))


def test_write_export_manifest_writes_canonical_json(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """The file holds the manifest and ends with a line feed."""
    output = tmp_path / "new" / "stochastic_backprop_export.json"

    path = write_stochastic_backprop_export_manifest(output, trained, _config(trained))

    text = path.read_text(encoding="utf-8")
    assert path == output
    expected = build_stochastic_backprop_export_manifest(trained, _config(trained))
    assert json.loads(text) == expected
    assert text.endswith("}\n")


def test_the_handoff_directory_holds_the_whole_circuit(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """Two generated sources, the weights and the top module pass the audit."""
    manifest = build_stochastic_backprop_export_manifest(trained, _config(trained))
    directory = tmp_path / "handoff"

    report = write_stochastic_backprop_handoff_bundle(manifest, directory)

    assert report.module_name == TOP
    assert report.stream_count == report.source_module_count == 2
    assert report.signal_kinds == {"spike": 1, "weight": 1}
    assert report.total_synapses == 2
    assert report.artefacts == (
        "sc_nir_weight_rom.v",
        "scnir_document.json",
        "scnir_source_manifest.json",
        "scnir_src_000_stochastic_backprop_input.v",
        "scnir_src_001_stochastic_backprop_weight.v",
        "stochastic_backprop_handoff.v",
    )
    assert audit_scnir_hdl_handoff(directory).as_dict() == report.as_dict()
    for path in directory.glob("*.v"):
        text = path.read_text(encoding="utf-8")
        # REUSE-IgnoreStart
        assert text.startswith("// SPDX-License-Identifier: AGPL-3.0-or-later\n")
        # REUSE-IgnoreEnd
        assert re.search(rf"^module {path.stem} \($", text, re.MULTILINE)

    parity = json.loads(
        (directory / "stochastic_backprop_trained_design_parity.json").read_text(encoding="utf-8")
    )
    assert parity["SPDX-License-Identifier"] == "AGPL-3.0-or-later"
    assert parity["hardware_measurement_claimed"] is False
    weights = trained["trained_parameters"]["weight"]
    assert parity["weight_q15"] == [[round(value * 32768.0) for value in weights[0]]]


@needs_icarus
@pytest.mark.parametrize(
    ("encoding", "weights", "inputs"),
    [
        ("bipolar", [[0.55, -0.35, -1.0], [1.0, 0.0, 0.1]], [-1.0, -0.4, 0.0, 0.3, 1.0]),
        ("unipolar", [[0.55, 0.35, 1.0, 0.0]], [0.0, 0.1, 0.5, 1.0]),
    ],
)
@pytest.mark.parametrize(
    ("generator", "length", "tolerance"),
    [
        ("sobol", 256, 0.02),
        ("low_discrepancy", 4096, 0.002),
        ("lfsr", 65_535, 2.0 * PRODUCT_TOLERANCE),
    ],
)
def test_the_circuit_multiplies_the_input_with_each_trained_weight(
    trained: dict[str, Any],
    tmp_path: Path,
    encoding: str,
    weights: list[list[float]],
    inputs: list[float],
    generator: str,
    length: int,
    tolerance: float,
) -> None:
    """The counted ones decode to the product, for every weight and both ends of the range."""
    manifest = _designed(
        trained,
        weight=weights,
        polynomial=SIXTEEN if generator == "lfsr" else None,
        generator=generator,
        bitstream_length=length,
        encoding=encoding,
    )
    write_stochastic_backprop_handoff_bundle(manifest, tmp_path)
    flat = [value for row in weights for value in row]
    words = [min(round(value * 32768.0), 32767) for value in inputs]
    cases = [(word, address) for word in words for address in range(len(flat))]

    counts = _products(tmp_path, cases, address_bits=(len(flat) - 1).bit_length())

    for (word, address), ones in zip(cases, counts, strict=True):
        rate = ones / length
        product = 2.0 * rate - 1.0 if encoding == "bipolar" else rate
        assert product == pytest.approx(word / 32768.0 * flat[address], abs=tolerance)


@needs_icarus
def test_a_single_weight_and_a_negative_unipolar_input(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """One weight still has an address, and a negative input has no unipolar stream."""
    manifest = _designed(trained, weight=[[0.75]], encoding="unipolar", bitstream_length=1024)
    write_stochastic_backprop_handoff_bundle(manifest, tmp_path)

    counts = _products(tmp_path, [(16384, 0), (-16384, 0)], address_bits=1)

    assert counts[0] / 1024 == pytest.approx(0.375, abs=0.005)
    assert counts[1] == 0


@needs_icarus
@pytest.mark.parametrize("correlation", [-0.125, 0.0, 0.0625])
@pytest.mark.parametrize(("encoding", "weight"), [("bipolar", -0.5), ("unipolar", 0.5)])
def test_the_trained_design_module_repeats_its_record(
    trained: dict[str, Any], tmp_path: Path, correlation: float, encoding: str, weight: float
) -> None:
    """The constants of the module are those of the training, a negative one included."""
    manifest = _designed(trained, weight=[[weight]], correlation=correlation, encoding=encoding)
    write_stochastic_backprop_handoff_bundle(manifest, tmp_path)

    printed = _run_verilog(
        tmp_path,
        [
            "  wire [31:0] length, expected_length; wire signed [31:0] correlation;",
            "  wire bipolar;",
            "  stochastic_backprop_trained_design dut (.selected_bitstream_length(length),",
            "    .expected_bitstream_length_q16(expected_length),",
            "    .correlation_q16(correlation), .encoding_bipolar(bipolar));",
            '  initial #1 $display("%0d %0d %0d %0d", length, expected_length, correlation,',
            "    bipolar);",
        ],
    )

    design = manifest["training"]["joint_design"]
    expected_length = round(design["expected_bitstream_length"] * 65536.0)
    bipolar = int(encoding == "bipolar")
    assert printed == [f"256 {expected_length} {round(correlation * 65536.0)} {bipolar}"]
    parity = json.loads(
        (tmp_path / "stochastic_backprop_trained_design_parity.json").read_text(encoding="utf-8")
    )
    assert parity["selected_bitstream_length"] == 256
    assert parity["selected_encoding"] == encoding
    assert parity["expected_bitstream_length_q16"] == expected_length
    assert parity["correlation_q16"] == round(correlation * 65536.0)


NO_HARDWARE: list[Any] = [
    pytest.param(
        {"generator": "bernoulli"}, "source_kind 'replay' .* cannot be materialised", id="bernoulli"
    ),
    pytest.param(
        {"generator": "halton"}, "source_kind 'halton' .* cannot be materialised", id="halton"
    ),
    pytest.param(
        {"generator": "lfsr", "polynomial": THIRTY_TWO},
        "tap_mask must be a sixteen-bit integer",
        id="32-bit",
    ),
    pytest.param(
        {"generator": "lfsr", "polynomial": SIXTEEN, "input_seed": 0x10000},
        "needs a non-zero sixteen-bit seed",
        id="zero-seed",
    ),
    pytest.param({"weight": [[1.25]]}, r"finite and within -1\.\.1", id="too-large"),
    pytest.param({"weight": [[float("nan")]]}, r"finite and within -1\.\.1", id="nan"),
    pytest.param(
        {"weight": [[-0.1]], "encoding": "unipolar"}, r"finite and within 0\.\.1", id="negative"
    ),
    pytest.param({"weight": [0.5, 0.25]}, "must be a non-empty matrix", id="vector"),
    pytest.param({"weight": [[]]}, "must be a non-empty matrix", id="empty"),
]


@pytest.mark.parametrize(("design", "message"), NO_HARDWARE)
def test_a_design_without_a_hardware_form_is_refused(
    trained: dict[str, Any], tmp_path: Path, design: dict[str, Any], message: str
) -> None:
    """The refusal names the reason and leaves no directory behind."""
    manifest = _designed(trained, **design)

    with pytest.raises(ValueError, match=message):
        write_stochastic_backprop_handoff_bundle(manifest, tmp_path / "handoff")

    assert not (tmp_path / "handoff").exists()


def test_register_seeds_that_only_suit_the_software_are_refused(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """The configuration accepts the pair, the circuit of it would multiply wrongly."""
    assert not generated_lfsr_seeds_are_independent(0xACE1, 64_145)
    manifest = _designed(
        trained, generator="lfsr", polynomial=SIXTEEN, input_seed=0xACE1, weight_seed=64_145
    )

    with pytest.raises(ValueError, match="generated registers .* choose another weight_seed"):
        write_stochastic_backprop_handoff_bundle(manifest, tmp_path / "handoff")

    assert not (tmp_path / "handoff").exists()


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("schema_version", "manifest schema_version is unsupported"),
        ("evidence_boundary", "manifest evidence_boundary is unsupported"),
        ("scnir_schema_version", "manifest scnir_schema_version is unsupported"),
        ("scnir_document", "scnir_document must be a mapping"),
        ("training", "training must be a mapping"),
    ],
)
def test_a_manifest_of_another_kind_is_refused(
    trained: dict[str, Any], tmp_path: Path, key: str, message: str
) -> None:
    """A manifest is checked again when a directory is made from it."""
    manifest = build_stochastic_backprop_export_manifest(trained, _config(trained))

    with pytest.raises(ValueError, match=message):
        write_stochastic_backprop_handoff_bundle({**manifest, key: "other"}, tmp_path / "handoff")


def test_a_manifest_without_a_joint_design_has_no_parity_record(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """The record of the trained design needs the design."""
    report = {key: value for key, value in trained.items() if key != "joint_design"}
    manifest = build_stochastic_backprop_export_manifest(report, _config(report))

    with pytest.raises(ValueError, match="joint_design must be enabled"):
        write_stochastic_backprop_handoff_bundle(manifest, tmp_path / "handoff")


def test_the_two_streams_of_a_circuit_must_belong_together(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    """A document without one of the streams, or with two lengths, gives no circuit."""
    manifest = build_stochastic_backprop_export_manifest(trained, _config(trained))
    missing, unequal = deepcopy(manifest), deepcopy(manifest)
    renamed = missing["scnir_document"]["streams"]
    renamed[2]["stream_id"] = "stochastic_backprop.other"
    unequal["scnir_document"]["streams"][1]["bitstream_length"] = 128

    with pytest.raises(ValueError, match="input, weight and product streams"):
        write_stochastic_backprop_handoff_bundle(missing, tmp_path / "handoff")
    with pytest.raises(ValueError, match="one shared bitstream_length and encoding"):
        write_stochastic_backprop_handoff_bundle(unequal, tmp_path / "handoff")
