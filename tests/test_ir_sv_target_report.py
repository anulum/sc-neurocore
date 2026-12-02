# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Device-target SystemVerilog emission with its report

"""Emit SystemVerilog for a device through the native bridge with that device's report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast, get_type_hints

import pytest

from tests.engine_requirement import require_engine
from tools.fpga_calibration_observations import _dense_weights

require_engine()

from sc_neurocore_engine.ir import (  # noqa: E402
    CalibratedFpgaEstimate,
    Ecp5ResourceReport,
    HeuristicResourceReport,
    Ice40ResourceReport,
    ScGraph,
    ScGraphBuilder,
    parse_ir,
)
from sc_neurocore.studio.synthesis_profiles import synthesis_target_profiles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "benchmarks" / "results" / "ice40_up5k_calibration" / "designs.json"
ESTIMATE_KEYS = {
    "block",
    "logic_cells_estimated",
    "critical_path_estimate_ns",
    "fits_logic_cells",
    "meets_timing_estimate",
}


def _dense(
    n_inputs: int,
    n_neurons: int,
    width: int = 16,
    weights: list[float] | None = None,
    *,
    expose_input: bool = False,
) -> ScGraph:
    """Build the calibration's dense layer, by default with every weight non-zero."""
    builder = ScGraphBuilder(f"dense_{n_inputs}x{n_neurons}_w{width}")
    inputs = builder.input("inputs", f"vec<rate,{n_inputs}>")
    if weights is None:
        weights = _dense_weights("fit", "", n_inputs * n_neurons)
    matrix = builder.constant_f64_vec(weights)
    leak = builder.constant_i64(16, f"fixed<{width},8>")
    gain = builder.constant_i64(256, f"fixed<{width},8>")
    result = builder.dense_forward(
        inputs,
        matrix,
        leak,
        gain,
        n_inputs=n_inputs,
        n_neurons=n_neurons,
        data_width=width,
        seed_base=0x1234,
        stream_length=7,
        y_min=0,
        y_max=300,
    )
    builder.output("spikes", result)
    if expose_input:
        builder.output("original_input", inputs)
    graph = builder.build()
    assert graph.verify() is None
    return graph


def _lif(width: int) -> ScGraph:
    """Build the calibration's LIF neuron."""
    builder = ScGraphBuilder(f"lif_w{width}")
    ops = [
        builder.input(name, f"fixed<{width},8>") for name in ("current", "leak", "gain", "noise")
    ]
    builder.output("spike", builder.lif_step(*ops, data_width=width, refractory_period=7))
    return builder.build()


def _synapse(length: int) -> ScGraph:
    """Build the calibration's two-encoder synapse stream."""
    builder = ScGraphBuilder(f"synapse_{length}")
    x = builder.input("x_prob", "rate")
    w = builder.input("w_prob", "rate")
    product = builder.bitwise_and(
        builder.encode(x, length=length, seed=0xACE1), builder.encode(w, length=length, seed=0xBEEF)
    )
    builder.output("rate", builder.decode(product))
    return builder.build()


def _graph(design: dict[str, object]) -> ScGraph:
    """Rebuild one recorded calibration design."""
    params = design["parameters"]
    assert isinstance(params, dict)
    if design["family"] == "dense":
        count = params["n_inputs"] * params["n_neurons"]
        weights = _dense_weights(str(design["weight_pattern"]), str(design["name"]), count)
        return _dense(params["n_inputs"], params["n_neurons"], params["data_width"], weights)
    if design["family"] == "lif":
        return _lif(params["data_width"])
    return _synapse(params["stream_length"])


def test_ice40_emission_adds_only_the_target_header_to_the_generic_rtl() -> None:
    """The iCE40 target names its device and leaves the generic logic untouched."""
    graph = _dense(4, 3)
    systemverilog, report = graph.emit_sv_with_report("ice40:UP5K", 12)
    header = "// Target: iCE40 UltraPlus UP5K, part=iCE40UP5K-SG48, clock=12 MHz\n\n"
    assert header in systemverilog
    assert systemverilog.replace(header, "", 1) == graph.emit_sv()
    assert report["target_name"] == "ice40:UP5K"
    assert report["device_part"] == "iCE40UP5K-SG48"
    assert "Yosys 0.70" in report["calibration"] and "0.6-3build5" in report["calibration"]


def test_ice40_budgets_equal_the_studio_capacity_of_the_same_device() -> None:
    """The engine and the Studio judge the UP5K against one capacity."""
    profile = next(p for p in synthesis_target_profiles() if p.target == "ice40")
    _, report = _dense(4, 3).emit_sv_with_report("ice40:UP5K", 12)
    assert profile.capacity_device == "iCE40 UP5K"
    assert report["logic_cell_budget"] == profile.capacity["luts"]
    assert report["ram_block_budget"] == profile.capacity["brams"]
    assert report["dsp_budget"] == profile.capacity["dsps"]


def test_report_keys_are_declared_and_an_unavailable_estimate_carries_no_number() -> None:
    """A word or out-of-domain graph gets the reason and none of the estimate keys."""
    declared = set(get_type_hints(Ice40ResourceReport))
    _, calibrated = _dense(4, 3).emit_sv_with_report("ice40:UP5K", 12)
    assert calibrated["static_estimate"] is True
    assert set(calibrated) == declared
    _, outside = _lif(10).emit_sv_with_report("ice40:UP5K", 12)
    assert outside["static_estimate"] is False
    assert outside["static_estimate_reason"] == "outside the calibrated domain"
    assert not ESTIMATE_KEYS & set(outside)
    assert set(outside) == declared - ESTIMATE_KEYS
    builder = ScGraphBuilder("word")
    a = builder.input("a", "i16")
    builder.output("product", builder.word_binary("mul", a, a, "i16"))
    _, word = builder.build().emit_sv_with_report("ice40:UP5K", 12)
    assert (
        word["static_estimate_reason"]
        == "word-level operations have no static estimate on this target"
    )
    assert not ESTIMATE_KEYS & set(word)


def test_integer_word_report_covers_ports_aliases_and_constant_operands() -> None:
    """Raw addition and subtraction get bounds for the measured graph forms."""
    for operation, ty, form in (
        ("add", "i8", "ports"),
        ("add", "u19", "alias"),
        ("sub", "i32", "left"),
        ("sub", "u12", "right"),
    ):
        builder = ScGraphBuilder("word_arithmetic")
        value = builder.input("a", ty)
        if form == "ports":
            other = builder.input("b", ty)
        elif form == "alias":
            other = value
        else:
            other = builder.constant_i64(0, ty)
        left, right = (other, value) if form == "left" else (value, other)
        builder.output("r", builder.word_binary(operation, left, right, ty))
        _, estimate = builder.build().emit_sv_with_report("ice40:UP5K", 12)
        assert estimate["static_estimate"] is True
        assert estimate["logic_cells_estimated"] > 0
        assert estimate["critical_path_estimate_ns"] > 0


@pytest.mark.parametrize(("ty", "literal"), [("u11", "13"), ("i12", "u64(13)")])
def test_word_report_is_identical_for_builder_and_textual_integer_literals(
    ty: str, literal: str
) -> None:
    """Textual and builder word constants report the same resources and emit identical RTL."""
    builder = ScGraphBuilder("textual_word")
    a = builder.input("a", ty)
    constant = builder.constant_i64(13, ty)
    builder.output("result", builder.word_binary("add", a, constant, ty))
    textual = parse_ir(
        f"""sc.graph @textual_word {{
  %0 = sc.input "a" : {ty}
  %1 = sc.constant {literal} : {ty}
  %2 = sc.word add %0, %1 : {ty}
  sc.output "result" %2
}}
"""
    )
    emitted = builder.build().emit_sv_with_report("ice40:UP5K", 12)
    assert emitted[1]["static_estimate"] is True
    assert textual.emit_sv_with_report("ice40:UP5K", 12) == emitted


def test_word_report_excludes_a_wider_word_or_an_unmeasured_graph_shape() -> None:
    """Multiple operations or outputs and two immediate operands stay uncalibrated."""
    wide = ScGraphBuilder("wide_add")
    value = wide.input("a", "i33")
    wide.output("r", wide.word_binary("add", value, value, "i33"))
    chain = ScGraphBuilder("chain_add")
    value = chain.input("a", "i16")
    result = chain.word_binary("add", value, value, "i16")
    chain.output("r", chain.word_binary("add", result, value, "i16"))
    duplicate = ScGraphBuilder("duplicate_output")
    value = duplicate.input("a", "i16")
    result = duplicate.word_binary("sub", value, value, "i16")
    duplicate.output("first", result)
    duplicate.output("second", result)
    folded = ScGraphBuilder("constant_operands")
    a = folded.constant_i64(1, "i16")
    b = folded.constant_i64(2, "i16")
    folded.output("r", folded.word_binary("add", a, b, "i16"))
    for builder in (wide, chain, duplicate, folded):
        _, estimate = builder.build().emit_sv_with_report("ice40:UP5K", 12)
        assert estimate["static_estimate"] is False
        assert not ESTIMATE_KEYS & set(estimate)


def _dense_with_ports(port_weights: bool, port_leak_gain: bool) -> ScGraph:
    """Build a 2x2 w16 dense layer whose weights, or leak and gain, are input ports."""
    builder = ScGraphBuilder("dense_ports")
    inputs = builder.input("inputs", "vec<rate,2>")
    weights = (
        builder.input("weights", "vec<rate,4>")
        if port_weights
        else builder.constant_f64_vec(_dense_weights("fit", "", 4))
    )
    if port_leak_gain:
        leak, gain = builder.input("leak", "fixed<16,8>"), builder.input("gain", "fixed<16,8>")
    else:
        leak = builder.constant_i64(16, "fixed<16,8>")
        gain = builder.constant_i64(256, "fixed<16,8>")
    result = builder.dense_forward(
        inputs,
        weights,
        leak,
        gain,
        n_inputs=2,
        n_neurons=2,
        data_width=16,
        seed_base=0x1234,
        stream_length=7,
        y_min=0,
        y_max=300,
    )
    builder.output("spikes", result)
    return builder.build()


@pytest.mark.parametrize(
    "graph",
    [
        pytest.param(lambda: _dense_with_ports(True, False), id="port weights"),
        pytest.param(lambda: _dense_with_ports(False, True), id="port leak and gain"),
        pytest.param(
            lambda: _dense(2, 2).to_text().replace("len=7", "len=9"), id="other stream length"
        ),
    ],
)
def test_operands_or_parameters_outside_the_calibration_get_no_estimate(graph: Any) -> None:
    """Synthesis follows constants and ports, so only the measured form has a bound."""
    from sc_neurocore_engine.ir import parse_ir

    built = graph()
    built = parse_ir(built) if isinstance(built, str) else built
    _, report = built.emit_sv_with_report("ice40:UP5K", 12)
    assert report["static_estimate"] is False
    assert report["static_estimate_reason"] == (
        "operand source, type or parameter outside the calibration"
    )
    assert not ESTIMATE_KEYS & set(report)
    _, calibrated = _dense_with_ports(False, False).emit_sv_with_report("ice40:UP5K", 12)
    assert calibrated["static_estimate"] is True


def _assert_uncalibrated_wiring(graph: ScGraph) -> None:
    """Verify that valid alternate wiring has no measured iCE40 estimate."""
    assert graph.verify() is None
    _, report = graph.emit_sv_with_report("ice40:UP5K", 12)
    assert report["static_estimate"] is False
    assert report["static_estimate_reason"] == "graph wiring outside the calibration"
    assert not ESTIMATE_KEYS & set(report)


def test_dense_with_an_extra_output_has_no_estimate() -> None:
    """Exporting a second path changes the measured graph interface."""
    _assert_uncalibrated_wiring(_dense(2, 2, expose_input=True))


@pytest.mark.parametrize("alias_input", [False, True])
def test_lif_with_different_wiring_has_no_estimate(alias_input: bool) -> None:
    """Aliasing two ports or exporting an input changes the measured LIF path."""
    builder = ScGraphBuilder("lif_changed_wiring")
    current, leak, gain, noise = [
        builder.input(name, "fixed<16,8>") for name in ("current", "leak", "gain", "noise")
    ]
    spike = builder.lif_step(
        current, leak, current if alias_input else gain, noise, refractory_period=7
    )
    builder.output("result", spike if alias_input else current)
    _assert_uncalibrated_wiring(builder.build())


@pytest.mark.parametrize("change", ["same_source", "same_stream", "bypass", "extra_output"])
def test_synapse_with_different_wiring_has_no_estimate(change: str) -> None:
    """The bound requires distinct encoders, one AND, and one decoded result."""
    builder = ScGraphBuilder("synapse_changed_wiring")
    x = builder.input("x", "rate")
    w = builder.input("w", "rate")
    left = builder.encode(x, length=128, seed=0xACE1)
    right = builder.encode(x if change == "same_source" else w, length=128, seed=0xBEEF)
    product = builder.bitwise_and(left, left if change == "same_stream" else right)
    builder.output("rate", builder.decode(left if change == "bypass" else product))
    if change == "extra_output":
        builder.output("raw", right)
    _assert_uncalibrated_wiring(builder.build())


def _qualified_lif(*, port: str = "current", provenance: bool = False) -> ScGraph:
    """Rebuild one independently routed minimum-threshold LIF graph."""
    builder = ScGraphBuilder("lif_calibration")
    ports = [builder.input(name, "fixed<12,3>") for name in (port, "leak", "gain", "noise")]
    spike = builder.lif_step(
        *ports, data_width=12, fraction=3, v_threshold=-2048, refractory_period=0
    )
    builder.output("spike", spike)
    if provenance:
        builder.bind_source("This annotation preserves the exact measured graph.")
    return builder.build()


def test_exact_measured_graph_uses_the_bound_only_at_the_reference_clock() -> None:
    """Use the qualified table without normalising physical port names."""
    plain = _qualified_lif()
    annotated = _qualified_lif(provenance=True)
    rtl, report = plain.emit_sv_with_report("ice40:UP5K", 12)
    assert annotated.emit_sv_with_report("ice40:UP5K", 12) == (rtl, report)
    assert report["static_estimate"] is True
    assert report["block"] == "lif"
    assert report["logic_cells_estimated"] == 52
    assert report["critical_path_estimate_ns"] == pytest.approx(18.770)
    assert report["meets_timing_estimate"] is True
    for graph, clock in ((plain, 24), (_qualified_lif(port="drive"), 12)):
        _, unmeasured = graph.emit_sv_with_report("ice40:UP5K", clock)
        assert unmeasured["static_estimate"] is False
        assert not ESTIMATE_KEYS & set(unmeasured)


def test_exact_over_capacity_graph_has_no_routed_estimate() -> None:
    """Decline timing when the measured graph could not be routed."""
    builder = ScGraphBuilder("lif_calibration")
    ports = [builder.input(name, "fixed<32,31>") for name in ("current", "leak", "gain", "noise")]
    spike = builder.lif_step(
        *ports, data_width=32, fraction=31, v_rest=129, v_threshold=257, refractory_period=31
    )
    builder.output("spike", spike)
    _, report = builder.build().emit_sv_with_report("ice40:UP5K", 12)
    assert report["static_estimate"] is False
    assert report["static_estimate_reason"] == "the measured graph exceeded capacity before routing"
    assert not ESTIMATE_KEYS & set(report)


def test_engine_bound_covers_every_recorded_in_domain_design() -> None:
    """Every routed design inside its domain is within the engine's bound."""
    record = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    checked = 0
    for design in record["designs"]:
        if design["status"] != "routed":
            continue
        _, report = _graph(design).emit_sv_with_report("ice40:UP5K", 12)
        if not report["static_estimate"]:
            continue
        assert design["core_logic_cells"] <= report["logic_cells_estimated"], design["name"]
        assert max(design["critical_path_ns_per_seed"]) <= report["critical_path_estimate_ns"], (
            design["name"]
        )
        checked += 1
    assert checked >= 90


def test_every_harness_overflow_is_sized_and_bounded() -> None:
    """A design whose harness did not fit is bounded by its packed core, and judged by it."""
    record = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    over = [d for d in record["designs"] if d["status"] == "over capacity"]
    judged = 0
    for design in over:
        _, report = _graph(design).emit_sv_with_report("ice40:UP5K", 12)
        if not report["static_estimate"]:
            continue
        core = design["packed_core_logic_cells"]
        assert core <= report["logic_cells_estimated"], design["name"]
        if core > report["logic_cell_budget"]:
            assert report["fits_logic_cells"] is False, design["name"]
        judged += 1
    assert judged >= 20
    fitting = sorted(d["name"] for d in over if d["packed_core_logic_cells"] <= 5280)
    assert fitting == ["fit_dense_12x4_w12", "fit_dense_8x8_w12", "folded_fit_dense_12x6_w24"]


def test_timing_verdict_compares_the_bound_with_the_clock_period() -> None:
    """The dense path bound meets 12 MHz and misses 100 MHz."""
    _, slow_clock = _dense(4, 3).emit_sv_with_report("ice40:UP5K", 12)
    _, fast_clock = _dense(4, 3).emit_sv_with_report("ice40:UP5K", 100)
    assert slow_clock["meets_timing_estimate"] is True
    assert fast_clock["meets_timing_estimate"] is False
    assert math.isclose(fast_clock["clock_period_ns"], 10.0)


def test_zynq_targets_keep_their_labelled_heuristic_report() -> None:
    """Unmeasured weights keep the Zynq heuristic fields and fold plan."""
    graph = _dense(12, 8, weights=[0.5] * 96)
    _, report = graph.emit_sv_with_report("zynq-ultrascale-plus:ZU3EG", 250)
    assert set(report) == set(get_type_hints(HeuristicResourceReport)) - {"calibrated_estimate"}
    assert report["calibration"] == "uncalibrated heuristic"
    assert report["device_part"] == "xczu3eg-sbva484-1-e"


@pytest.mark.parametrize(
    "target,logic_unit,memory_unit,logic,dsps,period_ns",
    [
        ("ecp5:LFE5U-25F-CABGA381-6", "TRELLIS_COMB", "DP16KD", 551, 4, 14.325),
        ("zynq7:xc7z020clg400-1", "Slice LUT", "BRAM36 tile", 259, 6, 12.909),
        ("zynq-ultrascale-plus:ZU3EG", "CLB LUT", "BRAM36 tile", 279, 6, 6.047),
    ],
)
def test_installed_dense_bounds_cover_each_devices_measured_case(
    target: str, logic_unit: str, memory_unit: str, logic: int, dsps: int, period_ns: float
) -> None:
    """Check each embedded bound against a routed 2×2 Dense design at 100 MHz."""
    graph = _dense(2, 2, 12)
    _, report = graph.emit_sv_with_report(target, 100)
    estimate = cast(CalibratedFpgaEstimate | None, report.get("calibrated_estimate"))
    assert estimate is not None
    assert estimate["block"] == "dense"
    assert estimate["logic_unit"] == logic_unit
    assert estimate["memory_unit"] == memory_unit
    assert estimate["reference_clock_mhz"] == 100
    assert estimate["logic_upper_bound"] >= logic
    assert estimate["register_upper_bound"] >= 192
    assert estimate["dsp_upper_bound"] >= dsps
    path = estimate["critical_path_upper_bound_ns"]
    assert path is not None and path >= period_ns

    _, other_report = graph.emit_sv_with_report(target, 125)
    other = cast(CalibratedFpgaEstimate | None, other_report.get("calibrated_estimate"))
    assert other == {**estimate, "critical_path_upper_bound_ns": None}


def test_ecp5_report_uses_measured_part_capacity_and_retains_generic_logic() -> None:
    """An out-of-domain graph emits for the explicit part without a calibrated number."""
    builder = ScGraphBuilder("multiply")
    value = builder.input("a", "i16")
    builder.output("y", builder.word_binary("mul", value, value, "i16"))
    graph = builder.build()
    verilog, report = graph.emit_sv_with_report("ecp5:LFE5U-25F-CABGA381-6", 100)
    header = "// Target: Lattice ECP5, part=LFE5U-25F-CABGA381-6, clock=100 MHz\n\n"
    assert header in verilog
    assert verilog.replace(header, "", 1) == graph.emit_sv()
    assert set(report) == set(get_type_hints(Ecp5ResourceReport))
    assert report["device_part"] == "LFE5U-25F-CABGA381-6"
    assert report["clock_mhz"] == 100
    assert report["logic_cell_budget"] == report["register_budget"] == 24_288
    assert report["ram_block_budget"] == 56
    assert report["dsp_budget"] == 28
    assert report["calibrated_estimate"] is None
    assert report["static_estimate_reason"]


@pytest.mark.parametrize(
    "target", ["generic", "ice40", "ice40:up5k", "ecp5", "ecp5:LFE5U-25F-CABGA381-7", "zynq7:", ""]
)
def test_unknown_or_deviceless_targets_raise_value_error(target: str) -> None:
    """Only device targets with a name the engine writes are accepted."""
    with pytest.raises(ValueError, match="unknown SystemVerilog target"):
        _dense(2, 2).emit_sv_with_report(target, 12)


@pytest.mark.parametrize(
    "target", ["ice40:UP5K", "ecp5:LFE5U-25F-CABGA381-6", "zynq-ultrascale-plus:ZU3EG"]
)
def test_clock_must_be_a_positive_32_bit_value(target: str) -> None:
    """A zero clock has no period; a negative one does not convert."""
    graph = _dense(2, 2)
    with pytest.raises(ValueError, match="clock_mhz must be positive"):
        graph.emit_sv_with_report(target, 0)
    with pytest.raises(OverflowError):
        graph.emit_sv_with_report(target, -1)
