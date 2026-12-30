# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio float64 versus bit-true fixed-point comparison tests

"""The precision comparison runs genuine fixed-point arithmetic and refuses clamps.

The bit-true run is the generated C kernel compiled with the host compiler,
so these tests skip without ``gcc``; the rejection and contract tests run
everywhere.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from sc_neurocore.compiler.intelligence.bit_true_kernel import (
    BIT_TRUE_ARITHMETIC_SCHEMA_VERSION,
    c_word_type,
    kernel_arithmetic_contract,
)
from sc_neurocore.neurons.equation_builder import from_equations
from sc_neurocore.studio import bit_true_execution
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.bit_true_execution import (
    NativeExecutionError,
    ZeroDivisorError,
    harness_main,
    run_bittrue_kernel,
)
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.precision_compare import (
    MAX_DATA_WIDTH,
    MIN_DATA_WIDTH,
    PRECISION_COMPARE_SCHEMA_VERSION,
    SUPPORTED_OVERFLOW,
    SUPPORTED_ROUNDING,
    precision_compare,
    resolve_word_format,
)
from tests.studio_linked_installation import SOURCE_PACKAGE, run_in_installation

from tools.host_limits import time_limit

HAS_GCC = shutil.which("gcc") is not None
requires_gcc = pytest.mark.skipif(not HAS_GCC, reason="gcc is required for the bit-true run")

LIF: dict[str, Any] = {
    "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
    "threshold": "v > -50",
    "reset": "v = -65",
    "params": {"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
    "init": {"v": -65.0},
    "dt": 0.1,
    "duration": 50.0,
    "current": 30.0,
}


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize(
    ("part", "reason"),
    [
        ({"equations": ["dv/dt = ("]}, "Invalid equation syntax: '('"),
        ({"threshold": "v > open('x')"}, "Blocked function 'open' in equation"),
        ({"reset": "v += 1"}, "Cannot parse reset: 'v += 1'"),
    ],
    ids=["syntax", "threshold", "reset"],
)
def test_malformed_equation_has_an_authored_http_reason(
    client: TestClient, route: str, part: dict[str, object], reason: str
) -> None:
    """The caller reads which text to repair and why the reader refused it."""
    whole = {"equations": ["dv/dt = -v"], "threshold": "v > 1", "reset": "v = 0"}
    response = client.post(route, json={**whole, **part, "params": {}, "duration": 1.0})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail.pop("reason").startswith(reason)
    assert detail == {"error": "invalid_model_input", "model": "ode", "field": "equations"}


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize("texts", [{}, {"threshold": None, "reset": None}], ids=["all", "none"])
def test_a_comparison_needs_an_equation(
    client: TestClient, route: str, texts: dict[str, None]
) -> None:
    """An empty list ended in a server fault, or named the reset in its place."""
    response = client.post(route, json={**LIF, "equations": [], **texts})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert (detail["field"], detail["reason"]) == ("equations", "at least one equation is required")


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"reset": "v = E_rest"},
            "the equation reads 'E_rest', which is not a state, a parameter or a constant of "
            "this neuron; the kernel has no value for it",
        ),
        ({"reset": "v = relu(v)"}, "Unsupported function 'relu' in bit-exact compilation."),
        (
            {"equations": ["dv/dt = v.real"]},
            "Compiled equations use real scalar values and cannot read '.real'",
        ),
        ({"reset": "v = poisson(101)"}, "poisson() mean must be in [0, 100], got 101.0"),
        (
            {"equations": ["dv/dt = (v > 0) - v"], "q_format": "Q1.15"},
            "A comparison used as a number needs 1.0, which Q1.15 cannot hold.",
        ),
    ],
    ids=["name", "function", "attribute", "mean", "truth value"],
)
def test_a_text_that_runs_but_has_no_kernel_is_refused_with_the_reason(
    client: TestClient, route: str, change: dict[str, object], reason: str
) -> None:
    """The kernel holds every rule, also one that the reference run never reaches."""
    small = {"threshold": "v > 0.5", "reset": "v = 0", "params": {}, "init": {"v": 0.0}}
    response = client.post(
        route, json={**LIF, "equations": ["dv/dt = -v"], **small, "current": 0.0, **change}
    )
    assert (response.status_code, response.json()) == (
        422,
        {
            "detail": {
                "error": "invalid_model_input",
                "model": "ode",
                "field": "equations",
                "reason": reason,
            }
        },
    )


def test_a_value_that_no_request_can_hold_gets_a_fixed_reason() -> None:
    """A caller of the library reads no interpreter text for a name that is no text."""
    params: dict[Any, float] = {1: 2.0}
    with pytest.raises(ModelInputError) as refused:
        precision_compare(**{**LIF, "params": params})
    assert (refused.value.field, refused.value.reason) == (
        "equations",
        "equations could not be parsed",
    )


def test_every_admitted_word_format_has_an_arithmetic() -> None:
    """No format that passes the checks of the request is refused by the kernel's own ones."""
    for width in range(MIN_DATA_WIDTH, MAX_DATA_WIDTH + 1):
        for fraction in range(width):
            label = f"Q{width - fraction}.{fraction}"
            assert resolve_word_format(label) == (width, fraction)
            for overflow in SUPPORTED_OVERFLOW:
                for rounding in SUPPORTED_ROUNDING:
                    stated = kernel_arithmetic_contract(
                        data_width=width, fraction=fraction, overflow=overflow, rounding=rounding
                    )
                    assert (stated["data_width"], stated["fraction"]) == (width, fraction)


@pytest.mark.parametrize(
    "override,field",
    [
        ({"dt": 0.0}, "dt"),
        ({"dt": -0.1}, "dt"),
        ({"dt": float("nan")}, "dt"),
        ({"duration": float("inf")}, "duration"),
        ({"duration": 0.0}, "duration"),
        ({"duration": -1.0}, "duration"),
        ({"duration": 0.01}, "duration"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_steps": True}, "max_steps"),
        ({"max_steps": 2}, "duration"),
    ],
)
def test_precision_refuses_invalid_or_shortened_experiment(
    override: dict[str, Any], field: str
) -> None:
    """A complete metric must never describe only a prefix of the requested run."""
    with pytest.raises(ModelInputError) as error:
        precision_compare(**{**LIF, **override})
    assert error.value.field == field


@requires_gcc
def test_precision_runs_exact_step_limit_without_shortening() -> None:
    """Preserve the requested step count at the accepted execution limit."""
    result = precision_compare(**{**LIF, "duration": 0.2, "max_steps": 2})
    for key in ("float_result", "fixed_result", "parameter_quantisation_result"):
        assert result[key]["n_steps"] == 2
        assert len(result[key]["raw"]["states"]["v"]) == 2


@pytest.fixture
def client() -> TestClient:
    """Provide the actual Studio API for fixed-point precision comparisons."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def test_kernel_arithmetic_contract_states_the_operation_semantics() -> None:
    """The arithmetic statement comes from the generator's own configuration checks."""
    contract = kernel_arithmetic_contract()
    assert contract["schema_version"] == BIT_TRUE_ARITHMETIC_SCHEMA_VERSION
    assert contract["q_format"] == "Q8.8"
    assert contract["data_width"] == 16 and contract["fraction"] == 8
    assert contract["resolution"] == pytest.approx(1 / 256)
    assert contract["max_value"] == pytest.approx(127.99609375)
    assert "wrapped to 32 bits" in str(contract["multiply"])
    assert "saturation" in str(contract["state_update"])
    assert "candidate" in str(contract["sequencing"])
    assert str(contract["randomness"]).startswith("none")
    # A finite co-simulation checks the mirror; it does not prove it.
    assert "identity_proof" not in contract
    assert "a check, not a proof" in str(contract["identity_evidence"])
    assert "32 bits in the RTL, 64 in the kernel" in str(contract["addition"])
    assert "1.0 or 0.0" in str(contract["comparison"])
    nearest_wrap = kernel_arithmetic_contract(overflow="wrap", rounding="nearest", method="map")
    assert "half a unit" in str(nearest_wrap["multiply"])
    assert "wrap of the sum" in str(nearest_wrap["state_update"])
    assert str(nearest_wrap["state_update"]).startswith("next = commit(f(state))")
    assert kernel_arithmetic_contract(data_width=32, fraction=16)["q_format"] == "Q16.16"
    with pytest.raises(ValueError, match="rounding"):
        kernel_arithmetic_contract(rounding="bankers")
    with pytest.raises(ValueError, match="method"):
        kernel_arithmetic_contract(method="leapfrog")
    with pytest.raises(ValueError, match="2\\*data_width <= 64"):
        kernel_arithmetic_contract(data_width=64, fraction=32, function_lowering="lut-v1")
    assert kernel_arithmetic_contract(data_width=64, fraction=32)["q_format"] == "Q32.32"
    assert c_word_type(16) == "int16_t" and c_word_type(24) == "int32_t"


def test_resolve_word_format_rejects_unsupported_widths() -> None:
    """Resolve supported word formats and refuse unsupported widths."""
    assert resolve_word_format("Q8.8") == (16, 8)
    assert resolve_word_format("Q16.16") == (32, 16)
    assert resolve_word_format("Q4.12") == (16, 12)
    with pytest.raises(ModelInputError, match="not a Q"):
        resolve_word_format("float")
    with pytest.raises(ModelInputError, match="8 to 32"):
        resolve_word_format("Q32.32")
    with pytest.raises(ModelInputError) as info:
        resolve_word_format("Q0.16")
    assert info.value.field == "q_format"


@pytest.mark.parametrize(("q_format", "width"), [("Q7.0", 7), ("Q33.0", 33)])
def test_precision_names_unsupported_word_width_on_the_api(
    client: TestClient, q_format: str, width: int
) -> None:
    """Report the Studio width range for both undersized and oversized words."""
    response = client.post("/api/precision", json={**LIF, "duration": 0.2, "q_format": q_format})
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "ode",
        "field": "q_format",
        "reason": f"{q_format} has {width} bits; the bit-true kernel supports 8 to 32",
    }


@pytest.mark.parametrize(
    "override, field",
    [
        ({"params": {"E_L": -65.0, "tau_m": 200.0, "C": 1.0}}, "params.tau_m"),
        ({"init": {"v": -200.0}}, "init.v"),
        ({"current": 150.0}, "current"),
        ({"threshold": "v > 300"}, "threshold"),
        ({"reset": "v = -300"}, "reset"),
        ({"equations": ["dv/dt = -(v - E_L) / tau_m + I / 0.001"]}, "equations"),
        ({"dt": 0.001}, "dt"),
        ({"q_format": "Q40.8"}, "q_format"),
        ({"overflow": "trap"}, "overflow"),
        ({"rounding": "bankers"}, "rounding"),
    ],
)
def test_precision_compare_rejects_values_the_word_cannot_hold(
    override: dict[str, Any], field: str
) -> None:
    """An unrepresentable value names its field; nothing is clamped or estimated."""
    request = {**LIF, **override}
    with pytest.raises(ModelInputError) as info:
        precision_compare(**request)
    assert info.value.field == field


def test_precision_comparison_refuses_an_unknown_drive() -> None:
    """The reference and fixed-point runs refuse the same unknown stimulus."""
    with pytest.raises(ModelInputError) as refusal:
        precision_compare(
            equations=["dv/dt = I"],
            threshold=None,
            reset=None,
            params=None,
            init=None,
            dt=0.5,
            duration=4.0,
            current=2.0,
            protocol="square",
        )
    assert (refusal.value.model, refusal.value.field) == ("ode", "protocol")
    assert "'square'" in refusal.value.reason


def test_precision_compare_reports_tool_absence_instead_of_estimating(tmp_path: Path) -> None:
    """Return the declared missing-tool refusal without inventing native results."""
    script = """
import json, shutil, sys
from sc_neurocore.studio.bit_true_execution import NativeToolUnavailable, require_native_tools
from sc_neurocore.studio.precision_compare import precision_compare
answer = {"gcc": shutil.which("gcc")}
for name, call in {
    "comparison": lambda: precision_compare(**json.loads(sys.argv[1])),
    "tools": lambda: require_native_tools(["gcc"], purpose="test"),
}.items():
    try:
        call()
    except NativeToolUnavailable as refusal:
        answer[name] = refusal.to_public_detail()
print(json.dumps(answer))
"""
    answer = run_in_installation(
        SOURCE_PACKAGE.parent, script, json.dumps(LIF), environment={"PATH": str(tmp_path)}
    )
    refusal = {"error": "native_tool_unavailable", "tools": ["gcc"]}
    unavailable = "needs native tools unavailable on this host: gcc."
    assert answer == {
        "gcc": None,
        "comparison": {
            **refusal,
            "reason": f"Bit-true fixed-point execution {unavailable}",
        },
        "tools": {**refusal, "reason": f"test {unavailable}"},
    }


@requires_gcc
@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
def test_a_divisor_that_becomes_zero_in_the_format_is_named(client: TestClient, route: str) -> None:
    """The input 2 is not 1.999, but both have the same word in Q8.8; Q8.16 tells them apart.

    A divisor of numbers and parameters is not named: it is judged before the run.
    """
    model = {
        **LIF,
        "equations": ["dv/dt = -(v - E_L) / (tau_m * exp(C) * pi) + 0.001 / (I - 1.999)"],
        "threshold": "v > tau_m / (v + 99)",
        "reset": "v = E_L / (v - tau_m)",
        "current": 2.0,
        "duration": 1.0,
    }
    answer = client.post(route, json={**model, "q_format": "Q8.8"})
    assert answer.status_code == 422, answer.text
    assert answer.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "ode",
        "field": "equations",
        "reason": "a divisor became zero in Q8.8 during the run: 'I - 1.999' in the equation of v "
        "or 'v - tau_m' in the reset of v or 'v + 99' in the threshold",
    }
    finer = client.post(route, json={**model, "q_format": "Q8.16"})
    assert finer.status_code == 200, finer.text


@requires_gcc
def test_a_divisor_that_is_drawn_is_named_too() -> None:
    """A random number between zero and one is rounded down to a zero divisor."""
    neuron = from_equations("dv/dt = 1 / floor(rand()) - v", init={"v": 0.0}, dt=0.5)
    with pytest.raises(ZeroDivisorError, match=r"'floor\(rand\(0\)\)' in the equation of v$"):
        run_bittrue_kernel(
            neuron,
            data_width=16,
            fraction=8,
            overflow="saturate",
            rounding="truncate",
            drive_words=[0],
        )


def test_run_bittrue_kernel_rejects_words_outside_the_format() -> None:
    """Refuse fixed-point input words outside the generated harness format."""
    neuron = from_equations(*LIF["equations"], params=LIF["params"], init=LIF["init"], dt=0.1)
    with pytest.raises(ValueError, match="outside the 16-bit range"):
        run_bittrue_kernel(
            neuron,
            data_width=16,
            fraction=8,
            overflow="saturate",
            rounding="truncate",
            drive_words=[40_000],
        )
    with pytest.raises(ValueError, match="non-empty"):
        run_bittrue_kernel(
            neuron,
            data_width=16,
            fraction=8,
            overflow="saturate",
            rounding="truncate",
            drive_words=[],
        )
    harness = harness_main(neuron, "k", 16)
    assert "k_step(&st, (int16_t)word)" in harness
    assert "row[1] = (int64_t)st.v_out;" in harness


def test_native_command_failures_are_bounded() -> None:
    """A program that fails gives its status and text, or no version."""
    with pytest.raises(NativeExecutionError, match="exited 1: x$"):
        bit_true_execution.run_native_command(
            [sys.executable, "-c", "import sys; sys.exit('x')"], timeout_seconds=time_limit(60)
        )
    # GNU false prints its version and ends with status 1.
    fails = shutil.which("false")
    assert fails is not None
    assert bit_true_execution.native_tool_version(fails, "gcc") == "available-version-unreported"


@requires_gcc
def test_bit_true_run_compares_every_state_and_event_against_float64() -> None:
    """The fixed run is the kernel's decoded words; all variables and spikes are compared."""
    result = precision_compare(
        ["dv/dt = (-(v - E_L) - w + I) / tau_m", "dw/dt = (a * (v - E_L) - w) / tau_w"],
        "v > -50",
        "v = -65; w = w + b",
        {"E_L": -65.0, "tau_m": 10.0, "tau_w": 30.0, "a": 0.5, "b": 2.0},
        {"v": -65.0, "w": 0.0},
        0.1,
        60.0,
        20.0,
    )
    assert result["schema_version"] == PRECISION_COMPARE_SCHEMA_VERSION
    assert result["contract"]["kind"] == "precision-compare"
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    assert result["fixed_result"]["state_layout"]["source"] == "equations"
    words = result["fixed_result"]["words"]
    assert set(words["state"]) == {"v", "w"}
    n_steps = result["float_result"]["n_steps"]
    assert len(words["state"]["v"]) == n_steps == len(words["drive"])
    decoded = np.asarray(words["state"]["v"], dtype=np.float64) / 256.0
    assert decoded.tolist() == result["fixed_result"]["raw"]["states"]["v"]
    comparison = result["comparison"]
    assert set(comparison["bit_true"]["variables"]) == {"v", "w"}
    assert set(comparison["parameter_quantisation"]["variables"]) == {"v", "w"}
    for block in ("bit_true", "parameter_quantisation"):
        for metrics in comparison[block]["variables"].values():
            assert len(metrics["trace"]) == n_steps
            assert len(metrics["display"]) == len(result["float_result"]["time"])
            assert metrics["max_abs_error"] >= metrics["final_abs_error"] >= 0.0
    events = comparison["bit_true"]["events"]
    assert events["reference_count"] == result["float_result"]["spike_count"]
    assert events["candidate_count"] == result["fixed_result"]["spike_count"]
    assert result["error"]["kind"] == "bit-true-vs-float64"
    assert result["error"]["variable"] == "v"
    assert result["error"]["display"] == comparison["bit_true"]["variables"]["v"]["display"]
    assert result["arithmetic"]["q_format"] == "Q8.8"
    assert result["arithmetic"]["kernel_sha256"] != result["arithmetic"]["harness_sha256"]
    assert result["encoding"]["dt"]["word"] == 26
    assert result["encoding"]["params"]["tau_w"]["quantised"] == 30.0
    assert result["quantized_params"]["a"] == 0.5
    assert result["parameter_quantisation_result"]["dt"] == 0.1
    assert result["encoding"]["dt"]["quantised"] == pytest.approx(26 / 256)


@requires_gcc
def test_bit_true_saturation_is_distinguishable_from_parameter_rounding() -> None:
    """An integrator driven past the word range saturates in the kernel only."""
    saturating = precision_compare(["dv/dt = I"], None, None, {}, {"v": 0.0}, 0.1, 50.0, 100.0)
    per_variable = saturating["comparison"]["bit_true"]["saturation"]["per_variable"]["v"]
    assert per_variable["steps_at_max"] > 0
    assert saturating["fixed_result"]["final_state"]["v"] == pytest.approx(127.99609375)
    bit_true_error = saturating["comparison"]["bit_true"]["variables"]["v"]["max_abs_error"]
    parameter_error = saturating["comparison"]["parameter_quantisation"]["variables"]["v"][
        "max_abs_error"
    ]
    assert bit_true_error > 1000.0 > parameter_error

    wrapping = precision_compare(
        ["dv/dt = I"], None, None, {}, {"v": 0.0}, 0.1, 50.0, 100.0, overflow="wrap"
    )
    assert wrapping["arithmetic"]["overflow"] == "wrap"
    assert wrapping["fixed_result"]["final_state"]["v"] < 0.0
    assert wrapping["comparison"]["bit_true"]["saturation"]["per_variable"]["v"] == {
        "steps_at_max": 0,
        "steps_at_min": 0,
    }


@requires_gcc
def test_nearest_rounding_and_wider_word_reduce_the_error() -> None:
    """Compare observed errors for nearest rounding and the wider word format."""
    truncate = precision_compare(**LIF)
    wide = precision_compare(**{**LIF, "q_format": "Q16.16"})
    assert (
        wide["comparison"]["bit_true"]["variables"]["v"]["max_abs_error"]
        < (truncate["comparison"]["bit_true"]["variables"]["v"]["max_abs_error"])
    )
    assert wide["arithmetic"]["q_format"] == "Q16.16"
    nearest = precision_compare(**{**LIF, "rounding": "nearest"})
    assert nearest["arithmetic"]["rounding"] == "nearest"
    assert nearest["arithmetic"]["kernel_sha256"] != truncate["arithmetic"]["kernel_sha256"]


@requires_gcc
def test_large_finite_sine_reaches_float_and_compiled_precision_runs() -> None:
    """Apply the recovered waveform to the floating reference and fixed-point kernel."""
    dt = math.ldexp(1.0, -10)
    frequency = math.ldexp(1.0, 1023)
    result = precision_compare(
        ["dv/dt = I"],
        threshold=None,
        reset=None,
        params=None,
        init=None,
        dt=dt,
        duration=4 * dt,
        protocol="sine",
        frequency_hz=frequency,
        current=0.5,
        q_format="Q16.16",
    )
    phase_at_first_step = math.ldexp(math.tau / 1000.0, 1013)
    expected = [0.5 * math.sin(step * phase_at_first_step) for step in range(4)]
    assert result["float_result"]["raw"]["drive"] == pytest.approx(expected, abs=1e-15)
    np.testing.assert_allclose(result["fixed_result"]["raw"]["drive"], expected, atol=2**-17)


@requires_gcc
def test_sine_protocol_feeds_the_same_drive_to_every_run() -> None:
    """Feed the same declared sine drive into every precision comparison."""
    result = precision_compare(**{**LIF, "protocol": "sine", "frequency_hz": 40.0})
    drive = result["encoding"]["drive"]
    assert drive["protocol"] == "sine" and drive["frequency_hz"] == 40.0
    assert drive["max_abs_error"] <= 1 / 512
    assert (
        result["float_result"]["raw"]["drive"][:3]
        == result["parameter_quantisation_result"]["raw"]["drive"][:3]
    )
    quantised = np.asarray(result["fixed_result"]["raw"]["drive"])
    requested = np.asarray(result["float_result"]["raw"]["drive"])
    assert np.max(np.abs(quantised - requested)) <= 1 / 512


@requires_gcc
def test_precision_uses_the_decimal_grid_for_float_and_compiled_runs(client: TestClient) -> None:
    """Measure the third complete step in the real compiler and the float reference."""
    response = client.post(
        "/api/precision",
        json={
            "equations": ["dv/dt = I"],
            "dt": 0.1,
            "duration": 0.3,
            "current": 20.0,
            "q_format": "Q16.16",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    for run in ("float_result", "fixed_result", "parameter_quantisation_result"):
        assert result[run]["n_steps"] == len(result[run]["raw"]["states"]["v"]) == 3
    assert result["float_result"]["final_state"]["v"] == pytest.approx(6.0)


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
def test_precision_refuses_a_request_without_room_for_complete_traces(
    client: TestClient, route: str
) -> None:
    """Refuse a valid clock whose per-step scalar results exceed the raw budget."""
    response = client.post(
        route,
        json={
            "equations": [f"dx{index}/dt = 0" for index in range(100)],
            "duration": 2500.0,
            "dt": 0.125,
            "current": 0.0,
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "ode",
        "field": "duration",
        "reason": (
            "precision comparison needs 2020000 raw elements per run, above the budget of "
            "2000000; reduce the duration or the number of states"
        ),
    }


@pytest.mark.parametrize(
    ("request_body", "field", "reason"),
    [
        ({"dt": 128.0, "duration": 256.0}, "dt", "not representable"),
        (
            {"equations": ["dv/dt = I / tau"], "params": {"tau": 0.0001}},
            "equations",
            "encodes to zero",
        ),
    ],
)
def test_precision_refuses_invalid_words_after_timing_admission(
    client: TestClient, request_body: dict[str, Any], field: str, reason: str
) -> None:
    """Keep representability and nonzero divisor checks on the real precision route."""
    control = {"equations": ["dv/dt = I"], "dt": 0.1, "duration": 0.3, "current": 20.0}
    response = client.post("/api/precision", json={**control, **request_body})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["field"] == field
    assert reason in detail["reason"]


@requires_gcc
def test_precision_keeps_a_state_dependent_divisor_in_the_compiled_run(
    client: TestClient,
) -> None:
    """Compare the changing denominator in float64 and in each generated C step."""
    response = client.post(
        "/api/precision",
        json={
            "equations": ["dv/dt = I / (v + 1)"],
            "init": {"v": 1.0},
            "dt": 0.125,
            "duration": 0.375,
            "current": 2.0,
            "q_format": "Q8.8",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    words = [288, 318, 346]
    assert result["fixed_result"]["n_steps"] == 3
    assert result["fixed_result"]["words"]["state"]["v"] == words
    assert result["fixed_result"]["raw"]["states"]["v"] == [word / 256 for word in words]
    expected = [1.125, 1.2426470588235294, 1.354122468659595]
    for run in ("float_result", "parameter_quantisation_result"):
        assert result[run]["n_steps"] == 3
        assert result[run]["raw"]["states"]["v"] == pytest.approx(expected)


@requires_gcc
@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
def test_precision_checks_each_state_reset_before_compiling(client: TestClient, route: str) -> None:
    """Refuse a narrow word that would distort the second reset and verify the wider run."""
    request = {
        "equations": ["dv/dt = I", "dw/dt = 0"],
        "init": {"v": 0.0, "w": -100.0},
        "threshold": "v > 0",
        "reset": "v = v * 0.5; w = w + 200.0;",
        "dt": 0.125,
        "duration": 0.125,
        "current": 2.0,
    }
    rejection = client.post(route, json={**request, "q_format": "Q8.8"})
    assert rejection.status_code == 422, rejection.text
    detail = rejection.json()["detail"]
    assert detail["error"] == "invalid_model_input"
    assert detail["field"] == "reset"
    assert "literal 200.0" in detail["reason"]

    response = client.post(route, json={**request, "q_format": "Q16.16"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    for run in ("float_result", "fixed_result", "parameter_quantisation_result"):
        assert result[run]["n_steps"] == 1
        assert result[run]["spike_count"] == 1
        assert result[run]["raw"]["states"] == {"v": [0.125], "w": [100.0]}


@requires_gcc
@pytest.mark.parametrize("current", [1.0, 1.0 + 2**-25])
def test_precision_summary_preserves_sub_micro_errors(client: TestClient, current: float) -> None:
    """Distinguish exact agreement from accumulating half-word-resolution errors."""
    response = client.post(
        "/api/precision",
        json={
            "equations": ["dv/dt = I"],
            "init": {"v": 0.0},
            "current": current,
            "dt": 1.0,
            "duration": 4.0,
            "q_format": "Q8.24",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    # Each unit step adds I in float64 and one in Q8.24.
    steps = [1, 2, 3, 4]
    assert result["fixed_result"]["states"]["v"] == steps
    differences = [n * (current - 1.0) for n in steps]
    error = result["error"]
    assert error["trace"] == differences
    assert error["max_error"] == differences[-1]
    assert error["mean_error"] == sum(differences) / 4
    assert error["rms_error"] == math.sqrt(sum(d * d for d in differences) / 4)
    assert error["first_divergence_step"] == (1 if current > 1 else None)


@requires_gcc
def test_precision_route_returns_contract_metadata_and_refuses_clamps(client: TestClient) -> None:
    """Expose precision metadata while refusing requests which would be clamped."""
    response = client.post("/api/precision", json=LIF)
    assert response.status_code == 200
    payload = response.json()
    assert payload["analysis_metadata"]["analysis_type"] == "precision"
    assert payload["analysis_metadata"]["contract"] == "precision-compare"
    assert payload["analysis_metadata"]["domain"] == "complete"
    assert payload["fixed_result"]["backend"] == "bit-true-kernel"

    rejected = client.post(
        "/api/precision", json={**LIF, "params": {**LIF["params"], "tau_m": 200.0}}
    )
    assert rejected.status_code == 422
    assert rejected.json()["detail"]["field"] == "params.tau_m"

    forbidden = client.post("/api/precision", json={**LIF, "unknown": 1})
    assert forbidden.status_code == 422

    cosim = client.post("/api/ir/cosim", json={**LIF, "q_format": "Q16.16"})
    assert cosim.status_code == 200
    assert cosim.json()["arithmetic"]["q_format"] == "Q16.16"


def test_precision_route_reports_missing_compiler_as_503(tmp_path: Path) -> None:
    """Refuse requests on an installation whose executable search path has no compiler."""
    script = """
import json, shutil, sys
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
client = TestClient(
    create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
)
answer = {"gcc": shutil.which("gcc")}
for route in ("/api/precision", "/api/ir/cosim"):
    response = client.post(route, json=json.loads(sys.argv[1]))
    answer[route] = [response.status_code, response.json()["detail"]]
print(json.dumps(answer))
"""
    answer = run_in_installation(
        SOURCE_PACKAGE.parent, script, json.dumps(LIF), environment={"PATH": str(tmp_path)}
    )
    assert answer.pop("gcc") is None
    assert set(answer) == {"/api/precision", "/api/ir/cosim"}
    for status, detail in answer.values():
        assert (status, detail["error"], detail["tools"]) == (
            503,
            "native_tool_unavailable",
            ["gcc"],
        )


def test_diffusion_noise_runs_in_both_arithmetics_and_is_stated() -> None:
    """Since xi is the counter-based draw, the compare runs it and states its key and stream."""
    request = {**LIF, "equations": ["dv/dt = -(v - E_L) / tau_m + I / C + xi"]}
    result = precision_compare(**request)
    randomness = str(result["arithmetic"]["randomness"])
    assert randomness.startswith("counter-based Philox4x32-10 keyed by seed")
    assert "xi is randn() of call site 2**32 - 1" in randomness
    floats = result["float_result"]["states"]["v"]
    fixed = result["fixed_result"]["states"]["v"]
    assert len(floats) == len(fixed) > 0 and floats != fixed


def test_bit_true_input_limits_precede_compilation() -> None:
    """Reject unsupported tools and oversized inputs before starting a compiler."""
    with pytest.raises(ValueError, match="Unsupported native tool"):
        bit_true_execution.resolve_native_tool("gcc-wrapper")
    neuron = from_equations(*LIF["equations"], params=LIF["params"], init=LIF["init"], dt=0.1)
    drive = np.broadcast_to(np.int64(0), (bit_true_execution.MAX_BIT_TRUE_STEPS + 1,))
    with pytest.raises(ValueError, match="drive exceeds"):
        run_bittrue_kernel(
            neuron,
            data_width=16,
            fraction=8,
            overflow="saturate",
            rounding="truncate",
            drive_words=drive,
        )


@requires_gcc
def test_short_native_trace_is_refused(tmp_path: Path) -> None:
    """A compiled program that stops reading its drive early gives no partial result.

    The compiler's own search path names a header whose ``fread`` delivers one
    word and then reports the end of the file. The generated program treats that
    as the end of its input and returns zero, as it would after a read error.
    """
    headers = tmp_path / "headers"
    headers.mkdir()
    (headers / "stdio.h").write_text(
        "#include_next <stdio.h>\n"
        "static int words_read;\n"
        "#define fread(...) (words_read++ == 0 ? fread(__VA_ARGS__) : 0)\n",
        encoding="utf-8",
    )
    script = """
import json, sys
from sc_neurocore.neurons.equation_builder import from_equations
from sc_neurocore.studio.bit_true_execution import NativeExecutionError, run_bittrue_kernel
neuron = from_equations("dv/dt = I - v", init={"v": 0.0}, dt=0.1)
try:
    run_bittrue_kernel(
        neuron, data_width=16, fraction=8, overflow="saturate", rounding="truncate",
        drive_words=[0, 256],
    )
    answer = "accepted"
except NativeExecutionError as refusal:
    answer = str(refusal)
print(json.dumps({"answer": answer}))
"""
    refused = run_in_installation(
        SOURCE_PACKAGE.parent, script, environment={"CPATH": str(headers)}
    )
    assert refused == {"answer": "bit-true kernel emitted 2 words, expected 4"}
    # The same program with the installed header reads its whole drive.
    assert run_in_installation(SOURCE_PACKAGE.parent, script) == {"answer": "accepted"}
