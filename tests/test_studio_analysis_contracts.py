# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio analysis metric-contract tests

"""Every Studio analysis states its metric contract; undefined points are not zeros."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.analysis import (
    bifurcation_sweep,
    fi_curve_sweep,
    frequency_response,
    heatmap_2d,
    sensitivity_analysis,
    spike_triggered_average,
)
from sc_neurocore.studio.analysis_contract import (
    METRIC_CONTRACT_SCHEMA_VERSION,
    MetricContract,
    attach_contract,
    contract_summary,
)
from sc_neurocore.studio.analysis_manifest import build_analysis_result_manifest
from sc_neurocore.studio.app import create_app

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


@pytest.fixture
def client() -> TestClient:
    """Provide the actual Studio API for analysis metric contracts."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def _rate_fn(rate_of: Any) -> Any:
    def fake(**cfg: Any) -> dict[str, Any]:
        return {"stats": {"rate_hz": float(rate_of(cfg))}}

    return fake


def test_metric_contract_validates_and_serialises() -> None:
    """Preserve metric units, domain and schema when serialising a contract."""
    contract = MetricContract(
        kind="fi-curve",
        definition="rate",
        units={"rates": "Hz"},
        applicability=("constant current",),
        limitations=("one spike per duration",),
        domain="partial",
        domain_detail={"undefined": 1},
    )
    public = contract.to_public_dict()
    assert public["schema_version"] == METRIC_CONTRACT_SCHEMA_VERSION
    assert public["units"] == {"rates": "Hz"} and public["domain"] == "partial"
    payload = attach_contract({"rates": [1.0]}, contract)
    assert contract_summary(payload) == ("fi-curve", "partial")
    assert contract_summary({"rates": [1.0]}) == (None, None)
    with pytest.raises(ValueError, match="kind"):
        MetricContract(kind="", definition="x", units={}, applicability=())
    with pytest.raises(ValueError, match="definition must not be empty"):
        MetricContract(kind="k", definition="", units={}, applicability=())
    # A deserialised contract can carry any domain text; the dataclass must refuse it.
    unknown_domain: dict[str, Any] = {
        "kind": "k",
        "definition": "x",
        "units": {},
        "applicability": (),
        "domain": "void",
    }
    with pytest.raises(ValueError, match="domain"):
        MetricContract(**unknown_domain)
    with pytest.raises(ValueError, match="unknown domain"):
        contract_summary({"contract": {"kind": "k", "domain": "void"}})


@pytest.mark.parametrize("kind", [7, "", None], ids=["number", "empty", "absent"])
def test_a_contract_block_without_a_named_kind_has_no_summary(kind: object) -> None:
    """Read a contract block whose kind is not a non-empty string as no contract.

    Parameters
    ----------
    kind : object
        The kind the block carries; ``None`` leaves the key out.
    """
    block: dict[str, object] = {"domain": "void"}
    if kind is not None:
        block["kind"] = kind
    assert contract_summary({"contract": block}) == (None, None)


def test_manifest_records_contract_kind_and_domain() -> None:
    """Bind the analysis manifest to the declared metric kind and domain."""
    payload = attach_contract(
        {"rates": [0.0]},
        MetricContract(
            kind="fi-curve", definition="rate", units={}, applicability=(), domain="empty"
        ),
    )
    manifest = build_analysis_result_manifest(
        analysis_type="fi_curve", source="ode", request_payload={}, result_payload=payload
    ).to_public_dict()
    assert manifest["contract"] == "fi-curve" and manifest["domain"] == "empty"
    output_keys = manifest["output_keys"]
    assert isinstance(output_keys, list) and "contract" in output_keys


def test_sensitivity_reports_undefined_points_with_reasons() -> None:
    """A zero parameter and a zero base rate are undefined elasticities, not 0.0."""
    silent = sensitivity_analysis(_rate_fn(lambda cfg: 0.0), {"params": {"a": 1.0}}, ["a"])
    assert silent["base_rate"] == 0.0
    row = silent["sensitivities"][0]
    assert row["sensitivity"] is None and "no spikes" in row["reason"]
    assert silent["contract"]["domain"] == "empty"
    assert silent["contract"]["units"]["sensitivity"] == "dimensionless"

    def rate(cfg: dict[str, Any]) -> float:
        return 10.0 * float(cfg["params"]["a"]) + 5.0

    mixed = sensitivity_analysis(_rate_fn(rate), {"params": {"a": 2.0, "z": 0.0}}, ["z", "a"])
    rows = {row["param"]: row for row in mixed["sensitivities"]}
    assert rows["z"]["sensitivity"] is None and "zero parameter" in rows["z"]["reason"]
    # elasticity = |d rate / d a| · |a| / rate = 10 · 2 / 25 = 0.8
    assert rows["a"]["sensitivity"] == pytest.approx(0.8)
    assert [row["param"] for row in mixed["sensitivities"]] == ["a", "z"]
    assert mixed["contract"]["domain"] == "partial"
    assert mixed["contract"]["domain_detail"] == {"undefined": 1, "total": 2}


def test_fi_curve_and_frequency_response_state_their_rate_definition() -> None:
    """State the rate definition alongside current and frequency response values."""
    fi = fi_curve_sweep(_rate_fn(lambda cfg: cfg["current"]), 0.0, 10.0, 3)
    assert fi["currents"] == [0.0, 5.0, 10.0] and fi["rates"] == [0.0, 5.0, 10.0]
    assert fi["contract"]["kind"] == "fi-curve"
    assert "transient" in fi["contract"]["definition"]
    assert fi["contract"]["units"]["rates"] == "Hz"

    # The estimator on spike trains whose answer is known: one spike at every
    # drive peak (vector strength 1, no lag), then at every trough.
    def locked(offset_cycles: float) -> Callable[..., dict[str, Any]]:
        def simulate(**cfg: Any) -> dict[str, Any]:
            period_steps = round(1000.0 / cfg["frequency_hz"] / 0.1)
            first = round((0.25 + offset_cycles) * period_steps) - 1
            return {
                "spikes": list(range(first, 2000, period_steps)),
                "observation": {"dt": 0.1},
                "n_steps": 2000,
            }

        return simulate

    peaks = frequency_response(locked(0.0), {}, 10.0, 20.0, 2, bias=4.0)
    assert peaks["contract"]["kind"] == "frequency-response"
    assert peaks["contract"]["units"]["frequencies_hz"] == "Hz"
    assert peaks["contract"]["units"]["phase_lag_deg"] == "degrees"
    assert peaks["amplitude"] == 2.0 and peaks["cycles"] == [2, 4]
    assert peaks["vector_strength"] == pytest.approx([1.0, 1.0])
    assert peaks["phase_lag_deg"] == pytest.approx([0.0, 0.0], abs=1e-6)
    # One spike per cycle: rate f, first harmonic 2f, gain 2f / (depth · bias).
    assert peaks["rates"] == pytest.approx([10.0, 20.0])
    assert peaks["modulation_hz"] == pytest.approx([20.0, 40.0])
    assert peaks["gain"] == pytest.approx([10.0, 20.0])
    troughs = frequency_response(locked(0.5), {}, 10.0, 10.0, 3, bias=4.0)
    assert [abs(lag) for lag in troughs["phase_lag_deg"]] == pytest.approx([180.0] * 3)

    negative = frequency_response(locked(0.0), {}, 10.0, 20.0, 2, bias=-4.0)
    assert negative["gain"] == peaks["gain"]
    assert [abs(lag) for lag in negative["phase_lag_deg"]] == pytest.approx([180.0, 180.0])
    assert negative["phase_reference"] == "signed-drive-maximum"

    mismatched_clock = frequency_response(locked(0.0), {"dt": 0.01}, 5000.0, 5000.0, 2)
    assert mismatched_clock["point_status"] == ["insufficient_sampling"] * 2
    assert mismatched_clock["samples_per_period"] == [2.0] * 2

    # A period longer than the run is not measured, and the domain says so.
    slow = frequency_response(locked(0.0), {}, 0.1, 10.0, 3, bias=4.0)
    assert slow["cycles"] == [0, 0, 2]
    assert slow["rates"][:2] == [None, None] and slow["gain"][:2] == [None, None]
    assert slow["contract"]["domain"] == "partial"
    assert slow["contract"]["domain_detail"] == {"frequencies": 3, "measured": 1}

    with pytest.raises(ValueError, match="non-zero"):
        frequency_response(locked(0.0), {}, 1.0, 2.0, 3, bias=0.0)
    with pytest.raises(ValueError, match="depth"):
        frequency_response(locked(0.0), {}, 1.0, 2.0, 3, bias=1.0, depth=1.0)


def test_frequency_response_refuses_invalid_clocks_and_ranges() -> None:
    """Reject invalid direct Python inputs and nonphysical observation clocks."""

    def simulated(**_config: Any) -> dict[str, Any]:
        """Supply an invalid result clock to the real estimator."""
        return {"spikes": [], "observation": {"dt": 0.0}, "n_steps": 20}

    with pytest.raises(ValueError, match="positive finite bounds"):
        frequency_response(simulated, {}, 3.0, 2.0, 3)
    with pytest.raises(ValueError, match="positive effective simulation step"):
        frequency_response(simulated, {}, effective_step_ms=float("inf"))
    with pytest.raises(ValueError, match="positive effective simulation step"):
        frequency_response(simulated, {})


def test_bifurcation_sweep_is_labelled_as_a_numerical_extrema_sweep() -> None:
    """Label sampled extrema without claiming analytic bifurcation continuation."""

    def simulate(**cfg: Any) -> dict[str, Any]:
        gain = float(cfg["params"]["g"])
        trace = [gain * (1.0 if index % 2 else -1.0) for index in range(40)]
        return {"raw": {"included": True, "states": {"v": trace, "w": [0.0] * 40}}}

    sweep = bifurcation_sweep(simulate, {"params": {}, "protocol": "sine"}, "g", 0.0, 1.0, 3)
    assert sweep["contract"]["kind"] == "numerical-extrema-sweep"
    assert any(
        "not a bifurcation continuation" in item for item in sweep["contract"]["limitations"]
    )
    assert sweep["variable"] == "v" and sweep["protocol"] == "sine"
    assert sweep["attractor_kinds"] == ["fixed_point", "extrema", "extrema"]
    assert sweep["attractors"][0] == [0.0]
    assert sweep["attractors"][2] == [-1.0, 1.0]

    other = bifurcation_sweep(simulate, {"params": {}}, "g", 0.0, 1.0, 2, variable="w")
    assert other["variable"] == "w" and other["attractor_kinds"] == ["fixed_point", "fixed_point"]

    def short(**cfg: Any) -> dict[str, Any]:
        return {"raw": {"included": True, "states": {"v": [0.0, 1.0, 0.0]}}}

    assert bifurcation_sweep(short, {"params": {}}, "g", 0.0, 1.0, 2)["attractor_kinds"] == [
        "insufficient_samples",
        "insufficient_samples",
    ]
    with pytest.raises(ValueError, match="not a state trace"):
        bifurcation_sweep(simulate, {"params": {}}, "g", 0.0, 1.0, 2, variable="missing")


def test_heatmap_and_spike_triggered_average_carry_contracts() -> None:
    """Attach metric contracts to rate maps and spike-triggered averages."""
    heat = heatmap_2d(
        _rate_fn(lambda cfg: cfg["params"]["x"] + cfg["params"]["y"]),
        {"params": {}},
        "x",
        0.0,
        1.0,
        2,
        "y",
        0.0,
        1.0,
        2,
    )
    assert heat["contract"]["kind"] == "rate-map" and heat["failed_points"] == 0

    sta = spike_triggered_average([], [0.0] * 100, [10, 50, 98], 0.1, window_ms=2.0)
    assert sta["n_spikes"] == 2
    assert sta["contract"]["domain"] == "partial"
    assert sta["contract"]["domain_detail"] == {"spikes": 3, "windows_used": 2}
    empty = spike_triggered_average([], [0.0] * 10, [1], 0.1)
    assert empty["average"] == [] and empty["contract"]["domain"] == "empty"


def test_spike_triggered_average_clamps_a_short_window_and_reports_no_complete_window() -> None:
    """A window shorter than one step still spans one step each side; edge spikes give no average.

    At a 1 ms step a 1 ms window rounds down to no step either side, so it is
    widened to one, and each spike averages the step before it and its own.
    Spikes so near the trace edges that no window fits leave an empty average
    whose contract counts both spikes and no window used.
    """
    clamped = spike_triggered_average([], [float(step) for step in range(10)], [4, 6], 1.0, 1.0)
    assert clamped["time_ms"] == [-1.0, 0.0]
    assert clamped["average"] == [4.0, 5.0]
    assert clamped["contract"]["domain"] == "complete"
    edge = spike_triggered_average([], [0.0] * 10, [0, 9], 0.1, window_ms=2.0)
    assert (edge["average"], edge["n_spikes"]) == ([], 0)
    assert edge["contract"]["domain"] == "empty"
    assert edge["contract"]["domain_detail"] == {"spikes": 2, "windows_used": 0}


def test_spike_triggered_average_counts_a_window_that_ends_at_the_last_sample() -> None:
    """A window whose end meets the trace length holds only recorded samples, so it counts.

    One step more would leave the trace: with six samples and one step either side, the
    spike at step five is averaged, and a spike at step six is not.
    """
    ramp = [float(step) for step in range(6)]
    whole = spike_triggered_average([], ramp, [1, 3, 5], 10.0, 20.0)
    assert (whole["average"], whole["n_spikes"]) == ([2.0, 3.0], 3)
    assert whole["contract"]["domain"] == "complete"
    beyond = spike_triggered_average([], ramp, [1, 3, 6], 10.0, 20.0)
    assert (beyond["average"], beyond["n_spikes"]) == ([1.0, 2.0], 2)
    assert beyond["contract"]["domain"] == "partial"


LARGEST = sys.float_info.max


@pytest.mark.parametrize(
    ("samples", "mean"),
    [
        ((1.7e308, 1.7e308, 1.7e308), 1.7e308),
        ((LARGEST,) * 5, LARGEST),
        ((-1.7e308, -1.7e308, 1.7e308), -1.7e308 / 3),
        ((LARGEST, LARGEST, -LARGEST, -LARGEST), 0.0),
    ],
    ids=["equal", "largest number", "opposite signs", "cancelling"],
)
def test_spike_triggered_average_of_finite_samples_is_finite(
    samples: tuple[float, ...], mean: float
) -> None:
    """Average samples whose sum passes the largest number to their finite mean.

    Every spike step holds one large sample and every step before it holds -50, whose
    average stays exact next to it. The answer serialises as strict JSON, which refuses
    an infinite average.
    """
    trace = [value for sample in samples for value in (-50.0, sample)]
    spikes = list(range(1, len(trace), 2))

    answer = spike_triggered_average([], trace, spikes, 10.0, 20.0)

    before, at_spike = answer["average"]
    assert before == -50.0
    assert at_spike == pytest.approx(mean, rel=1e-15, abs=0.0)
    assert min(samples) <= at_spike <= max(samples)
    json.dumps(answer, allow_nan=False)


def test_spike_triggered_average_keeps_the_plain_mean_and_a_sample_that_is_not_finite() -> None:
    """Leave an ordinary mean at its exact value and an infinite sample visible as infinite.

    The smallest numbers show that an ordinary mean is not scaled: dividing them by a power
    of two first would round them away.
    """
    trace = [0.1, 0.2, 0.3, 0.7, math.inf, 0.4]
    answer = spike_triggered_average([], trace, [1, 3, 5], 10.0, 20.0)
    assert answer["average"] == [math.inf, float(np.mean([0.2, 0.7, 0.4]))]
    tiny = [0.0, 5e-324, 0.0, 1e-323, 0.0, 1.5e-323]
    assert spike_triggered_average([], tiny, [1, 3, 5], 10.0, 20.0)["average"] == [0.0, 1e-323]


def test_analysis_routes_attach_contract_and_manifest_summary(client: TestClient) -> None:
    """Carry metric definitions and manifest metadata through the HTTP response."""
    fi = client.post(
        "/api/fi-curve", json={**LIF, "i_min": 0.0, "i_max": 20.0, "i_steps": 3}
    ).json()
    assert fi["contract"]["kind"] == "fi-curve"
    assert fi["analysis_metadata"]["contract"] == "fi-curve"
    assert fi["analysis_metadata"]["domain"] == "complete"

    silent = client.post("/api/sensitivity", json={**LIF, "current": 0.0}).json()
    assert silent["analysis_metadata"]["domain"] == "empty"
    assert all(row["sensitivity"] is None for row in silent["sensitivities"])

    sweep = client.post(
        "/api/bifurcation",
        json={
            **LIF,
            "sweep_param": "C",
            "sweep_min": 0.5,
            "sweep_max": 3.0,
            "sweep_steps": 5,
            "variable": "v",
        },
    ).json()
    assert sweep["contract"]["kind"] == "numerical-extrema-sweep"
    assert sweep["variable"] == "v" and len(sweep["attractor_kinds"]) == 5
    assert sweep["analysis_metadata"]["contract"] == "numerical-extrema-sweep"

    freq = client.post("/api/freq-response", json={**LIF, "bias": 20.0, "n_freqs": 3}).json()
    assert freq["analysis_metadata"]["contract"] == "frequency-response"
