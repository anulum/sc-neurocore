# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Frequency response through the Studio HTTP API

"""Verify signed phase, sampling limits and the distinction between absent metrics."""

from __future__ import annotations

import cmath
import math
from typing import TYPE_CHECKING

import pytest

from tests.studio_endpoints_support import MODEL
from tests.studio_endpoints_support import client as client

if TYPE_CHECKING:
    from starlette.testclient import TestClient

SQUARE_DRIVE = {
    "equations": ["dv/dt = I * I"],
    "init": {"v": 0.0},
    "threshold": "v > 70.123",
    "reset": "v = 0",
    "duration": 200.0,
    "dt": 1.0,
    "bias": 4.0,
    "depth": 0.5,
    "freq_min": 20.0,
    "freq_max": 20.0,
    "n_freqs": 3,
}


def _square_drive_reference(bias: float) -> tuple[float, float, float]:
    """Integrate held current independently, then compare output and input phasors."""
    potential = 0.0
    times: list[float] = []
    for tick in range(200):
        current = bias * (1 + 0.5 * math.sin(math.tau * tick / 50))
        potential += current * current
        if potential > 70.123:
            times.append(tick + 1)
            potential = 0.0
    phasor = sum(cmath.exp(-1j * math.tau * t / 50) for t in times)
    signed_input = -0.5j * bias
    lag = (-math.degrees(cmath.phase(phasor / signed_input)) + 180.0) % 360.0 - 180.0
    return len(times) / 0.2, 2 * abs(phasor) / (0.2 * abs(signed_input)), lag


class TestFreqResponseEndpoint:
    """Exercise the actual request schema, simulation and public response."""

    @pytest.mark.parametrize("explicit_null", [False, True], ids=["omitted", "explicit-null"])
    def test_freq_response(self, client: TestClient, explicit_null: bool) -> None:
        """A null retired amplitude leaves the signed drive and its measured phase intact."""
        lags: list[float] = []
        for bias in (4.0, -4.0):
            payload: dict[str, object] = {**SQUARE_DRIVE, "bias": bias}
            if explicit_null:
                payload["amplitude"] = None
            response = client.post("/api/freq-response", json=payload)
            assert response.status_code == 200, response.text
            result = response.json()
            rate, gain, lag = _square_drive_reference(bias)
            assert result["rates"] == pytest.approx([rate] * 3)
            assert result["gain"] == pytest.approx([gain] * 3)
            assert result["phase_lag_deg"] == pytest.approx([lag] * 3)
            assert result["phase_reference"] == "signed-drive-maximum"
            assert result["phase_quantization_deg"] == pytest.approx([3.6] * 3)
            assert result["samples_per_period"] == [50.0] * 3
            assert result["point_status"] == ["measured"] * 3
            assert result["contract"]["domain"] == "complete"
            lags.append(result["phase_lag_deg"][0])
        assert abs(lags[0] - lags[1]) == pytest.approx(180.0)

    @pytest.mark.parametrize("frequency", [500.0, 501.0, 1020.0, 1e308])
    def test_nyquist_and_aliases_are_not_measurements(
        self, client: TestClient, frequency: float
    ) -> None:
        """Reject sampling aliases and the Nyquist equality before estimating a response."""
        response = client.post(
            "/api/freq-response",
            json={**SQUARE_DRIVE, "freq_min": frequency, "freq_max": frequency},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["frequencies_hz"] == [frequency] * 3
        assert result["point_status"] == ["insufficient_sampling"] * 3
        assert result["contract"]["domain"] == "empty"
        assert result["rates"] == result["gain"] == result["phase_lag_deg"] == [None] * 3
        assert max(result["samples_per_period"]) <= 2.0

    def test_just_below_nyquist_remains_in_the_domain(self, client: TestClient) -> None:
        """An in-range point retains the rate with the effective samples per period."""
        frequency = 499.0
        response = client.post(
            "/api/freq-response",
            json={**SQUARE_DRIVE, "freq_min": frequency, "freq_max": frequency},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["point_status"][0] in {"measured", "phase_unresolved"}
        assert result["rates"][0] > 0.0
        assert result["samples_per_period"][0] > 2.0

    @pytest.mark.parametrize(
        ("derivative", "threshold", "duration", "status", "expected_rate"),
        [
            ("I * I", "v > 70.123", 49.0, "incomplete_cycle", None),
            ("0", "v > 0.9", 200.0, "silent", 0.0),
            ("1", "v > 0.9", 200.0, "phase_unresolved", 1000.0),
        ],
    )
    def test_missing_cycle_silence_and_no_resolved_modulation_are_distinct(
        self,
        client: TestClient,
        derivative: str,
        threshold: str,
        duration: float,
        status: str,
        expected_rate: float | None,
    ) -> None:
        """Keep actual zero rates while leaving phase unknown without coherent spikes."""
        response = client.post(
            "/api/freq-response",
            json={
                **SQUARE_DRIVE,
                "equations": [f"dv/dt = {derivative}"],
                "threshold": threshold,
                "duration": duration,
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["point_status"] == [status] * 3
        assert result["rates"] == [expected_rate] * 3
        assert result["phase_lag_deg"] == result["phase_quantization_deg"] == [None] * 3

    def test_unrepresentably_long_period_has_no_finite_sampling_ratio(
        self, client: TestClient
    ) -> None:
        """Keep extremely slow, finite frequencies representable in the JSON result."""
        response = client.post(
            "/api/freq-response",
            json={**SQUARE_DRIVE, "freq_min": 1e-310, "freq_max": 1e-310},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["point_status"] == ["incomplete_cycle"] * 3
        assert result["samples_per_period"] == [None] * 3

    def test_gain_overflow_is_an_input_error(self, client: TestClient) -> None:
        """A spontaneous rate can exceed the representable gain at tiny drive amplitudes."""
        response = client.post(
            "/api/freq-response",
            json={
                **SQUARE_DRIVE,
                "equations": ["dv/dt = 1"],
                "threshold": "v > 6.5",
                "bias": 1e-310,
            },
        )
        assert response.status_code == 422, response.text

    def test_catalogue_model_uses_its_resolved_clock(self, client: TestClient) -> None:
        """Keep the catalogue simulation wired to the same sampling contract."""
        response = client.post(
            "/api/freq-response",
            json={
                "model_name": MODEL,
                "dt": 0.1,
                "duration": 80.0,
                "bias": 10.0,
                "freq_min": 50.0,
                "freq_max": 50.0,
                "n_freqs": 3,
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["cycles"] == [4] * 3
        assert result["samples_per_period"] == pytest.approx([200.0] * 3)
        assert all(rate >= 0.0 for rate in result["rates"])

    @pytest.mark.parametrize(
        "bounds",
        [
            {"freq_min": 0.0},
            {"freq_min": 60.0, "freq_max": 50.0},
            {"freq_max": "inf"},
        ],
    )
    def test_invalid_frequency_range_is_refused(
        self, client: TestClient, bounds: dict[str, float | str]
    ) -> None:
        """Reject malformed frequency ranges before constructing a sweep."""
        response = client.post("/api/freq-response", json={**SQUARE_DRIVE, **bounds})
        assert response.status_code == 422, response.text

    def test_the_retired_amplitude_is_refused_with_its_reason(self, client: TestClient) -> None:
        """The retired amplitude field is refused with the reason to send bias and depth."""
        response = client.post(
            "/api/freq-response", json={"model_name": MODEL, "amplitude": 10, "n_freqs": 3}
        )
        assert response.status_code == 422
        assert "send bias and depth" in response.text

    def test_a_zero_bias_is_refused(self, client: TestClient) -> None:
        """A zero bias is refused with 422."""
        response = client.post(
            "/api/freq-response", json={"model_name": MODEL, "bias": 0.0, "n_freqs": 3}
        )
        assert response.status_code == 422
        assert "non-zero" in response.text
