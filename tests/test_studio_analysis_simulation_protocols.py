# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio analysis simulation protocols

"""Focused suite: TestSimulationProtocols from former test_studio_analysis.py."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.studio.analysis import HeatmapRefused
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.simulation import current_trace
from tests.studio_analysis_support import (
    frequency_response,
    heatmap_2d,
    simulate,
)


class TestSimulationProtocols:
    """Stimulus protocols, frequency response and heatmap sweeps."""

    def test_step_protocol(self) -> None:
        """A step protocol is zero before and 30 after its onset."""
        r = simulate(
            equations=["dv/dt = -(v - E_L) / tau_m + I / C"],
            threshold="v > -50",
            reset="v = -65",
            params={"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
            init={"v": -65.0},
            dt=0.1,
            duration=100.0,
            current=30.0,
            protocol="step",
        )
        assert "current_trace" in r
        assert r["current_trace"][0] == 0.0
        mid = len(r["current_trace"]) // 2
        assert r["current_trace"][mid] == 30.0

    def test_ramp_protocol(self) -> None:
        """A ramp protocol rises from zero to about ten."""
        r = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=0.1,
            duration=10.0,
            current=10.0,
            protocol="ramp",
        )
        assert r["current_trace"][0] == 0.0
        assert r["current_trace"][-1] == pytest.approx(10.0, rel=0.1)

    def test_sine_protocol_trace_has_ac_current(self) -> None:
        """A sine protocol swings between about -2 and 2 from zero."""
        trace = current_trace("sine", 2.0, 1000, dt=1.0, frequency_hz=10.0)
        assert trace[0] == pytest.approx(0.0)
        assert max(trace) == pytest.approx(2.0, rel=0.02)
        assert min(trace) == pytest.approx(-2.0, rel=0.02)

    def test_a_biased_sine_oscillates_about_its_bias(self) -> None:
        """A biased sine swings between about 5 and 15 from its bias of 10."""
        trace = current_trace("sine", 5.0, 1000, dt=1.0, frequency_hz=10.0, bias=10.0)
        assert trace[0] == pytest.approx(10.0)
        assert max(trace) == pytest.approx(15.0, rel=0.02)
        assert min(trace) == pytest.approx(5.0, rel=0.02)

    @pytest.mark.parametrize("amplitude", [0.0, -0.0, 0.5])
    def test_replay_bytes_stay_stable_for_an_ordinary_sine(self, amplitude: float) -> None:
        """Match the established waveform bytes, including signed zero samples."""
        dt = 0.1
        frequency = 37.0
        legacy_phase = 2 * np.pi * frequency * (np.arange(12) * dt) / 1000.0
        expected = -0.0 + amplitude * np.sin(legacy_phase)
        actual = current_trace("sine", amplitude, 12, dt, frequency, bias=-0.0)
        assert actual.tobytes() == expected.tobytes()

    def test_zero_amplitude_keeps_a_finite_bias_when_the_phase_would_overflow(self) -> None:
        """Expose the exact bias at every sample without evaluating a meaningless phase."""
        result = simulate(
            ["dv/dt = I"],
            dt=0.5,
            duration=2.0,
            protocol="sine",
            frequency_hz=math.ldexp(1.0, 1023),
            current=0.0,
            bias=2.0,
        )
        assert result["raw"]["drive"] == [2.0] * 4
        assert result["final_state"]["v"] == 4.0

    def test_a_biased_sine_refuses_a_sample_outside_float64(self) -> None:
        """Retain the catalogue model and drive field when bias plus modulation overflows."""
        with pytest.raises(ModelInputError) as refused:
            simulate_model(
                "GatedLIFNeuron",
                dt=1.0,
                duration=4.0,
                protocol="sine",
                frequency_hz=250.0,
                current=1e308,
                bias=1e308,
            )
        assert refused.value.to_public_detail() == {
            "error": "invalid_model_input",
            "model": "GatedLIFNeuron",
            "field": "current",
            "reason": "sine drive samples exceed the finite float64 range",
        }

    def test_a_bias_is_refused_for_any_protocol_but_the_sine(self) -> None:
        """A bias on a protocol other than the sine is rejected with ValueError."""
        with pytest.raises(ValueError, match="sine protocol only"):
            current_trace("constant", 5.0, 10, bias=1.0)

    def test_frequency_response_drives_a_biased_sine_on_a_real_run(self) -> None:
        """The frequency response drives a biased sine and reports positive rates and gains."""
        # A real LIF equation run: the drive stays positive about its bias.
        result = frequency_response(
            simulate,
            {
                "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
                "threshold": "v > -50",
                "reset": "v = -65",
                "params": {"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
                "init": {"v": -65.0},
                "dt": 0.1,
                "duration": 400.0,
            },
            freq_min=5.0,
            freq_max=40.0,
            n_freqs=3,
            bias=30.0,
        )
        assert result["bias"] == 30.0 and result["depth"] == 0.5 and result["amplitude"] == 15.0
        assert result["cycles"] == [2, 5, 16]
        assert all(rate is not None and rate > 0 for rate in result["rates"])
        assert all(gain is not None and gain > 0 for gain in result["gain"])
        assert result["contract"]["domain"] == "complete"

    def test_heatmap_2d_returns_failure_metadata_on_success(self) -> None:
        """An integrator needs 1 / (rise * gain) steps, so every rate of the grid is known."""
        result = heatmap_2d(
            simulate,
            base_config={
                "equations": ["dv/dt = rise * gain * scale"],
                "threshold": "v >= 1",
                "reset": "v = 0",
                "params": {"scale": 1.0},
                "dt": 1.0,
                "duration": 16.0,
            },
            param_x="rise",
            x_min=0.25,
            x_max=0.5,
            x_steps=2,
            param_y="gain",
            y_min=0.5,
            y_max=1.0,
            y_steps=2,
        )
        assert result["failed_points"] == 0
        assert result["total_points"] == 4
        assert result["failure_rate"] == 0.0
        assert result["rates"] == [[125.0, 250.0], [250.0, 500.0]]

    def test_heatmap_2d_fails_closed_with_diagnostics(self) -> None:
        """One pair of values divides by zero, and the grid names that point and the reason."""
        with pytest.raises(HeatmapRefused) as exc_info:
            heatmap_2d(
                simulate,
                base_config={"equations": ["dv/dt = 1 / (40 - ix * iy)"], "duration": 1.0},
                param_x="ix",
                x_min=1.0,
                x_max=2.0,
                x_steps=2,
                param_y="iy",
                y_min=10.0,
                y_max=20.0,
                y_steps=2,
            )

        err = exc_info.value
        assert "Heatmap sweep failed for 1/4 points" in str(err)
        diagnostics = err.to_public_detail()
        assert diagnostics["failed_points"] == 1
        assert diagnostics["total_points"] == 4
        assert diagnostics["failure_rate"] == pytest.approx(0.25)
        assert diagnostics["failures"] == [
            {
                "grid_index": [1, 1],
                "param_x_value": 2.0,
                "param_y_value": 20.0,
                "reason": "the equation divides by zero",
            }
        ]

    def test_heatmap_checks_numeric_grid_before_using_the_simulator(self) -> None:
        """An empty axis is refused as such, although no point of it could be simulated."""
        with pytest.raises(HeatmapRefused, match="at least one point"):
            heatmap_2d(simulate, {}, "a", 0.0, 1.0, 0, "b", 0.0, 1.0, 2)
        with pytest.raises(TypeError, match="equations"):
            heatmap_2d(simulate, {}, "a", 0.0, 1.0, 2, "b", 0.0, 1.0, 2)

    @pytest.mark.parametrize(("drive", "measure"), [(0.5, "change"), (0.0, "ratio")])
    def test_invalid_rates_abort_heatmap_without_a_result(self, drive: float, measure: str) -> None:
        """A change of a rate can be negative and a ratio undefined; neither is a rate."""

        def compared(**config: Any) -> dict[str, Any]:
            """Compare a real run with a run at twice its drive."""
            slow, fast = (
                np.float64(simulate(**config, current=level)["stats"]["rate_hz"])
                for level in (drive, 2.0 * drive)
            )
            with np.errstate(invalid="ignore"):
                return {"stats": {"rate_hz": slow - fast if measure == "change" else slow / fast}}

        config = {
            "equations": ["dv/dt = a * b * I"],
            "threshold": "v >= 1",
            "reset": "v = 0",
            "dt": 1.0,
            "duration": 16.0,
        }
        with pytest.raises(RuntimeError, match="invalid firing rate"):
            heatmap_2d(compared, config, "a", 0.5, 1.0, 2, "b", 0.5, 1.0, 2)

    def test_stats_have_isi_histogram(self) -> None:
        """Simulation statistics include an ISI histogram with counts."""
        r = simulate(
            equations=["dv/dt = -(v - E_L) / tau_m + I / C"],
            threshold="v > -50",
            reset="v = -65",
            params={"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
            init={"v": -65.0},
            dt=0.1,
            duration=200.0,
            current=30.0,
        )
        assert r["spike_count"] >= 3
        assert sum(r["stats"]["isi_histogram"]["counts"]) == r["spike_count"] - 1
