# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio simulation simulate edge cases

"""Focused suite: TestSimulateEdgeCases from former test_studio_simulation.py."""

from __future__ import annotations

import pytest
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.simulation import (
    MAX_PLOT_POINTS,
    MAX_STEPS,
    simulate,
)
from sc_neurocore.studio.templates import (
    TEMPLATES,
)


class TestSimulateEdgeCases:
    """Limits and refusals of the Studio equation simulator."""

    @pytest.mark.parametrize("protocol", ["triangle", "step "])
    def test_unknown_protocol_is_refused_before_recording_a_trace(self, protocol: str) -> None:
        """Refuse invalid waveform names even when constant drive would produce valid numbers."""
        with pytest.raises(ModelInputError) as rejection:
            simulate(["dv/dt = I"], dt=1.0, duration=4.0, current=2.0, protocol=protocol)
        assert (rejection.value.model, rejection.value.field) == ("ode", "protocol")
        assert repr(protocol) in rejection.value.reason

    def test_direct_equation_bias_requires_a_sine_protocol(self) -> None:
        """Report the unsupported bias on the same input field as a catalogue run."""
        with pytest.raises(ModelInputError) as rejection:
            simulate(["dv/dt = I"], dt=1.0, duration=4.0, protocol="pulse", bias=2.0)
        assert (rejection.value.model, rejection.value.field) == ("ode", "bias")
        assert rejection.value.reason == "a bias applies to the sine protocol only, not 'pulse'"

    def test_max_steps_cap(self) -> None:
        """An oversized run is capped at ``MAX_STEPS``."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=0.001,
            duration=1_000_000.0,
            current=0.0,
        )
        assert result["n_steps"] == MAX_STEPS

    def test_capped_equation_run_survives_a_step_quotient_overflow(self) -> None:
        """Integrate exactly the bounded prefix even when requested steps overflow float64."""
        dt = 1e-200
        result = simulate(["dv/dt = I"], dt=dt, duration=1e200, current=1.0, max_steps=3)
        expected = [dt, dt + dt, dt + dt + dt]
        assert result["n_steps"] == 3
        assert result["raw"]["states"]["v"] == expected
        assert result["final_state"] == {"v": expected[-1]}

    @pytest.mark.parametrize(
        ("duration", "dt"),
        [(float("inf"), 0.1), (1.0, float("inf")), (1.0, 0.0)],
    )
    def test_invalid_timebase_is_not_hidden_by_a_step_cap(self, duration: float, dt: float) -> None:
        """Reject non-finite or nonpositive clocks before applying a valid cap."""
        with pytest.raises(ValueError, match="duration and dt must be finite and dt positive"):
            simulate(["dv/dt = 0"], duration=duration, dt=dt, max_steps=3)

    def test_downsampling_large_trace(self) -> None:
        """A long trace is downsampled to at most ``MAX_PLOT_POINTS``."""
        n_steps = MAX_PLOT_POINTS * 3
        dt = 0.1
        duration = n_steps * dt
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=dt,
            duration=duration,
            current=0.0,
        )
        assert len(result["time"]) <= MAX_PLOT_POINTS

    def test_nonfinite_initial_state_never_enters_equation_integration(self) -> None:
        """Refuse an invalid initial state before an equation can replace it."""
        with pytest.raises(ModelSimulationFailure) as failure:
            simulate(["dv/dt = 1.0"], init={"v": float("inf")}, duration=1.0)
        assert failure.value.to_public_detail() == {
            "error": "model_simulation_failed",
            "model": "ode",
            "backend": "python",
            "step": 0,
            "time_ms": 0.0,
            "diagnostic": "state 'v' became non-finite (inf)",
        }

    def test_invalid_duration_raises(self) -> None:
        """A duration with no complete step is refused."""
        with pytest.raises(ValueError, match="< 1 step"):
            simulate(
                equations=["dv/dt = I"],
                init={"v": 0.0},
                dt=1.0,
                duration=0.0,
                current=0.0,
            )

    def test_bad_equation_raises(self) -> None:
        """An equation that is not ``d<var>/dt = <expr>`` is refused."""
        with pytest.raises(ValueError):
            simulate(
                equations=["v = I"],
                init={"v": 0.0},
                dt=0.1,
                duration=10.0,
                current=0.0,
            )

    def test_multi_variable_states(self) -> None:
        """The Izhikevich template reports both state traces, of equal length."""
        t = TEMPLATES["izhikevich"]
        result = simulate(
            equations=t["equations"],
            threshold=t["threshold"],
            reset=t["reset"],
            params=t["params"],
            init=t["init"],
            dt=t["dt"],
            duration=t["duration"],
            current=t["current"],
        )
        assert "v" in result["states"]
        assert "u" in result["states"]
        assert len(result["states"]["v"]) == len(result["states"]["u"])
