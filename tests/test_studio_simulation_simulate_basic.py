# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio equation simulation contracts

"""Focused suite: TestSimulateBasic from former test_studio_simulation.py."""

from __future__ import annotations

import pytest

from sc_neurocore.neurons.seed_domain import DEFAULT_LFSR16_SEED
from sc_neurocore.studio.model_simulate import simulate_model
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack
from sc_neurocore.studio.simulation import fi_curve, simulate
from sc_neurocore.studio.templates import TEMPLATES


class TestSimulateBasic:
    """Basic results of the Studio equation simulator."""

    def test_fi_curve_measures_the_expected_event_rates(self) -> None:
        """Three actual runs produce silence, four events, and eight events respectively."""
        result = fi_curve(
            equations=["dv/dt = I"],
            threshold="v >= 1",
            reset="v = 0",
            init={"v": 0.0},
            dt=0.5,
            duration=4.0,
            i_min=0.0,
            i_max=2.0,
            i_steps=3,
        )
        assert result["currents"] == [0.0, 1.0, 2.0]
        assert result["rates"] == [0.0, 1000.0, 2000.0]

    def test_pulse_protocol_records_the_drive_and_integrates_every_bin(self) -> None:
        """A five-pulse run records its exact drive and the integrated state."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=1.0,
            duration=120.0,
            current=2.0,
            protocol="pulse",
        )
        assert result["raw"]["drive"] == ([2.0] * 4 + [0.0] * 20) * 5
        assert result["final_state"]["v"] == 40.0

    @pytest.mark.parametrize(
        ("steps", "expected"),
        [
            (21, ([2.0] * 2 + [0.0] * 8) * 2 + [2.0]),
            (51, ([2.0] * 2 + [0.0] * 8) * 5 + [0.0]),
            (54, ([2.0] * 2 + [0.0] * 8) * 5 + [0.0] * 4),
            (101, ([2.0] * 4 + [0.0] * 16) * 5 + [0.0]),
        ],
        ids=["clipped", "one-extra-bin", "four-extra-bins", "long-period"],
    )
    def test_pulse_train_leaves_remaining_bins_idle(
        self, steps: int, expected: list[float]
    ) -> None:
        """Drive equations and a catalogue model with the same bounded pulse train."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=1.0,
            duration=float(steps),
            current=2.0,
            protocol="pulse",
        )
        assert result["raw"]["drive"] == expected
        assert result["final_state"]["v"] == sum(expected)
        trace = simulate_model(
            "GatedLIFNeuron",
            dt=1.0,
            duration=float(steps),
            current=2.0,
            protocol="pulse",
            use_fast_path=False,
        )
        assert trace["raw"]["drive"] == expected
        pack = build_replay_pack(
            {
                "equations": ["dv/dt = I"],
                "init": {"v": 0.0},
                "dt": 1.0,
                "duration": steps,
                "current": 2.0,
                "protocol": "pulse",
            }
        )
        assert replay_pack(pack)["verdict"] == "match"

    def test_lif_produces_spikes(self) -> None:
        """The LIF template spikes, and the spike list has one entry per counted spike."""
        t = TEMPLATES["lif"]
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
        assert result["spike_count"] > 0
        assert len(result["spikes"]) == result["spike_count"]

    def test_result_has_required_keys(self) -> None:
        """A result carries time, states, spikes, spike count, dt and step count."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=0.1,
            duration=10.0,
            current=1.0,
        )
        for key in ("time", "states", "spikes", "spike_count", "dt", "n_steps"):
            assert key in result

    def test_time_length_matches_states(self) -> None:
        """Every state trace has one sample per time point."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=0.1,
            duration=10.0,
            current=1.0,
        )
        n = len(result["time"])
        assert n == len(result["states"]["v"])

    def test_zero_current_no_spikes_lif(self) -> None:
        """The LIF template does not spike without input current."""
        t = TEMPLATES["lif"]
        result = simulate(
            equations=t["equations"],
            threshold=t["threshold"],
            reset=t["reset"],
            params=t["params"],
            init=t["init"],
            dt=t["dt"],
            duration=50.0,
            current=0.0,
        )
        assert result["spike_count"] == 0

    def test_n_steps_matches_duration(self) -> None:
        """A 10 ms run at dt 0.5 ms takes 20 steps."""
        result = simulate(
            equations=["dv/dt = I"],
            init={"v": 0.0},
            dt=0.5,
            duration=10.0,
            current=0.0,
        )
        assert result["n_steps"] == 20

    def test_default_seed_replays_complete_stochastic_state_and_events(self) -> None:
        """Omitted and published default keys replay; distinct counter keys do not."""
        runs = [
            simulate(
                equations=["dv/dt = rand() + I", "dw/dt = v - w"],
                threshold="v > 2.5",
                reset="v = 0",
                init={"v": 0.75, "w": -0.25},
                dt=0.125,
                duration=8.0,
                current=0.5,
                seed=seed,
            )
            for seed in (None, DEFAULT_LFSR16_SEED, 44257, 1, 0)
        ]
        assert runs[0] == runs[1] == runs[2]
        assert runs[0]["spike_count"] > 0
        assert runs[0]["raw"] != runs[3]["raw"]
        assert runs[0]["raw"] != runs[4]["raw"]
