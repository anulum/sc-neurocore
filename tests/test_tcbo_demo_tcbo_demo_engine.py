# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Engine of the TCBO demonstration

"""The engine advances a scenario, samples its phases and reports each step."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from sc_neurocore.experiments import tcbo_demo_engine
from sc_neurocore.experiments.tcbo_demo_engine import (
    SCENARIOS,
    ScenarioName,
    SyntheticEEGGenerator,
    TCBODemoEngine,
    h1_proxy,
    order_parameter,
)


def test_a_new_engine_waits() -> None:
    """Nothing runs, and a step or an unknown name is refused."""
    engine = TCBODemoEngine()
    assert engine.get_state() == {
        "running": False,
        "scenario": None,
        "step": 0,
        "p_h1": 0.0,
        "kappa": 1.0,
        "R_global": round(engine.gen.get_order_parameter(), 4),
        "gate_open": False,
    }
    with pytest.raises(RuntimeError, match="^No scenario running$"):
        engine.step()
    with pytest.raises(ValueError, match="^Unknown scenario: rest. Available: .'healthy_awake'"):
        engine.start_scenario("rest")
    assert not engine.is_running


def test_the_descriptions_belong_to_the_parameters() -> None:
    """Every scenario is described by its own name, text and duration."""
    described = TCBODemoEngine().get_scenarios()
    assert list(described) == [name.value for name in ScenarioName]
    for name, cfg in SCENARIOS.items():
        assert described[name.value] == {
            "name": name.value,
            "description": cfg.description,
            "duration_s": cfg.duration_s,
        }


def test_the_proxy_belongs_to_the_last_five_seconds() -> None:
    """Follow the scenario with an own set of oscillators and the same seed."""
    engine = TCBODemoEngine(dt=0.005, seed=4)
    info = engine.start_scenario("healthy_awake")
    assert info == {"scenario": "healthy_awake", "max_steps": 2000, "dt": 0.005}

    twin = SyntheticEEGGenerator(dt=0.005, seed=4)
    twin.reset(seed=4)
    twin.set_coupling_scale(2.5)
    twin.noise_amplitude = 0.2
    phases = list(twin.run(2000))
    assert engine.p_h1 == pytest.approx(h1_proxy(np.array(phases[1::2][-500:])))

    for number in range(1, 8):
        snapshot = engine.step()
        phases.append(twin.step())
        sampled = np.array(phases[1::2][-500:])
        assert snapshot.phases == pytest.approx(phases[-1].tolist())
        assert snapshot.p_h1 == pytest.approx(h1_proxy(sampled))
        assert snapshot.R_global == pytest.approx(order_parameter(phases[-1]))
        assert snapshot.step == number
        assert snapshot.time_s == pytest.approx(number * 0.005)
        assert (snapshot.gate_open, snapshot.is_conscious) == (True, True)
        assert (snapshot.kappa, snapshot.has_tcbo) == (2.5, False)


@pytest.mark.parametrize(
    ("dt", "every", "samples"), [(0.004, 2, 625), (0.006, 2, 417), (0.02, 1, 250)]
)
def test_the_window_has_five_seconds_for_other_steps(dt: float, every: int, samples: int) -> None:
    """The distance of the samples is a whole number of steps, whatever 0.01 s holds of them."""
    engine = TCBODemoEngine(N=4, dt=dt, seed=4)
    engine.start_scenario("anesthesia")
    cfg = SCENARIOS[ScenarioName.ANESTHESIA]
    twin = SyntheticEEGGenerator(N=4, dt=dt, seed=4)
    twin.reset(seed=4)
    twin.set_coupling_scale(cfg.K_scale)
    twin.noise_amplitude = cfg.noise_amplitude
    assert cfg.phase_scramble
    twin.scramble_phases()
    phases = np.array(twin.run(round(10.0 / dt)))[every - 1 :: every]
    assert samples * every * dt == pytest.approx(5.0, abs=0.01)
    assert engine.p_h1 == pytest.approx(h1_proxy(phases[-samples:]))
    assert engine.p_h1 != pytest.approx(h1_proxy(phases[-500:]))


def test_the_course_ends_and_is_kept() -> None:
    """The last step stops the engine; the history has rounded numbers."""
    engine = TCBODemoEngine(dt=0.01)
    course = engine.run_scenario("anesthesia", duration_s=0.25, subsample=10)
    assert [snapshot.step for snapshot in course] == [1, 11, 21]
    assert not engine.is_running
    with pytest.raises(RuntimeError, match="^No scenario running$"):
        engine.step()
    history = engine.get_history(5)
    assert [entry["step"] for entry in history] == [21, 22, 23, 24, 25]
    assert history[0] == course[2].to_dict()
    assert history[0]["phases"] == [round(phase, 4) for phase in course[2].phases]
    assert (history[0]["p_h1"], history[0]["time_s"]) == (round(course[2].p_h1, 4), 0.21)
    assert engine.get_state()["scenario"] == "anesthesia"


def test_a_scenario_begins_anew_each_time() -> None:
    """The same seed gives the same course, also after another scenario."""
    engine = TCBODemoEngine(dt=0.01, seed=9)
    first = engine.run_scenario("recovery", duration_s=0.5, subsample=1)
    engine.run_scenario("sleep_onset", duration_s=0.5)
    assert engine.run_scenario("recovery", duration_s=0.5, subsample=1) == first
    engine.reset()
    assert (engine.p_h1, engine.kappa, engine.get_history()) == (0.0, 1.0, [])
    assert engine.get_state()["scenario"] is None


def test_the_logger_of_the_module_can_still_be_imported() -> None:
    """The module has written nothing to it."""
    with pytest.warns(DeprecationWarning, match="The module never logs anything"):
        assert tcbo_demo_engine.logger is logging.getLogger(tcbo_demo_engine.__name__)
