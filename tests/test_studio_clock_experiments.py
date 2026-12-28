# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio experiment clocks and sampled drives

"""Verify complete decimal intervals and randomness across Studio run consumers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sc_neurocore.neurons.models.poisson import PoissonNeuron
from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    resolve_model_experiment,
    resolve_ode_experiment,
    run_experiment,
    run_model_analysis_sample,
)
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.replay_pack import ReplayRejected, build_replay_pack, verify_replay_pack
from sc_neurocore.studio.simulation import current_trace, fi_curve, simulate


def test_analysis_advances_one_seeded_poisson_trial_per_complete_interval() -> None:
    """A sweep point must advance the reference generator through the final bin."""
    request = {
        "name": "PoissonNeuron",
        "dt": 0.1,
        "duration": 0.3,
        "current": 5000.0,
        "seed": 27,
    }
    sample = run_model_analysis_sample(request)
    reference = PoissonNeuron(dt_ms=0.1, seed=27)
    expected_states = []
    spikes = []
    for index in range(3):
        if reference.step(5000.0):
            spikes.append(index)
        expected_states.append(reference.rng_state)
    assert sample["raw"]["drive"] == [5000.0] * 3
    assert sample["raw"]["states"]["rng_state"] == expected_states
    assert sample["raw"]["spike_indices"] == spikes
    assert sample["raw"] == run_experiment(resolve_model_experiment(request))["raw"]


def test_replay_refuses_a_seed_wider_than_the_poisson_register() -> None:
    """A 17-bit request cannot silently alias a valid generator state."""
    with pytest.raises(ExperimentRejected) as error:
        resolve_model_experiment({"name": "PoissonNeuron", "seed": 65536})
    assert error.value.field == "seed"
    assert error.value.reason == "PoissonNeuron accepts a seed in [0, 65535]; received 65536"


def test_entropy_backed_model_needs_a_seed_for_replay() -> None:
    """An unseeded stochastic LIF cannot promise an identical second run."""
    with pytest.raises(ExperimentRejected) as error:
        resolve_model_experiment({"name": "StochasticLIFNeuron"})
    assert error.value.field == "seed"
    assert "draws independent entropy" in error.value.reason
    assert "trial=fresh" in error.value.reason


def test_initial_state_alone_does_not_define_an_equation_run() -> None:
    """Held state must not be mistaken for an integrable model."""
    with pytest.raises(ExperimentRejected) as error:
        resolve_ode_experiment({"equations": [], "init": {"v": -65.0}})
    assert error.value.field == "equations"
    assert error.value.reason == "at least one equation is required"


def test_pulse_train_clips_last_pulse_and_resets_on_final_sample() -> None:
    """A 21-bin run receives two full pulses and the first bin of a third."""
    spec = resolve_ode_experiment(
        {
            "equations": ["dv/dt = I"],
            "threshold": "v > 0.45",
            "reset": "v = 0;",
            "protocol": "pulse",
            "current": 1.0,
            "dt": 0.1,
            "duration": 2.1,
        }
    )
    raw = run_experiment(spec)["raw"]
    assert raw["drive"] == ([1.0, 1.0] + [0.0] * 8) * 2 + [1.0]
    assert raw["spike_indices"] == [20]
    assert raw["spike_times_ms"] == pytest.approx([2.1])
    assert raw["states"]["v"][-2:] == pytest.approx([0.4, 0.0])


def test_an_unknown_protocol_is_refused_by_the_trace_builder_and_by_the_experiment() -> None:
    """Neither the trace builder nor the experiment contract admits an unknown drive."""
    with pytest.raises(ModelInputError, match="unsupported protocol 'triangle'"):
        current_trace("triangle", 2.5, 3)
    with pytest.raises(ExperimentRejected) as error:
        resolve_ode_experiment({"equations": ["dv/dt = I"], "protocol": "triangle"})
    assert error.value.field == "protocol"
    assert "triangle" in error.value.reason


def test_invalid_initial_voltage_fails_before_the_first_bin() -> None:
    """Preserve the state name and time of an invalid pre-step observation."""
    with pytest.raises(ModelSimulationFailure) as error:
        simulate(["dv/dt = I"], init={"v": float("nan")}, duration=0.3, dt=0.1)
    assert error.value.model == "ode"
    assert error.value.step == 0
    assert error.value.time_ms == 0.0
    assert error.value.diagnostic == "state 'v' became non-finite (nan)"


def test_firing_rate_sweep_counts_the_last_decimal_interval() -> None:
    """Unit current crosses threshold only in the third and final bin."""
    sweep = fi_curve(
        ["dv/dt = I"],
        threshold="v > 0.25",
        reset="v = 0",
        dt=0.1,
        duration=0.3,
        i_min=0.0,
        i_max=3.0,
        i_steps=4,
    )
    assert sweep["currents"] == [0.0, 1.0, 2.0, 3.0]
    # The three updates produce zero, one, one and three spikes in 0.3 ms.
    assert sweep["rates"] == pytest.approx([0.0, 1000 / 0.3, 1000 / 0.3, 10000.0], rel=1e-12)


@pytest.mark.parametrize("encoded", ["true", "false", "-1", "0", "1.5", "4.5", "1e400", "null"])
def test_invalid_step_budget_is_never_a_job_recommendation(encoded: str) -> None:
    """Reject an invalid caller budget even when all four steps would fit."""
    limit = json.loads(encoded)
    with pytest.raises(ExperimentRejected) as model:
        resolve_model_experiment(
            {"name": "AdExNeuron", "duration": 0.4, "dt": 0.1}, max_steps=limit
        )
    with pytest.raises(ExperimentRejected) as ode:
        resolve_ode_experiment(
            {"equations": ["dv/dt = I"], "duration": 0.4, "dt": 0.1}, max_steps=limit
        )
    for refusal in (model.value, ode.value):
        assert refusal.field == "max_steps"
        assert refusal.execution_mode == "refused"
        assert refusal.to_public_detail()["recommended_route"] is None


@pytest.mark.parametrize("encoded", ["true", "-1", "0", "1.5", "4.5", "NaN", "null"])
def test_direct_runs_reject_invalid_step_budgets_before_sampling(encoded: str) -> None:
    """Report the caller's field before a backend can emit a partial trace."""
    limit = json.loads(encoded)
    with pytest.raises(ModelInputError) as model:
        simulate_model("AdExNeuron", duration=0.4, dt=0.1, max_steps=limit)
    assert model.value.field == "max_steps"
    with pytest.raises(ValueError, match="max_steps"):
        simulate(["dv/dt = I"], duration=0.4, dt=0.1, max_steps=limit)


def test_exact_step_budget_preserves_the_last_sample_and_replay_admission() -> None:
    """Keep integral budgets JSON compatible and distinguish a genuine capacity refusal."""
    request = {"name": "AdExNeuron", "duration": 0.4, "dt": 0.1}
    four = json.loads("4", parse_int=np.int64)
    pack = build_replay_pack(request, max_steps=four)
    spec = verify_replay_pack(pack, max_steps=4).spec
    assert spec.n_steps == 4
    assert spec.run_kwargs["max_steps"] == 4
    assert len(run_experiment(spec)["raw"]["drive"]) == 4
    with pytest.raises(ReplayRejected) as invalid:
        verify_replay_pack(pack, max_steps=0)
    assert invalid.value.differences == ("max_steps",)
    with pytest.raises(ExperimentRejected) as oversized:
        resolve_model_experiment(request, max_steps=3)
    assert oversized.value.field == "duration"
    assert oversized.value.execution_mode == "job_required"


def test_equation_budget_preserves_the_full_decimal_interval() -> None:
    """Keep the last state sample when the caller permits exactly four updates."""
    request = {"equations": ["dv/dt = I"], "duration": 0.4, "dt": 0.1, "current": 1.0}
    four = json.loads("4", parse_int=np.int64)
    spec = resolve_ode_experiment(request, max_steps=four)
    assert spec.run_kwargs["max_steps"] == 4
    assert run_experiment(spec)["raw"]["states"]["v"] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ExperimentRejected) as oversized:
        resolve_ode_experiment(request, max_steps=3)
    assert oversized.value.field == "duration"
    assert oversized.value.execution_mode == "job_required"
