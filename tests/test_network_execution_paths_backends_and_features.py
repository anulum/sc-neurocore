# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Backends of a network and the features that only Python has

"""Network backends and features: Rust, MPI guards, FIM feedback, plasticity, the Torch bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.network import (
    Network,
    PoissonInput,
    Population,
    Projection,
    SpikeMonitor,
    StateMonitor,
    StepCurrent,
)
from tests.engine_requirement import require_engine
from tests.network_loop_choice import loop_of_a_run

# Its whole state is v, so the engine can run it.
MODEL = "SCLapicqueLIFNeuron"
#: Fires a neuron at rest in every step: the exact flow lifts v by 30 * (1 - exp(-1/20)) = 1.46.
FIRES = 30.0


def _pair(plasticity: str | None = None) -> tuple[Population, Population, Projection]:
    """Return two populations of three neurons and the full projection between them.

    Parameters
    ----------
    plasticity : str | None, default=None
        Learning rule of the projection.

    Returns
    -------
    tuple[Population, Population, Projection]
        Source, target and projection.
    """
    source, target = Population(MODEL, 3), Population(MODEL, 3)
    projection = Projection(source, target, FIRES, topology="all_to_all", plasticity=plasticity)
    return source, target, projection


@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_rust_backend_runs_populations_and_projection(backend: str) -> None:
    """Two silent populations with a projection stay at rest in the engine, and the steps count.

    Parameters
    ----------
    backend : str
        Backend of the run.
    """
    require_engine()
    source, target, projection = _pair()
    monitor = SpikeMonitor(target)
    network = Network(source, target, projection, monitor)
    assert loop_of_a_run(network, 10, backend=backend) == "native"
    assert (monitor.count, monitor.observed_steps) == (0, 10)
    assert source.voltages.tolist() == target.voltages.tolist() == [0.0] * 3


def test_stimuli_and_plasticity_run_in_python() -> None:
    """Embedded stimuli or a plastic projection keep the automatic choice from the engine."""
    require_engine()
    population = Population(MODEL, 2)
    monitor = SpikeMonitor(population)
    driven = Network(population, StepCurrent(onset=1, offset=3, amplitude=FIRES), monitor)
    assert loop_of_a_run(driven) == "python"
    assert monitor.spike_times.tolist() == [1, 1, 2, 2]
    assert loop_of_a_run(Network(*_pair(plasticity="stdp"))) == "python"


def test_mpi_backend_guards_each_unsupported_feature() -> None:
    """The MPI backend refuses each feature it does not implement, naming it."""
    pop = Population(MODEL, 2)
    with pytest.raises(NotImplementedError, match="spike_gating"):
        Network(pop).run(0.01, dt=0.001, backend="mpi", spike_gating=True)

    with pytest.raises(NotImplementedError, match="fim_lambda"):
        Network(pop, fim_lambda=1.0).run(0.01, dt=0.001, backend="mpi")

    with pytest.raises(NotImplementedError, match="embedded stimuli"):
        Network(pop, StepCurrent(onset=0, offset=5, amplitude=1.0)).run(
            0.01, dt=0.001, backend="mpi"
        )

    with pytest.raises(NotImplementedError, match="state monitors"):
        Network(pop, StateMonitor(pop, ["v"])).run(0.01, dt=0.001, backend="mpi")

    with pytest.raises(NotImplementedError, match="synaptic plasticity"):
        Network(*_pair(plasticity="stdp")).run(0.01, dt=0.001, backend="mpi")


@pytest.mark.parametrize(
    ("fim_lambda", "weights"),
    [(0.3, (30.0 - 0.2 / 3, 30.0 + 0.1 / 3)), (150.0, (0.0, 30.0 + 50.0 / 3))],
)
def test_fim_feedback_pulls_the_weights_towards_the_mean_activity(
    fim_lambda: float, weights: tuple[float, float]
) -> None:
    """One of three sources fires: its activity is 2/3 above the mean, that of the others 1/3 below.

    Each weight loses ``lambda * (activity - mean) / 3`` and stops at zero.

    Parameters
    ----------
    fim_lambda : float
        Strength of the feedback.
    weights : tuple[float, float]
        Weight of the synapses of the firing neuron and of those of the others after one step.
    """
    source, target, projection = _pair()
    # At 1 kHz and 1 ms the only source fires in every step.
    stimulus = PoissonInput(n=1, rate_hz=1000.0, weight=FIRES)
    monitor = SpikeMonitor(source)
    network = Network(source, target, projection, stimulus, monitor, fim_lambda=fim_lambda)
    network.run(0.001, dt=0.001, backend="python")
    assert monitor.spike_trains.keys() == {0}
    fired, silent = weights
    np.testing.assert_allclose(projection.data, [fired] * 3 + [silent] * 6, rtol=1e-12, atol=0.0)


def test_fim_feedback_leaves_the_weights_of_a_uniform_source() -> None:
    """Where all sources do the same, no weight moves: neither at rest nor when all fire."""
    source, target, projection = _pair()
    stimulus = StepCurrent(onset=1, offset=2, amplitude=FIRES)
    monitor = SpikeMonitor(source)
    network = Network(source, target, projection, stimulus, monitor, fim_lambda=2.0)
    network.run(0.003, dt=0.001, backend="python")
    assert monitor.count == 3
    assert projection.data.tolist() == [FIRES] * 9


def test_a_plastic_projection_learns_in_the_python_loop() -> None:
    """The source fires in steps 0 and 1 and the target in step 1.

    In step 1 the trace of the source is ``1 + exp(-1/20)`` and that of the target 1, so each weight
    gains ``0.01 * (1 + exp(-1/20))`` and loses ``0.012``.
    """
    source, target, projection = _pair(plasticity="stdp")
    monitor = SpikeMonitor(target)
    stimulus = StepCurrent(onset=0, offset=2, amplitude=FIRES)
    Network(source, target, projection, stimulus, monitor).run(0.002, dt=0.001, backend="python")
    assert monitor.spike_times.tolist() == [1, 1, 1]
    learned = FIRES + 0.01 * (1.0 + math.exp(-1.0 / 20.0)) - 0.012
    np.testing.assert_allclose(projection.data, [learned] * 9, rtol=1e-12)


def test_to_torch_rejects_stimuli_and_builds_bridge() -> None:
    """The Torch bridge refuses stimuli and the 1907 Lapicque profile, and runs the SC LIF.

    Without a surrogate named by the caller it takes the package's own, so a gradient reaches the
    input.
    """
    torch = pytest.importorskip("torch")
    pop = Population(MODEL, 2)
    with pytest.raises(NotImplementedError, match="does not support embedded stimuli"):
        Network(pop, StepCurrent(onset=0, offset=5, amplitude=1.0)).to_torch()

    bridge = Network(*_pair()).to_torch()
    current = torch.full((3, 1, 3), FIRES, dtype=torch.float64, requires_grad=True)
    counts = bridge(current)
    # The input drives the source, whose spikes of steps 0 and 1 reach the target in steps 1 and 2.
    assert counts.tolist() == [[2.0, 2.0, 2.0]]
    counts.sum().backward()
    assert bool((current.grad != 0.0).any())

    # The 1907 source profile latches one event; the bridge refuses it.
    with pytest.raises(NotImplementedError, match="lapicque_1907"):
        Network(Population("LapicqueNeuron", 2)).to_torch()


def test_a_stimulus_without_a_target_drives_the_first_population() -> None:
    """Of two populations only the first one receives the current."""
    first, second = Population(MODEL, 2), Population(MODEL, 2)
    stimulus = StepCurrent(onset=0, offset=5, amplitude=1.0)
    assert stimulus.target is None
    Network(first, second, stimulus).run(0.003, dt=0.001, backend="python")
    # Three steps of the exact flow towards the current: 1 - exp(-3/20).
    np.testing.assert_allclose(first.voltages, [1.0 - math.exp(-3.0 / 20.0)] * 2, rtol=1e-12)
    assert second.voltages.tolist() == [0.0, 0.0]
