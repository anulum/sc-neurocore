# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Advanced plasticity: BPTT, eligibility traces, reward learning, meta-learning, STP

"""Advanced plasticity rules beyond STDP.

Provides BPTT with surrogate gradients, three-factor eligibility traces,
reward-modulated learning, first-order meta-learning, homeostatic scaling,
Tsodyks-Markram STP, and structural plasticity (synapse grow/prune).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import math
from typing import Any, NamedTuple

import numpy as np

from sc_neurocore.neurons.models.lapicque import LapicqueNeuron
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron
from sc_neurocore.utils.deprecation import deprecated

# --- Surrogate gradient for BPTT ---

SURROGATE_BETA = 25.0  # steepness of fast-sigmoid surrogate

# --- Reward learning ---

REWARD_TRACE_STEPS = 20.0  # decay of the spike traces
REWARD_LEARNING_RATE = 0.01  # weight change per unit of reward and eligibility


def _require_finite_real(value: float, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _require_positive_real(value: float, name: str) -> float:
    result = _require_finite_real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _require_non_negative_real(value: float, name: str) -> float:
    result = _require_finite_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _require_1d_finite(
    values: np.ndarray[Any, Any],
    name: str,
    *,
    non_empty: bool = False,
) -> np.ndarray[Any, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if non_empty and arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _resolve_rng(
    rng: np.random.Generator | int | None,
) -> np.random.Generator | None:
    if rng is None:
        return None
    if isinstance(rng, np.random.Generator):
        return rng
    if type(rng) is int:
        return np.random.default_rng(rng)
    raise TypeError("rng must be None, an int seed, or a numpy.random.Generator")


class _Membranes(NamedTuple):
    """The linear membranes of a population: ``v_new = rest + keep (v - rest) + gain I``."""

    rest: np.ndarray[Any, Any]
    keep: np.ndarray[Any, Any]
    gain: np.ndarray[Any, Any]
    threshold: np.ndarray[Any, Any]


class _Window(NamedTuple):
    """What the backward pass needs from a window; one row per step."""

    spikes: np.ndarray[Any, Any]
    voltages: np.ndarray[Any, Any]  # those that decide about a spike, so before the reset
    active: np.ndarray[Any, Any]  # 0 while a neuron is refractory
    driving: np.ndarray[Any, Any]
    last_source_spikes: np.ndarray[Any, Any]


def _membranes(population: Any) -> _Membranes:
    """Read the membrane equation of every neuron, or refuse a model without a linear one."""
    rows = []
    for neuron in population.neurons:
        if type(neuron) is StochasticLIFNeuron:
            keep, gain = 1.0 - neuron.dt / neuron.tau_mem, neuron.resistance * neuron.dt
        elif isinstance(neuron, LapicqueNeuron) and neuron.profile == "sc_lif":
            keep = math.exp(-neuron.dt / neuron.tau)
            gain = neuron.resistance * (1.0 - keep)
        else:
            raise NotImplementedError(
                "array-based BPTT learners know the membrane of StochasticLIFNeuron and "
                f"SCLapicqueLIFNeuron only, not of {type(neuron).__name__}"
            )
        rows.append((neuron.v_rest, keep, gain, neuron.v_threshold))
    return _Membranes(*np.array(rows, dtype=np.float64).reshape(-1, 4).T)


def _direct_readout_projection(network: Any) -> Any:
    """Return the projection supported by the array-based learners.

    These lightweight learners operate on one directly connected input/output
    pair. Reject hidden, recurrent, and delayed graphs instead of silently
    computing a gradient for the wrong population or timestep.
    """
    if len(network.populations) != 2 or len(network.projections) != 1:
        raise NotImplementedError(
            "array-based BPTT learners require exactly two populations and one projection"
        )
    projection = network.projections[0]
    if (
        projection.source is not network.populations[0]
        or projection.target is not network.populations[1]
    ):
        raise NotImplementedError(
            "array-based BPTT learners require a direct input-to-output projection"
        )
    if getattr(projection, "_delay_mode", "none") != "none":
        raise NotImplementedError("array-based BPTT learners do not support delayed projections")
    return projection


def _validate_training_arrays(
    network: Any,
    inputs: np.ndarray[Any, Any],
    targets: np.ndarray[Any, Any],
) -> Any:
    """Validate a training batch and return its direct readout projection."""
    projection = _direct_readout_projection(network)
    if inputs.ndim != 2 or targets.ndim != 2:
        raise ValueError("inputs and targets must both be two-dimensional")
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("inputs and targets must contain the same number of timesteps")
    if inputs.shape[1] != projection.source.n:
        raise ValueError("input width must equal the input population size")
    if targets.shape[1] != projection.target.n:
        raise ValueError("target width must equal the output population size")
    if inputs.shape[0] == 0:
        raise ValueError("training sequences must contain at least one timestep")
    return projection


def _reset_training_network(network: Any) -> None:
    """Reset neuron state before an independent training rollout."""
    for population in network.populations:
        population.reset_all()


def _forward_direct_window(
    projection: Any,
    membranes: _Membranes,
    inputs: np.ndarray[Any, Any],
    source_spikes: np.ndarray[Any, Any],
) -> _Window:
    """Run a window with the same one-timestep projection semantics as ``Network``."""
    source, target = projection.source, projection.target
    rows = []
    for currents in inputs:
        before = target.voltages.copy()
        active = [getattr(neuron, "refractory_counter", 0) == 0 for neuron in target.neurons]
        drive = projection.propagate(source_spikes)
        next_source_spikes = source.step_all(currents)
        fired = target.step_all(drive)
        # A neuron that fired shows its reset voltage; the noise of that step is not known.
        reached = membranes.rest + membranes.keep * (before - membranes.rest)
        reached = np.maximum(reached + membranes.gain * drive, membranes.threshold)
        voltages = np.where(fired > 0, reached, target.voltages)
        rows.append((fired, voltages, active, source_spikes))
        source_spikes = next_source_spikes
    spikes, voltages, active_steps, driving = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    return _Window(spikes, voltages, active_steps, driving, source_spikes)


def _direct_surrogate_gradient(
    projection: Any,
    membranes: _Membranes,
    window: _Window,
    targets: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Return the gradient of half the squared error, walked back through one window.

    A spike counts with the derivative of the fast sigmoid (Neftci et al. 2019). The voltage of a
    step passes to the next one with the leak of the membrane, except across a reset or a
    refractory step.
    """
    distance = np.abs(window.voltages - membranes.threshold)
    slope = SURROGATE_BETA / (1.0 + SURROGATE_BETA * distance) ** 2
    from_spikes = (window.spikes - targets) * slope
    to_drive = np.zeros_like(from_spikes)
    later = np.zeros(projection.target.n)
    for step in range(len(to_drive) - 1, -1, -1):
        here = from_spikes[step] + membranes.keep * later * (window.spikes[step] == 0)
        later = here * window.active[step]
        to_drive[step] = later * membranes.gain
    origin = np.repeat(np.arange(projection.source.n), np.diff(projection.indptr))
    gradient: np.ndarray[Any, Any] = np.zeros(projection.data.shape)
    for source_spikes, per_target in zip(window.driving, to_drive, strict=True):
        gradient += source_spikes[origin] * per_target[projection.indices]
    return gradient


class BPTTLearner:
    """Backpropagation through time for one projection between two populations.

    The gradient is that of half the squared difference between the output spikes and the targets,
    divided by the number of steps. A spike counts with the derivative of the fast sigmoid (Neftci
    et al. 2019). The output neurons have to be `StochasticLIFNeuron` or `SCLapicqueLIFNeuron`.

    Parameters
    ----------
    network : Any
        Network with an input population, an output population and one projection without delay.
    loss_fn : Callable[..., float]
        Loss that `train_step` reports, called with the output spikes and the targets. It does not
        change the gradient.
    lr : float, default=0.001
        Learning rate.
    """

    def __init__(self, network: Any, loss_fn: Callable[..., float], lr: float = 1e-3) -> None:
        self.network = network
        self.loss_fn = loss_fn
        self.lr = _require_non_negative_real(lr, "lr")

    def train_step(self, inputs: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
        """One BPTT step: forward pass, loss, backward with surrogate gradients.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            Shape (n_steps, n_input) input currents.
        targets : np.ndarray[Any, Any]
            Shape (n_steps, n_output) target spike trains.

        Returns
        -------
        float
            Scalar loss value.
        """
        projection = _validate_training_arrays(self.network, inputs, targets)
        membranes = _membranes(projection.target)
        _reset_training_network(self.network)
        silent = np.zeros(projection.source.n, dtype=np.int8)
        window = _forward_direct_window(projection, membranes, inputs, silent)
        gradient = _direct_surrogate_gradient(projection, membranes, window, targets)
        projection.data -= self.lr * gradient / len(inputs)
        return float(self.loss_fn(window.spikes, targets))


class TBPTTLearner:
    """Truncated backpropagation through time for long sequences (Williams and Peng 1990).

    The sequence is cut into windows of ``k`` steps. The gradient goes back to the start of its
    window and the weights change after every window; the neurons keep their state from one window
    to the next. The gradient and the neurons are those of `BPTTLearner`.

    Parameters
    ----------
    network : Any
        Network with an input population, an output population and one projection without delay.
    loss_fn : Callable[..., float]
        Loss that `train_step` reports, called with the output spikes and the targets of a window.
        It does not change the gradient.
    lr : float, default=0.001
        Learning rate.
    k : int, default=50
        Number of steps in a window.
    """

    def __init__(
        self, network: Any, loss_fn: Callable[..., float], lr: float = 1e-3, k: int = 50
    ) -> None:
        self.network = network
        self.loss_fn = loss_fn
        self.lr = _require_non_negative_real(lr, "lr")
        self.k = k

    def train_step(self, inputs: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
        """One TBPTT step over the full sequence, chunked into windows of k.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            Shape (n_steps, n_input).
        targets : np.ndarray[Any, Any]
            Shape (n_steps, n_output).

        Returns
        -------
        float
            Total loss summed across chunks.

        Raises
        ------
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is not positive.
        """
        projection = _validate_training_arrays(self.network, inputs, targets)
        if type(self.k) is not int:
            raise TypeError("k must be an integer")
        if self.k <= 0:
            raise ValueError("k must be positive")
        membranes = _membranes(projection.target)
        total_loss = 0.0
        _reset_training_network(self.network)
        source_spikes = np.zeros(projection.source.n, dtype=np.int8)
        for start in range(0, len(inputs), self.k):
            wanted = targets[start : start + self.k]
            window = _forward_direct_window(
                projection, membranes, inputs[start : start + self.k], source_spikes
            )
            source_spikes = window.last_source_spikes
            total_loss += float(self.loss_fn(window.spikes, wanted))
            gradient = _direct_surrogate_gradient(projection, membranes, window, wanted)
            projection.data -= self.lr * gradient / len(wanted)
        return total_loss


class EligibilityTrace:
    """Three-factor learning: a trace of coincident spikes times an error signal.

    The trace of a synapse grows by one when its two neurons fire in the same step and decays with
    ``tau_e``. E-prop (Bellec et al. 2020) uses another trace, made of the filtered presynaptic
    spikes and the pseudo-derivative of the postsynaptic voltage: see
    `sc_neurocore.online_learning.EpropTrainer`.

    Parameters
    ----------
    tau_e : float, default=20.0
        Time constant of the trace.
    dt : float, default=1.0
        Time step, in the unit of ``tau_e``.
    """

    def __init__(self, tau_e: float = 20.0, dt: float = 1.0) -> None:
        tau_e_val = _require_positive_real(tau_e, "tau_e")
        dt_val = _require_positive_real(dt, "dt")
        self.decay = float(math.exp(-dt_val / tau_e_val))
        self._trace: np.ndarray[Any, Any] | None = None

    def update(
        self,
        pre_spike: np.ndarray[Any, Any],
        post_spike: np.ndarray[Any, Any],
        error_signal: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Compute weight delta from three-factor rule.

        Parameters
        ----------
        pre_spike : np.ndarray[Any, Any]
            One 0 or 1 per presynaptic neuron.
        post_spike : np.ndarray[Any, Any]
            One 0 or 1 per postsynaptic neuron.
        error_signal : np.ndarray[Any, Any]
            Error signal of length n_post.

        Returns
        -------
        np.ndarray[Any, Any]
            Weight delta matrix of shape (n_pre, n_post).

        Raises
        ------
        ValueError
            If the lengths do not match each other or those of the earlier steps.
        """
        pre = _require_1d_finite(pre_spike, "pre_spike")
        post = _require_1d_finite(post_spike, "post_spike")
        error = _require_1d_finite(error_signal, "error_signal")
        if error.shape != post.shape:
            raise ValueError("error_signal length must match post_spike length")
        outer = np.outer(pre, post)
        if self._trace is None:
            self._trace = np.zeros_like(outer)
        elif self._trace.shape != outer.shape:
            raise ValueError(f"expected trace shape {self._trace.shape}, got {outer.shape}")
        self._trace = self.decay * self._trace + outer
        delta: np.ndarray[Any, Any] = self._trace * error[np.newaxis, :]
        return delta


class RewardModulatedLearner:
    """Hebbian learning that waits for a reward.

    The learner joins the network. In every step each synapse adds the product of a presynaptic
    and a postsynaptic spike trace to its eligibility, whichever neuron fired first. A reward
    then moves the weights by the eligibility collected so far.

    Parameters
    ----------
    network : Any
        The network whose projections learn.
    tau_reward : float, default=100.0
        Decay of the eligibility, in steps.
    """

    def __init__(self, network: Any, tau_reward: float = 100.0) -> None:
        self.network = network
        self.reward_decay = math.exp(-1.0 / _require_positive_real(tau_reward, "tau_reward"))
        self._traces: dict[Any, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
        self._eligibility: dict[Any, np.ndarray[Any, Any]] = {}
        network.add(self)

    def observe_step(self, spikes: Mapping[Any, np.ndarray[Any, Any]]) -> None:
        """Update the traces and the eligibility; the network calls this after each step.

        Parameters
        ----------
        spikes : Mapping[Any, np.ndarray[Any, Any]]
            For every population one 0 or 1 per neuron.
        """
        decay = math.exp(-1.0 / REWARD_TRACE_STEPS)
        for projection in self.network.projections:
            source, target = projection.source, projection.target
            before, after = self._traces.get(projection, (np.zeros(source.n), np.zeros(target.n)))
            before = decay * before + spikes.get(source, 0)
            after = decay * after + spikes.get(target, 0)
            self._traces[projection] = before, after
            origin = np.repeat(np.arange(source.n), np.diff(projection.indptr))
            self._eligibility[projection] = (
                self.reward_decay * self._eligibility.get(projection, 0.0)
                + before[origin] * after[projection.indices]
            )

    def step(self, reward: float) -> None:
        """Move the weights by the reward times the eligibility, not below zero.

        Parameters
        ----------
        reward : float
            Positive to strengthen the synapses that were active, negative to weaken them.
        """
        change = REWARD_LEARNING_RATE * _require_finite_real(reward, "reward")
        for projection, eligibility in self._eligibility.items():
            projection.data += change * eligibility
            np.clip(projection.data, 0.0, None, out=projection.data)


class MetaLearner:
    """Meta-learning with the first-order method Reptile (Nichol et al. 2018).

    The inner loop adapts the weights to one task. The outer step moves the first weights towards
    the mean of the adapted ones. Unlike MAML (Finn et al. 2017) it takes no gradient of the loss
    after the adaptation and needs no second set of data per task.

    Parameters
    ----------
    network : Any
        Network that `BPTTLearner` accepts.
    inner_lr : float, default=0.01
        Learning rate of the adaptation.
    outer_lr : float, default=0.001
        Share of the way towards the mean of the adapted weights.
    """

    def __init__(self, network: Any, inner_lr: float = 0.01, outer_lr: float = 0.001) -> None:
        self.network = network
        self.inner_lr = _require_non_negative_real(inner_lr, "inner_lr")
        self.outer_lr = _require_non_negative_real(outer_lr, "outer_lr")

    def _snapshot_weights(self) -> list[np.ndarray[Any, Any]]:
        return [proj.data.copy() for proj in self.network.projections]

    def _restore_weights(self, snapshot: list[np.ndarray[Any, Any]]) -> None:
        for proj, w in zip(self.network.projections, snapshot):
            proj.data[:] = w

    def inner_loop(
        self, task_data: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]], n_steps: int = 5
    ) -> None:
        """Fast adaptation: n_steps of gradient descent on task_data.

        Parameters
        ----------
        task_data : tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
            Inputs and targets.
        n_steps : int, default=5
            Number of inner-loop updates.

        Raises
        ------
        TypeError
            If ``n_steps`` is not an integer.
        ValueError
            If ``n_steps`` is not positive.
        """
        if type(n_steps) is not int:
            raise TypeError("n_steps must be an integer")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        inputs, targets = task_data
        learner = BPTTLearner(self.network, lambda spikes, wanted: 0.0, self.inner_lr)
        for _ in range(n_steps):
            learner.train_step(inputs, targets)

    def outer_step(self, tasks: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]) -> None:
        """Move the weights towards the mean of those adapted to each task.

        Parameters
        ----------
        tasks : list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]
            Inputs and targets of each task.
        """
        meta_grad = [np.zeros_like(proj.data) for proj in self.network.projections]
        base_weights = self._snapshot_weights()

        for task in tasks:
            self._restore_weights(base_weights)
            pre_weights = self._snapshot_weights()
            self.inner_loop(task)
            for idx, proj in enumerate(self.network.projections):
                meta_grad[idx] += proj.data - pre_weights[idx]

        self._restore_weights(base_weights)
        for idx, proj in enumerate(self.network.projections):
            proj.data += self.outer_lr * meta_grad[idx] / max(len(tasks), 1)


class HomeostaticPlasticity:
    """Synaptic scaling that keeps the mean rate of a population at a target (Turrigiano 2008).

    All incoming weights w follow dw/dt = w (target - rate) / (tau max(target, rate)), so their
    ratios stay the same and they change at most by the factor e within ``tau``. The rate is
    averaged over a tenth of that time.

    Parameters
    ----------
    target_rate : float, default=10.0
        Mean rate per neuron, in Hz.
    tau : float, default=1000.0
        Time constant of the scaling, in ms.
    dt : float, default=1.0
        Duration of a step, in ms.

    Notes
    -----
    The weights onto a population that stays silent grow without a bound.
    """

    def __init__(self, target_rate: float = 10.0, tau: float = 1000.0, dt: float = 1.0) -> None:
        self.target_rate = _require_positive_real(target_rate, "target_rate")
        self.tau = _require_positive_real(tau, "tau")
        self.dt = _require_positive_real(dt, "dt")
        self.rate = self.target_rate
        self._attached: tuple[Any, Any] | None = None
        self._voltage_rate: float | None = None

    def attach(self, network: Any, population: Any) -> None:
        """Scale the network's projections onto a population after every step.

        The rate is measured with the ``dt`` of this object, in milliseconds. It has to be the
        step of ``network.run``, which takes seconds: ``dt=0.5`` here belongs to
        ``run(duration, dt=0.0005)``.

        Parameters
        ----------
        network : Any
            The network that runs.
        population : Any
            One of its populations.

        Raises
        ------
        ValueError
            If the population does not belong to the network, or if this object already follows
            one.
        """
        if self._attached is not None:
            raise ValueError("one HomeostaticPlasticity follows one population")
        if not any(member is population for member in network.populations):
            raise ValueError("the population does not belong to the network")
        self._attached = network, population
        network.add(self)

    def observe_step(self, spikes: Mapping[Any, np.ndarray[Any, Any]]) -> None:
        """Scale the attached projections; the network calls this after each step.

        Parameters
        ----------
        spikes : Mapping[Any, np.ndarray[Any, Any]]
            For every population one 0 or 1 per neuron.

        Raises
        ------
        RuntimeError
            If ``attach`` has not named a population.
        """
        if self._attached is None:
            raise RuntimeError("attach a population first")
        network, population = self._attached
        incoming = [p for p in network.projections if p.target is population]
        self.scale(spikes[population], incoming)

    def scale(self, spikes: np.ndarray[Any, Any], projections: Iterable[Any]) -> float:
        """Take the spikes of one step and scale the weights of the given projections.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            One 0 or 1 per neuron of the target population.
        projections : Iterable[Any]
            Projections onto that population.

        Returns
        -------
        float
            The factor applied to the weights.
        """
        emitted = _require_1d_finite(spikes, "spikes", non_empty=True)
        share = -math.expm1(-10.0 * self.dt / self.tau)
        self.rate += share * (1000.0 * float(emitted.mean()) / self.dt - self.rate)
        error = (self.target_rate - self.rate) / max(self.target_rate, self.rate)
        scale = math.exp(self.dt / self.tau * error)
        for projection in projections:
            projection.data *= scale
        return scale

    @deprecated(since="5.0.0", removal="6.0.0", alternative="HomeostaticPlasticity.attach")
    def update(self, population: Any) -> None:
        """Scale the projections that a population names in ``_projections``, as in 4.3.0.

        No population of this package names any, so the call changes no weight of a network. It
        keeps the former rule and an average of its own. Voltages above 0.9 count as spikes,
        although a neuron resets its voltage after one, and a call counts as a step of 1 ms. The
        weights are multiplied by target over rate, at least by 0.9 and at most by 1.1. While the
        average is zero, they stay.

        Parameters
        ----------
        population : Any
            Object with ``voltages`` of any shape. Without a voltage nothing changes. A projection
            without ``data`` is left out.

        Raises
        ------
        ValueError
            If a voltage is not finite.
        """
        voltages = np.asarray(population.voltages, dtype=np.float64)
        if voltages.size == 0:
            return
        if not np.all(np.isfinite(voltages)):
            raise ValueError("population voltages must contain only finite values")
        measured = float(np.mean(voltages > 0.9) * 1000.0)
        former = measured if self._voltage_rate is None else self._voltage_rate
        self._voltage_rate = former + (1.0 - math.exp(-1.0 / self.tau)) * (measured - former)
        if self._voltage_rate <= 0.0:
            return
        factor = min(max(self.target_rate / self._voltage_rate, 0.9), 1.1)
        for projection in getattr(population, "_projections", ()):
            if hasattr(projection, "data"):
                projection.data *= factor


class ShortTermPlasticity:
    """Tsodyks-Markram short-term plasticity (STP).

    Tsodyks & Markram 1997. Models depression (tau_d) and facilitation (tau_f)
    with use parameter u_se using unconditionally stable exponential recovery.
    """

    def __init__(
        self,
        tau_d: float = 200.0,
        tau_f: float = 600.0,
        u_se: float = 0.2,
        dt: float = 1.0,
    ) -> None:
        self.tau_d = _require_positive_real(tau_d, "tau_d")
        self.tau_f = _require_positive_real(tau_f, "tau_f")
        u_val = _require_positive_real(u_se, "u_se")
        if u_val > 1.0:
            raise ValueError("u_se must be in (0, 1]")
        self.u_se = u_val
        self.dt = _require_positive_real(dt, "dt")
        self._state: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]] | None = None

    @property
    def _x(self) -> np.ndarray[Any, Any] | None:
        return None if self._state is None else self._state[0]

    @property
    def _u(self) -> np.ndarray[Any, Any] | None:
        return None if self._state is None else self._state[1]

    def update(self, pre_spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute effective weight scaling given pre-synaptic spikes.

        Parameters
        ----------
        pre_spikes : np.ndarray[Any, Any]
            Binary (0/1) vector of length n_pre.

        Returns
        -------
        np.ndarray[Any, Any]
            Effective weight multiplier per pre-synaptic neuron.

        Raises
        ------
        ValueError
            If the number of neurons differs from the earlier steps.
        """
        spikes = _require_1d_finite(pre_spikes, "pre_spikes", non_empty=True)
        n = spikes.shape[0]
        if self._state is None:
            x = np.ones(n, dtype=np.float64)
            u = np.full(n, self.u_se, dtype=np.float64)
        else:
            x, u = self._state
            if x.shape[0] != n:
                raise ValueError(
                    f"pre_spikes length mismatch: expected length {x.shape[0]}, got {n}"
                )

        decay_d = math.exp(-self.dt / self.tau_d)
        decay_f = math.exp(-self.dt / self.tau_f)
        x = 1.0 - (1.0 - x) * decay_d
        u = self.u_se + (u - self.u_se) * decay_f

        mask = spikes != 0.0
        u[mask] += self.u_se * (1.0 - u[mask])
        release: np.ndarray[Any, Any] = u * x
        x[mask] -= release[mask]
        np.clip(x, 0.0, 1.0, out=x)
        np.clip(u, 0.0, 1.0, out=u)
        self._state = (x, u)

        return release


class StructuralPlasticity:
    """Remove weak synapses and start new ones in empty places of a projection.

    A call sets every weight whose size is below ``prune_threshold`` to zero. It then puts new weak
    weights into places drawn at random among the empty ones, never more than it removed. The
    choice looks at the weights only: the activity of the neurons plays no part in it.

    Parameters
    ----------
    growth_rate : float, default=0.001
        Share of all stored weights that one call may start, from 0 to 1. At least one is started
        when the rate is above zero and a weight was removed.
    prune_threshold : float, default=0.01
        Size below which a weight is removed.
    rng : np.random.Generator | int | None, default=None
        Source of the random places and weights, or its seed. ``None`` uses NumPy's global state.

    Raises
    ------
    ValueError
        If ``growth_rate`` lies outside its range or ``prune_threshold`` is negative.
    """

    def __init__(
        self,
        growth_rate: float = 0.001,
        prune_threshold: float = 0.01,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        rate = _require_non_negative_real(growth_rate, "growth_rate")
        if rate > 1.0:
            raise ValueError("growth_rate must be in [0, 1]")
        self.growth_rate = rate
        self.prune_threshold = _require_non_negative_real(prune_threshold, "prune_threshold")
        self._rng = _resolve_rng(rng)

    def update(self, projection: Any) -> None:
        """Remove the weak weights of a projection and start new ones.

        Parameters
        ----------
        projection : Any
            Projection whose ``data`` is changed in place. New weights lie between 0.001 and 0.05.
        """
        prune_mask = np.abs(projection.data) < self.prune_threshold
        projection.data[prune_mask] = 0.0

        n_pruned = int(prune_mask.sum())
        if self.growth_rate == 0.0 or n_pruned == 0:
            return
        n_grow = min(n_pruned, max(1, int(self.growth_rate * len(projection.data))))
        zero_indices = np.where(projection.data == 0.0)[0]
        chosen: np.ndarray[Any, Any]
        if self._rng is None:
            chosen = np.random.choice(zero_indices, size=n_grow, replace=False)
            projection.data[chosen] = np.random.uniform(0.001, 0.05, size=chosen.size)
        else:
            chosen = self._rng.choice(zero_indices, size=n_grow, replace=False)
            projection.data[chosen] = self._rng.uniform(0.001, 0.05, size=chosen.size)
