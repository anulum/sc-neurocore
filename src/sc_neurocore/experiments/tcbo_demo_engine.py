# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — TCBO demonstration engine

"""Phase locking of a layered Kuramoto model against the threshold of the TCBO gate.

Sixteen coupled oscillators stand for the layers of the model. The mean phase locking of
all pairs over the last five seconds, squashed to the range from 0 to 1, takes the place of
the persistent homology value ``p_h1``, and the gate is open while it exceeds 0.72.

The five scenarios are parameter sets that were chosen by hand, and their names are labels.
No EEG is measured, and the gate shows how strongly the simulated phases are locked and
nothing about the consciousness of anybody.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.scpn.params import OMEGA_N, build_knm_matrix
from sc_neurocore.utils.released_names import released_names
from sc_neurocore.utils.steps import steps_within

Array = NDArray[np.float64]

logger: logging.Logger
__getattr__ = released_names(
    __name__, {"logger": (lambda: logging.getLogger(__name__), "The module never logs anything.")}
)

WINDOW_S = 5.0
SAMPLE_S = 0.01


def order_parameter(theta: Array) -> float:
    """Return the Kuramoto order parameter of a set of phases.

    Parameters
    ----------
    theta : Array
        Phases in radians.

    Returns
    -------
    float
        Length of the mean phasor: 1 for equal phases, 0 for evenly spread ones.
    """
    return float(np.abs(np.mean(np.exp(1j * theta))))


def h1_proxy(phase_history: Array, tau_h1: float = 0.72, beta: float = 8.0) -> float:
    """Squash the mean phase locking of all pairs to a value between 0 and 1.

    Parameters
    ----------
    phase_history : Array
        Phases in radians, one row per sample and one column per oscillator.
    tau_h1 : float, default=0.72
        Threshold of the gate. The logistic curve has its centre 0.3 below it.
    beta : float, default=8.0
        Slope of the logistic curve.

    Returns
    -------
    float
        The value that stands for ``p_h1``. It is 0 for fewer than ten samples and for
        one oscillator, which has no pair. With the default parameters it passes the
        threshold at a mean locking of 0.54.
    """
    samples, oscillators = phase_history.shape
    if samples < 10 or oscillators < 2:
        return 0.0
    phasors = np.exp(1j * phase_history)
    locking = np.abs(phasors.conj().T @ phasors) / samples
    mean = float(locking[np.triu_indices(oscillators, k=1)].mean())
    return float(1.0 / (1.0 + np.exp(-beta * (mean - tau_h1 + 0.3))))


class ScenarioName(str, Enum):
    """Names of the parameter sets."""

    HEALTHY_AWAKE = "healthy_awake"
    ANESTHESIA = "anesthesia"
    MEDITATION = "meditation"
    SLEEP_ONSET = "sleep_onset"
    RECOVERY = "recovery"


@dataclass
class ScenarioConfig:
    """Parameters of one scenario.

    Attributes
    ----------
    name : str
        Name of the scenario.
    description : str
        What the parameters are and what the gate does with them.
    duration_s : float, default=10.0
        Simulated time in seconds.
    K_scale : float, default=1.0
        Factor on the coupling matrix.
    noise_amplitude : float, default=0.3
        Phase noise in radians per square root of a second.
    use_controller : bool, default=False
        Whether the controller raises the coupling while the gate is closed.
    phase_scramble : bool, default=False
        Whether the phases are drawn once more before the scenario settles. They are random in either
        case.
    alpha_boost : float, default=0.0
        Factor on the couplings of the second layer, or 0 for none.
    coupling_decay_rate : float, default=0.0
        Rate per second at which the coupling decays exponentially.
    """

    name: str
    description: str
    duration_s: float = 10.0
    K_scale: float = 1.0
    noise_amplitude: float = 0.3
    use_controller: bool = False
    phase_scramble: bool = False
    alpha_boost: float = 0.0
    coupling_decay_rate: float = 0.0


SCENARIOS: dict[ScenarioName, ScenarioConfig] = {
    ScenarioName.HEALTHY_AWAKE: ScenarioConfig(
        name="healthy_awake",
        description="Strong coupling and little noise: the gate stays open",
        K_scale=2.5,
        noise_amplitude=0.2,
    ),
    ScenarioName.ANESTHESIA: ScenarioConfig(
        name="anesthesia",
        description="A 25th of the coupling and ten times the noise: the gate stays closed",
        K_scale=0.1,
        noise_amplitude=2.0,
        phase_scramble=True,
    ),
    ScenarioName.MEDITATION: ScenarioConfig(
        name="meditation",
        description="Less coupling, but twice as much for the second layer: the gate stays open",
        K_scale=2.2,
        noise_amplitude=0.15,
        alpha_boost=2.0,
    ),
    ScenarioName.SLEEP_ONSET: ScenarioConfig(
        name="sleep_onset",
        description="The coupling decays: the gate closes",
        duration_s=15.0,
        K_scale=2.5,
        noise_amplitude=0.3,
        coupling_decay_rate=1.0,
    ),
    ScenarioName.RECOVERY: ScenarioConfig(
        name="recovery",
        description="Weak coupling that a controller raises: the gate opens",
        duration_s=15.0,
        K_scale=0.3,
        noise_amplitude=1.0,
        use_controller=True,
        phase_scramble=True,
    ),
}


class SyntheticEEGGenerator:
    """Phases of a network of noisy Kuramoto oscillators.

    Parameters
    ----------
    N : int, default=16
        Number of oscillators. Their frequencies are those of the sixteen layers of the
        model, repeated when there are more.
    dt : float, default=0.001
        Time step in seconds.
    seed : int, default=42
        Seed of the first phases and of the noise.
    """

    def __init__(self, N: int = 16, dt: float = 0.001, seed: int = 42) -> None:
        self.N = N
        self.dt = dt
        self._rng = np.random.RandomState(seed)
        self.omega = np.resize(OMEGA_N, N)
        self._K_base = build_knm_matrix(N)
        self.K = self._K_base.copy()
        self.theta = self._rng.uniform(0, 2 * np.pi, N)
        self.noise_amplitude = 0.3
        self._step_count = 0

    def set_coupling_scale(self, scale: float) -> None:
        """Set the coupling to a multiple of the coupling matrix of the model.

        Parameters
        ----------
        scale : float
            Factor on the matrix.
        """
        self.K = self._K_base * scale

    def scramble_phases(self) -> None:
        """Draw all phases anew."""
        self.theta = self._rng.uniform(0, 2 * np.pi, self.N)

    def apply_anesthesia(self, strength: float = 0.9) -> None:
        """Weaken the coupling, scramble the phases and raise the noise tenfold.

        Parameters
        ----------
        strength : float, default=0.9
            Part of the coupling that is lost.
        """
        self.K *= 1.0 - strength
        self.scramble_phases()
        self.noise_amplitude *= 10.0

    def apply_alpha_boost(self, factor: float = 2.0) -> None:
        """Strengthen all couplings of the second layer.

        Parameters
        ----------
        factor : float, default=2.0
            Factor on these couplings. Nothing happens with fewer than three oscillators.
        """
        if self.N >= 3:
            self.K[1, :] *= factor
            self.K[:, 1] *= factor
            np.fill_diagonal(self.K, 0)

    def apply_coupling_decay(self, rate: float) -> None:
        """Weaken all couplings once.

        Parameters
        ----------
        rate : float
            Part of the coupling that is lost.
        """
        self.K *= 1.0 - rate

    def step(self, perturbation: Array | None = None) -> Array:
        """Advance the phases by one Euler-Maruyama step.

        Parameters
        ----------
        perturbation : Array | None, default=None
            Further phase velocity of each oscillator in radians per second.

        Returns
        -------
        Array
            Phases from 0 to two pi.
        """
        differences = self.theta[None, :] - self.theta[:, None]
        velocity = self.omega + np.sum(self.K * np.sin(differences), axis=1)
        if perturbation is not None:
            velocity = velocity + perturbation
        noise = self.noise_amplitude * np.sqrt(self.dt) * self._rng.randn(self.N)
        theta: Array = (self.theta + velocity * self.dt + noise) % (2 * np.pi)
        self.theta = theta
        self._step_count += 1
        return theta.copy()

    def run(self, n_steps: int) -> Array:
        """Advance the phases by several steps.

        Parameters
        ----------
        n_steps : int
            Number of steps.

        Returns
        -------
        Array
            Phases after each step, of shape ``(n_steps, N)``.
        """
        return np.array([self.step() for _ in range(n_steps)]).reshape(n_steps, self.N)

    def get_order_parameter(self) -> float:
        """Return the order parameter of the present phases.

        Returns
        -------
        float
            Value from 0 to 1.
        """
        return order_parameter(self.theta)

    def reset(self, seed: int | None = None) -> None:
        """Draw new phases and restore the coupling and the noise.

        Parameters
        ----------
        seed : int | None, default=None
            Seed to begin with. Without one the generator goes on.
        """
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self.scramble_phases()
        self.K = self._K_base.copy()
        self.noise_amplitude = 0.3
        self._step_count = 0


class TCBOController:
    """Controller that raises the coupling factor while ``p_h1`` is below its threshold.

    Parameters
    ----------
    tau_h1 : float, default=0.72
        Threshold of ``p_h1``.
    Kp : float, default=2.0
        Gain of the deficit.
    Ki : float, default=0.5
        Gain of the integral of the deficit, which is limited to 10.
    kappa_min : float, default=0.1
        Smallest coupling factor.
    kappa_max : float, default=5.0
        Largest coupling factor.
    """

    def __init__(
        self,
        tau_h1: float = 0.72,
        Kp: float = 2.0,
        Ki: float = 0.5,
        kappa_min: float = 0.1,
        kappa_max: float = 5.0,
    ) -> None:
        self.tau_h1 = tau_h1
        self.Kp = Kp
        self.Ki = Ki
        self.kappa_min = kappa_min
        self.kappa_max = kappa_max
        self._integral = 0.0

    def step(self, p_h1: float, kappa: float, dt: float) -> float:
        """Return the next coupling factor.

        Parameters
        ----------
        p_h1 : float
            Present value.
        kappa : float
            Present coupling factor.
        dt : float
            Time step in seconds.

        Returns
        -------
        float
            Factor within the limits. It never falls, because a surplus counts as 0.
        """
        error = max(0.0, self.tau_h1 - p_h1)
        self._integral = min(10.0, self._integral + error * dt)
        rate = self.Kp * error + self.Ki * self._integral
        return float(np.clip(kappa + rate * dt, self.kappa_min, self.kappa_max))

    def reset(self) -> None:
        """Forget the integral of the deficit."""
        self._integral = 0.0


@dataclass
class TCBODemoSnapshot:
    """State of the engine after one step.

    Attributes
    ----------
    step : int, default=0
        Number of the step, from 1.
    time_s : float, default=0.0
        Simulated time in seconds.
    phases : list[float], default=field(default_factory=list)
        Phases in radians.
    R_global : float, default=0.0
        Order parameter of the phases.
    p_h1 : float, default=0.0
        Result of :func:`h1_proxy` for the last five seconds.
    gate_open : bool, default=False
        Whether ``p_h1`` exceeds the threshold.
    is_conscious : bool, default=False
        The same as ``gate_open``, under the name that the model gives to it.
    kappa : float, default=1.0
        Coupling factor of the controller.
    has_tcbo : bool, default=False
        Whether ``p_h1`` comes from persistent homology. This engine never computes it.
    """

    step: int = 0
    time_s: float = 0.0
    phases: list[float] = field(default_factory=list)
    R_global: float = 0.0
    p_h1: float = 0.0
    gate_open: bool = False
    is_conscious: bool = False
    kappa: float = 1.0
    has_tcbo: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the snapshot with rounded numbers.

        Returns
        -------
        dict[str, Any]
            One entry for every attribute.
        """
        return {
            "step": self.step,
            "time_s": round(self.time_s, 4),
            "phases": [round(phase, 4) for phase in self.phases],
            "R_global": round(self.R_global, 4),
            "p_h1": round(self.p_h1, 4),
            "gate_open": self.gate_open,
            "is_conscious": self.is_conscious,
            "kappa": round(self.kappa, 4),
            "has_tcbo": self.has_tcbo,
        }


class TCBODemoEngine:
    """Run the scenarios step by step.

    Parameters
    ----------
    N : int, default=16
        Number of oscillators.
    dt : float, default=0.001
        Time step in seconds. The gate takes a sample about every 0.01 s, or every step
        where a step is longer.
    seed : int, default=42
        Seed of every scenario.

    Attributes
    ----------
    TAU_H1 : float, default=0.72
        Threshold of the gate.
    """

    TAU_H1: float = 0.72

    def __init__(self, N: int = 16, dt: float = 0.001, seed: int = 42) -> None:
        self.N = N
        self.dt = dt
        self._seed = seed
        self.gen = SyntheticEEGGenerator(N=N, dt=dt, seed=seed)
        self.controller = TCBOController(tau_h1=self.TAU_H1)
        self.p_h1 = 0.0
        self.kappa = 1.0
        self.is_running = False
        self._scenario: ScenarioConfig | None = None
        self._step_count = 0
        self._max_steps = 0
        self._steps_per_sample = max(1, round(SAMPLE_S / dt))
        self._window: deque[Array] = deque(
            maxlen=max(1, round(WINDOW_S / (self._steps_per_sample * dt)))
        )
        self._snapshots: list[TCBODemoSnapshot] = []

    def get_scenarios(self) -> dict[str, dict[str, Any]]:
        """Describe the scenarios.

        Returns
        -------
        dict[str, dict[str, Any]]
            Name, description and duration of each scenario by its name.
        """
        return {
            name.value: {
                "name": cfg.name,
                "description": cfg.description,
                "duration_s": cfg.duration_s,
            }
            for name, cfg in SCENARIOS.items()
        }

    def start_scenario(self, name: str) -> dict[str, Any]:
        """Prepare a scenario and let its phases settle for ten seconds.

        Parameters
        ----------
        name : str
            One of the names in :class:`ScenarioName`.

        Returns
        -------
        dict[str, Any]
            Name of the scenario, its number of steps and the time step.

        Raises
        ------
        ValueError
            If there is no scenario of this name.
        """
        if name not in [scenario.value for scenario in ScenarioName]:
            raise ValueError(
                f"Unknown scenario: {name}. Available: {[s.value for s in ScenarioName]}"
            )
        self.reset()
        cfg = SCENARIOS[ScenarioName(name)]
        self._scenario = cfg
        self.gen.set_coupling_scale(cfg.K_scale)
        self.gen.noise_amplitude = cfg.noise_amplitude
        if cfg.phase_scramble:
            self.gen.scramble_phases()
        if cfg.alpha_boost > 0:
            self.gen.apply_alpha_boost(cfg.alpha_boost)
        self.kappa = cfg.K_scale
        settled = self.gen.run(round(2.0 * WINDOW_S / self.dt))
        self._window.extend(settled[self._steps_per_sample - 1 :: self._steps_per_sample])
        self.p_h1 = h1_proxy(np.array(self._window), self.TAU_H1)
        self._max_steps = steps_within(cfg.duration_s, self.dt)
        self.is_running = True
        return {"scenario": name, "max_steps": self._max_steps, "dt": self.dt}

    def step(self) -> TCBODemoSnapshot:
        """Advance the scenario by one step.

        Returns
        -------
        TCBODemoSnapshot
            State after the step.

        Raises
        ------
        RuntimeError
            If no scenario runs.
        """
        cfg = self._scenario
        if cfg is None or not self.is_running:
            raise RuntimeError("No scenario running")

        self.gen.apply_coupling_decay(cfg.coupling_decay_rate * self.dt)
        phases = self.gen.step()
        self._step_count += 1
        if self._step_count % self._steps_per_sample == 0:
            self._window.append(phases)
            self.p_h1 = h1_proxy(np.array(self._window), self.TAU_H1)
        gate_open = self.p_h1 > self.TAU_H1

        if cfg.use_controller:
            self.kappa = self.controller.step(self.p_h1, self.kappa, self.dt)
            self.gen.set_coupling_scale(self.kappa)
        self.is_running = self._step_count < self._max_steps

        snapshot = TCBODemoSnapshot(
            step=self._step_count,
            time_s=self._step_count * self.dt,
            phases=phases.tolist(),
            R_global=order_parameter(phases),
            p_h1=self.p_h1,
            gate_open=gate_open,
            is_conscious=gate_open,
            kappa=self.kappa,
        )
        self._snapshots.append(snapshot)
        return snapshot

    def run_scenario(
        self, name: str, duration_s: float | None = None, subsample: int = 100
    ) -> list[TCBODemoSnapshot]:
        """Run a scenario to its end.

        Parameters
        ----------
        name : str
            One of the names in :class:`ScenarioName`.
        duration_s : float | None, default=None
            Simulated time in seconds in place of that of the scenario.
        subsample : int, default=100
            Distance of the returned steps.

        Returns
        -------
        list[TCBODemoSnapshot]
            The first step and every following one at the given distance.
        """
        self.start_scenario(name)
        if duration_s is not None:
            self._max_steps = steps_within(duration_s, self.dt)
        return [self.step() for _ in range(self._max_steps)][::subsample]

    def get_state(self) -> dict[str, Any]:
        """Return the present state with rounded numbers.

        Returns
        -------
        dict[str, Any]
            Scenario, step, ``p_h1``, coupling factor, order parameter and gate.
        """
        return {
            "running": self.is_running,
            "scenario": None if self._scenario is None else self._scenario.name,
            "step": self._step_count,
            "p_h1": round(self.p_h1, 4),
            "kappa": round(self.kappa, 4),
            "R_global": round(self.gen.get_order_parameter(), 4),
            "gate_open": self.p_h1 > self.TAU_H1,
        }

    def get_history(self, last_n: int = 100) -> list[dict[str, Any]]:
        """Return the last steps of the scenario.

        Parameters
        ----------
        last_n : int, default=100
            Largest number of steps.

        Returns
        -------
        list[dict[str, Any]]
            Snapshots with rounded numbers.
        """
        return [snapshot.to_dict() for snapshot in self._snapshots[-last_n:]]

    def reset(self) -> None:
        """Stop the scenario and return to the state of a new engine."""
        self.gen.reset(seed=self._seed)
        self.controller.reset()
        self.p_h1 = 0.0
        self.kappa = 1.0
        self.is_running = False
        self._scenario = None
        self._step_count = 0
        self._window.clear()
        self._snapshots.clear()


_engine: TCBODemoEngine | None = None


def get_tcbo_demo_engine() -> TCBODemoEngine:
    """Return the engine that all callers share.

    Returns
    -------
    TCBODemoEngine
        The engine, made at the first call.
    """
    global _engine
    if _engine is None:
        _engine = TCBODemoEngine()
    return _engine


def reset_tcbo_demo_engine() -> None:
    """Let the next lookup make a new shared engine."""
    global _engine
    _engine = None
