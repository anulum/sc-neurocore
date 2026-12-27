# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Persistent spiking network for identity continuity

"""Persistent spiking neural network for identity continuity.

Maintains continuous membrane state across sessions. STDP and
homeostatic plasticity modify weights based on experience.
The network accumulates identity as stable attractors in the
cortical-inhibitory-memory architecture.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.network import (
    Population,
    Projection,
    Network,
    SpikeMonitor,
    TimedArray,
)
from sc_neurocore._source_checkout import require_source_checkout_package
from sc_neurocore.network.topology import small_world
from sc_neurocore.spike_train_statistics import firing_rate, power_spectrum

from ._dynamics import neuron_dynamics
from .encoder import TraceEncoder

_HOMEOSTATIC_TARGET_RATE = 10.0  # Hz, Turrigiano 2008


class IdentitySubstrate:
    """Persistent spiking neural network for identity continuity.

    Three populations:
    - cortical: HodgkinHuxley excitatory (main processing)
    - inhibitory: WangBuzsaki fast-spiking (balance/stability)
    - memory: HindmarshRose bursting (pattern storage via attractors)

    Connectivity: small-world E->E with STDP, random E->I, I->E, E->M, M->E, I->I.
    Every projection delivers the spikes of one timestep in the next, as in :class:`Network`.
    """

    def __init__(
        self, n_cortical: int = 500, n_inhibitory: int = 200, n_memory: int = 100, seed: int = 42
    ) -> None:
        self.n_cortical = n_cortical
        self.n_inhibitory = n_inhibitory
        self.n_memory = n_memory
        self.seed = seed

        self.cortical = Population("HodgkinHuxleyNeuron", n_cortical, label="HodgkinHuxleyNeuron")
        self.inhibitory = Population("WangBuzsakiNeuron", n_inhibitory, label="WangBuzsakiNeuron")
        self.memory = Population("HindmarshRoseNeuron", n_memory, label="HindmarshRoseNeuron")

        self._build_projections(seed)
        self._build_monitors()
        self._input = TimedArray(np.zeros((1, n_cortical)))
        self._input.target = self.cortical
        self._build_network()

        self._spike_history: list[np.ndarray[Any, Any]] = []
        self._total_steps = 0

    def _build_projections(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2**31, size=6)

        # E->E: small-world with STDP
        n_c = self.n_cortical
        sw_csr = small_world(n_c, k=6, p_rewire=0.1, weight=0.5, seed=int(seeds[0]))
        self.proj_ee = Projection(
            self.cortical,
            self.cortical,
            weight=0.5,
            topology=sw_csr,
            plasticity="stdp",
            seed=int(seeds[0]),
        )

        # E->I: random excitatory drive to inhibitory
        self.proj_ei = Projection(
            self.cortical,
            self.inhibitory,
            weight=0.8,
            probability=0.2,
            topology="random",
            seed=int(seeds[1]),
        )

        # I->E: inhibitory feedback (negative weight)
        self.proj_ie = Projection(
            self.inhibitory,
            self.cortical,
            weight=-1.0,
            probability=0.3,
            topology="random",
            seed=int(seeds[2]),
        )

        # E->M: cortical drives memory (pattern imprinting)
        self.proj_em = Projection(
            self.cortical,
            self.memory,
            weight=0.6,
            probability=0.15,
            topology="random",
            seed=int(seeds[3]),
        )

        # M->E: memory reactivation drives cortex
        self.proj_me = Projection(
            self.memory,
            self.cortical,
            weight=0.4,
            probability=0.1,
            topology="random",
            seed=int(seeds[4]),
        )

        # I->I: mutual inhibition for competition
        self.proj_ii = Projection(
            self.inhibitory,
            self.inhibitory,
            weight=-0.5,
            probability=0.15,
            topology="random",
            seed=int(seeds[5]),
        )

    def _build_monitors(self) -> None:
        self.mon_cortical = SpikeMonitor(self.cortical)
        self.mon_inhibitory = SpikeMonitor(self.inhibitory)
        self.mon_memory = SpikeMonitor(self.memory)

    def _build_network(self) -> None:
        self.network = Network(
            self.cortical,
            self.inhibitory,
            self.memory,
            self.proj_ee,
            self.proj_ei,
            self.proj_ie,
            self.proj_em,
            self.proj_me,
            self.proj_ii,
            self.mon_cortical,
            self.mon_inhibitory,
            self.mon_memory,
            self._input,
            seed=self.seed,
        )

    def step(self, stimuli: Any = None, dt: float = 0.001) -> np.ndarray[Any, Any]:
        """Advance the network by one timestep with external current into the cortical neurons.

        The neurons integrate with the step sizes of their models. *dt* is the network's time
        index, and it cannot change once the substrate has run.

        Parameters
        ----------
        stimuli : Any, default=None
            An array with a current for the first neurons of the cortical population; the others get
            none, and without an array all of them.
        dt : float, default=0.001
            Timestep of the network in seconds.

        Returns
        -------
        np.ndarray[Any, Any]
            The cortical spikes of this timestep.

        Raises
        ------
        ValueError
            There are more currents than cortical neurons, or *dt* differs from the earlier steps.
        """
        currents = self._input.values[0]
        currents[:] = 0.0
        if stimuli is not None:
            given = np.asarray(stimuli, dtype=np.float64)
            if given.shape[0] > self.n_cortical:
                raise ValueError(f"{given.shape[0]} currents for {self.n_cortical} neurons")
            currents[: given.shape[0]] = given
        self.network.run(dt, dt, backend="python")
        spikes = self.network.last_spikes(self.cortical)
        self._spike_history.append(spikes)
        self._total_steps += 1
        return spikes

    def run(
        self,
        duration: float,
        dt: float = 0.001,
        stimuli_sequence: np.ndarray[Any, Any] | None = None,
    ) -> np.ndarray[Any, Any]:
        """Run for *duration* seconds. Optional time-varying stimuli array.

        stimuli_sequence: (n_steps, n_cortical) array or None.
        """
        n_steps = int(round(duration / dt))
        all_spikes = np.zeros((n_steps, self.n_cortical), dtype=np.int8)
        for t in range(n_steps):
            stim = stimuli_sequence[t] if stimuli_sequence is not None else None
            all_spikes[t] = self.step(stim, dt)
        return all_spikes

    def inject_experience(self, reasoning_trace: str, duration_ms: int = 200) -> None:
        """Turn a text into spikes and drive the cortical neurons with them.

        Parameters
        ----------
        reasoning_trace : str
            Text that a :class:`~sc_neurocore.identity.encoder.TraceEncoder` with the seed of the
            substrate encodes. Each spike is a current of 15 for one step.
        duration_ms : int, default=200
            Time that the sentences share. A long text needs more of it: with less than a step for
            each sentence the encoder refuses.
        """
        encoder = TraceEncoder(n_neurons=self.n_cortical, seed=self.seed)
        for spikes in encoder.encode(reasoning_trace, duration_ms, self.dt).T:
            self.step(spikes * 15.0, self.dt)

    def extract_state(self) -> dict[str, Any]:
        """Extract current network state for session priming."""
        if len(self._spike_history) < 10:
            return {
                "firing_rates": np.zeros(self.n_cortical),
                "dominant_patterns": np.zeros((0, 0)),
                "explained_variance": np.array([]),
                "connectivity": np.zeros((0, 0)),
                "total_steps": self._total_steps,
            }

        # The PCA and connectivity measures come from sc_neurocore.analysis, which ships
        # only in a source checkout; importing it here keeps sc_neurocore.identity
        # importable from an installed wheel.
        require_source_checkout_package("sc_neurocore.analysis", "IdentitySubstrate.extract_state")
        from sc_neurocore.analysis import functional_connectivity, spike_train_pca

        trains = [
            np.array([h[i] for h in self._spike_history[-1000:]], dtype=np.int8)
            for i in range(min(self.n_cortical, 50))
        ]

        rates = np.array([firing_rate(t, self.dt) for t in trains])
        projected, explained = spike_train_pca(trains, n_components=min(5, len(trains)))

        n_fc = min(20, len(trains))
        fc = functional_connectivity(trains[:n_fc])

        return {
            "firing_rates": rates,
            "dominant_patterns": projected,
            "explained_variance": explained,
            "connectivity": fc,
            "total_steps": self._total_steps,
        }

    def health_check(self) -> dict[str, Any]:
        """Measure the last 1000 steps and compare them with wide bounds.

        Returns
        -------
        dict[str, Any]
            ``mean_rate`` in hertz, ``cv`` and ``fano`` are means over the single cortical neurons;
            ``spectral_entropy`` in bits describes the number of cortical spikes in each step.
            ``is_healthy`` is true when the rate lies between 0.1 and 100 Hz, the coefficient of
            variation between 0.2 and 3 and the Fano factor between 0.1 and 10; a value that cannot
            be measured does not count. It is None before the first 100 steps, when nothing is
            measured. ``n_steps`` counts all steps.
        """
        if len(self._spike_history) < 100:
            return {
                "mean_rate": 0.0,
                "cv": float("nan"),
                "fano": float("nan"),
                "spectral_entropy": float("nan"),
                "is_healthy": None,
                "n_steps": self._total_steps,
            }

        recent = np.array(self._spike_history[-1000:], dtype=np.int8)
        measured = neuron_dynamics(recent, self.dt)
        power, _ = power_spectrum(recent.sum(axis=1, dtype=np.int64), self.dt)
        share = power[power > 0] / max(power.sum(), np.finfo(np.float64).tiny)

        rate, cv, fano = measured["mean_rate"], measured["cv"], measured["fano"]
        return {
            **measured,
            "spectral_entropy": float(-np.sum(share * np.log2(share))) + 0.0,
            "is_healthy": bool(
                0.1 <= rate <= 100.0
                and (np.isnan(cv) or 0.2 <= cv <= 3.0)
                and (np.isnan(fano) or 0.1 <= fano <= 10.0)
            ),
            "n_steps": self._total_steps,
        }

    @property
    def dt(self) -> float:
        """Return the length of a step in seconds: that of the earlier steps, or 1 ms before them."""
        return self.network.clock_dt or 0.001

    @property
    def spike_history(self) -> list[np.ndarray[Any, Any]]:
        """Return the recorded cortical spike vectors, oldest first."""
        return self._spike_history

    @property
    def ee_weights(self) -> np.ndarray[Any, Any]:
        """Return a copy of the excitatory-to-excitatory weights."""
        return self.proj_ee.data.copy()
