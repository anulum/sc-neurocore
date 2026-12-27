# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lazarus protocol: save/restore spiking network state

"""Lazarus protocol: save/restore complete spiking network state.

Stores the state of every neuron, the synaptic weights, the plasticity traces, the spikes still
to deliver, the spike history, and metadata in .npz for compact storage.
"""

from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .substrate import IdentitySubstrate

#: The state variables of each population's neuron model; everything else is a parameter.
_STATE = {
    "cortical": ("v", "m", "h", "n"),
    "inhibitory": ("v", "h", "n"),
    "memory": ("x", "y", "z"),
}
#: The six projections, each with weights of its own.
_PROJECTIONS = ("proj_ee", "proj_ei", "proj_ie", "proj_em", "proj_me", "proj_ii")
#: Steps of the spike history that a file, and a merged substrate, hold.
MAX_HISTORY = 2000


class Checkpoint:
    """Save and restore complete IdentitySubstrate state.

    A restored substrate continues as the saved one would have: the same input gives the same
    spikes. Its spike monitors start empty, and its spike history holds the last 2000 steps.
    """

    @staticmethod
    def save(substrate: Any, path: str) -> None:
        """Save complete state to .npz file.

        Captures: the state variables of every neuron, projection CSR arrays,
        STDP traces, the clock and the last spikes of the network, spike history,
        and metadata.
        """
        network = substrate.network
        state: dict[str, Any] = {}
        for name, variables in _STATE.items():
            population = getattr(substrate, name)
            values = population.get_states()
            state |= {f"{name}_{variable}": values[variable] for variable in variables}
            state[f"{name}_last_spikes"] = network.last_spikes(population)
        clock_dt = 0.0 if network.clock_dt is None else network.clock_dt

        ee_indptr = substrate.proj_ee.indptr.copy()
        ee_indices = substrate.proj_ee.indices.copy()
        ee_data = substrate.proj_ee.data.copy()

        ei_data = substrate.proj_ei.data.copy()
        ie_data = substrate.proj_ie.data.copy()
        em_data = substrate.proj_em.data.copy()
        me_data = substrate.proj_me.data.copy()
        ii_data = substrate.proj_ii.data.copy()

        stdp_pre = getattr(substrate.proj_ee, "_pre_trace", np.array([]))
        stdp_post = getattr(substrate.proj_ee, "_post_trace", np.array([]))

        history_len = min(len(substrate.spike_history), MAX_HISTORY)
        if history_len > 0:
            spike_history = np.array(substrate.spike_history[-history_len:], dtype=np.int8)
        else:
            spike_history = np.zeros((0, substrate.n_cortical), dtype=np.int8)

        metadata = np.array(
            [
                substrate.n_cortical,
                substrate.n_inhibitory,
                substrate.n_memory,
                substrate.seed,
                substrate._total_steps,
                int(time.time()),
            ],
            dtype=np.int64,
        )

        np.savez_compressed(
            path,
            **state,
            clock=np.array([network.elapsed_steps, clock_dt], dtype=np.float64),
            ee_indptr=ee_indptr,
            ee_indices=ee_indices,
            ee_data=ee_data,
            ei_data=ei_data,
            ie_data=ie_data,
            em_data=em_data,
            me_data=me_data,
            ii_data=ii_data,
            stdp_pre=stdp_pre,
            stdp_post=stdp_post,
            spike_history=spike_history,
            metadata=metadata,
        )

    @staticmethod
    def load(path: str) -> IdentitySubstrate:
        """Restore substrate from checkpoint.

        A file of an earlier version holds the voltages but neither the other state variables nor the
        last spikes. Its weights, traces and history are restored, the neurons start from rest, and a
        ``UserWarning`` says so.

        Parameters
        ----------
        path : str
            A file that :meth:`save` wrote.

        Returns
        -------
        IdentitySubstrate
            The substrate, ready to continue.
        """
        from .substrate import IdentitySubstrate

        data = np.load(path, allow_pickle=False)
        meta = data["metadata"]
        n_cortical, n_inhibitory, n_memory, seed = (
            int(meta[0]),
            int(meta[1]),
            int(meta[2]),
            int(meta[3]),
        )
        total_steps = int(meta[4])

        substrate = IdentitySubstrate(n_cortical, n_inhibitory, n_memory, seed)

        if "clock" in data:
            for name, variables in _STATE.items():
                values = {variable: data[f"{name}_{variable}"] for variable in variables}
                _restore_states(getattr(substrate, name), values)
            elapsed_steps, clock_dt = data["clock"]
            if elapsed_steps:
                substrate.network.continue_from(
                    int(elapsed_steps),
                    float(clock_dt),
                    {getattr(substrate, name): data[f"{name}_last_spikes"] for name in _STATE},
                )
        else:
            warnings.warn(
                f"{path} was written by an earlier version without the complete neuron states; "
                "the neurons start from rest",
                stacklevel=2,
            )

        substrate.proj_ee.indptr[:] = data["ee_indptr"]
        substrate.proj_ee.indices[:] = data["ee_indices"]
        substrate.proj_ee.data[:] = data["ee_data"]
        substrate.proj_ei.data[:] = data["ei_data"]
        substrate.proj_ie.data[:] = data["ie_data"]
        substrate.proj_em.data[:] = data["em_data"]
        substrate.proj_me.data[:] = data["me_data"]
        substrate.proj_ii.data[:] = data["ii_data"]

        stdp_pre = data["stdp_pre"]
        stdp_post = data["stdp_post"]
        if stdp_pre.size > 0 and hasattr(substrate.proj_ee, "_pre_trace"):
            substrate.proj_ee._pre_trace[:] = stdp_pre
        if stdp_post.size > 0 and hasattr(substrate.proj_ee, "_post_trace"):
            substrate.proj_ee._post_trace[:] = stdp_post

        spike_history = data["spike_history"]
        substrate._spike_history = [spike_history[i] for i in range(spike_history.shape[0])]
        substrate._total_steps = total_steps

        return substrate

    @staticmethod
    def merge(paths: list[str]) -> IdentitySubstrate:
        """Merge sessions of one network by averaging their weights and joining their history.

        The neurons, the traces and the undelivered spikes are those of the first file. The spike
        history holds the last 2000 steps of all files, and the step counts are added.

        Parameters
        ----------
        paths : list[str]
            Files that :meth:`save` wrote, from substrates with the same sizes and seed.

        Returns
        -------
        IdentitySubstrate
            The merged substrate.

        Raises
        ------
        ValueError
            There is no path, or the files hold networks with different connections, whose
            weights belong to different synapses.
        """
        if not paths:
            raise ValueError("No checkpoint paths provided")
        base = Checkpoint.load(paths[0])
        if len(paths) == 1:
            return base

        sums = {name: getattr(base, name).data.copy() for name in _PROJECTIONS}
        history = list(base.spike_history)
        for path in paths[1:]:
            other = Checkpoint.load(path)
            if not _same_connections(base, other):
                raise ValueError(
                    f"{path} holds a network with other connections than {paths[0]}; "
                    "only sessions of a substrate with the same sizes and seed can be merged"
                )
            for name in _PROJECTIONS:
                sums[name] += getattr(other, name).data
            history.extend(other.spike_history)
            base._total_steps += other._total_steps

        for name, total in sums.items():
            getattr(base, name).data[:] = total / len(paths)
        base._spike_history = history[-MAX_HISTORY:]
        return base


def _same_connections(one: IdentitySubstrate, other: IdentitySubstrate) -> bool:
    """Tell whether two substrates connect the same neurons, so that their weights correspond."""
    pairs = [(getattr(one, name), getattr(other, name)) for name in _PROJECTIONS]
    return all(
        np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
        for a, b in pairs
    )


def _restore_states(population: Any, states: dict[str, np.ndarray[Any, Any]]) -> None:
    """Write arrays of state variables back into the neurons of a population."""
    for i, neuron in enumerate(population.neurons):
        for variable, values in states.items():
            setattr(neuron, variable, float(values[i]))
    population._sync_voltages()
