# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The identity substrate uses all its projections and survives a restore

"""The identity substrate's step and checkpoint on real networks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.identity import Checkpoint, IdentitySubstrate

_PROJECTIONS = {
    "proj_ee": "cortical",
    "proj_ei": "inhibitory",
    "proj_ie": "cortical",
    "proj_em": "memory",
    "proj_me": "cortical",
    "proj_ii": "inhibitory",
}


def _states(substrate: IdentitySubstrate, name: str) -> list[dict[str, object]]:
    """Return everything the neurons of a population hold.

    Parameters
    ----------
    substrate : IdentitySubstrate
        The substrate.
    name : str
        The population's attribute.

    Returns
    -------
    list[dict[str, object]]
        The attributes of each neuron.
    """
    return [dict(vars(neuron)) for neuron in getattr(substrate, name).neurons]


@pytest.mark.parametrize(("projection", "target"), _PROJECTIONS.items())
def test_each_projection_moves_its_target(projection: str, target: str) -> None:
    """The spikes of one step change the target in the next, for all six projections."""
    after = []
    for scale in (1.0, 0.0):
        substrate = IdentitySubstrate(20, 8, 5, seed=3)
        getattr(substrate, projection).data[:] *= scale
        populations = (substrate.cortical, substrate.inhibitory, substrate.memory)
        fired = {population: np.ones(population.n, dtype=np.int8) for population in populations}
        substrate.network.continue_from(1, 0.001, fired)
        substrate.step()
        after.append(_states(substrate, target))
    assert after[0] != after[1]


def test_a_restored_substrate_continues_as_the_saved_one(tmp_path: Path) -> None:
    """The same input gives the same spikes, neuron states and weights after a restore."""
    rng = np.random.default_rng(0)
    substrate = IdentitySubstrate(20, 8, 5, seed=1)
    substrate.run(0.06, stimuli_sequence=rng.uniform(5, 15, (60, 20)))
    path = str(tmp_path / "state.npz")
    Checkpoint.save(substrate, path)
    restored = Checkpoint.load(path)
    later = rng.uniform(5, 15, (80, 20))
    spikes = substrate.run(0.08, stimuli_sequence=later)
    assert spikes.any()
    np.testing.assert_array_equal(restored.run(0.08, stimuli_sequence=later), spikes)
    for name in ("cortical", "inhibitory", "memory"):
        assert _states(restored, name) == _states(substrate, name)
    np.testing.assert_array_equal(restored.ee_weights, substrate.ee_weights)
    assert restored.network.elapsed_steps == substrate.network.elapsed_steps == 140


def test_a_file_of_an_earlier_version_keeps_its_weights_and_starts_from_rest(
    tmp_path: Path,
) -> None:
    """The old file stored only voltages, which are no complete state."""
    substrate = IdentitySubstrate(20, 8, 5, seed=1)
    substrate.run(0.03, stimuli_sequence=np.full((30, 20), 12.0))
    substrate.proj_me.data[:] *= 3.0
    new, old = str(tmp_path / "new.npz"), str(tmp_path / "old.npz")
    Checkpoint.save(substrate, new)
    with np.load(new) as data:
        kept = {
            key: data[key]
            for key in data
            if key != "clock" and not key.startswith(("cortical_", "inhibitory_", "memory_"))
        }
    for name in ("cortical", "inhibitory", "memory"):
        kept[f"{name}_v"] = getattr(substrate, name).voltages.copy()
    np.savez_compressed(old, **kept)
    with pytest.warns(UserWarning, match="without the complete neuron states"):
        restored = Checkpoint.load(old)
    np.testing.assert_array_equal(restored.proj_me.data, substrate.proj_me.data)
    np.testing.assert_array_equal(restored.ee_weights, substrate.ee_weights)
    assert len(restored.spike_history) == 30
    fresh = IdentitySubstrate(20, 8, 5, seed=1)
    for name in ("cortical", "inhibitory", "memory"):
        assert _states(restored, name) == _states(fresh, name)


def test_a_step_refuses_too_many_currents_and_another_timestep() -> None:
    """Input that has no neuron, or a second time index, is an error."""
    substrate = IdentitySubstrate(8, 2, 2)
    with pytest.raises(ValueError, match="9 currents for 8 neurons"):
        substrate.step(np.ones(9))
    substrate.step(np.ones(2))
    with pytest.raises(ValueError, match="continuing at dt=0.002"):
        substrate.step(dt=0.002)
