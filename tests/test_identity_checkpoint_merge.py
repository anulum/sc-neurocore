# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Merging the saved sessions of one identity substrate

"""`Checkpoint.merge` averages the sessions of one network and refuses another network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.identity import Checkpoint, IdentitySubstrate

_PROJECTIONS = ("proj_ee", "proj_ei", "proj_ie", "proj_em", "proj_me", "proj_ii")


def _session(path: Path, steps: int, scale: float, **network: int) -> tuple[str, IdentitySubstrate]:
    """Run a driven substrate, scale its weights and save it.

    Parameters
    ----------
    path : Path
        The file to write.
    steps : int
        Timesteps to run.
    scale : float
        Factor on every weight, so that sessions differ in all projections.
    **network : int
        Sizes and seed that differ from the usual ones.

    Returns
    -------
    tuple[str, IdentitySubstrate]
        The path as text, and the substrate that was saved.
    """
    sizes = {"n_cortical": 20, "n_inhibitory": 8, "n_memory": 5, "seed": 1} | network
    substrate = IdentitySubstrate(**sizes)
    drive = np.random.default_rng(steps).uniform(5, 15, (steps, substrate.n_cortical))
    substrate.run(steps * 0.001, stimuli_sequence=drive)
    for name in _PROJECTIONS:
        getattr(substrate, name).data[:] *= scale
    Checkpoint.save(substrate, str(path))
    return str(path), substrate


def test_sessions_of_one_network_are_averaged_and_joined(tmp_path: Path) -> None:
    """Weights are the mean of all files, histories follow each other, and steps add up."""
    saved = [_session(tmp_path / f"{n}.npz", n, scale) for n, scale in ((20, 1), (30, 2), (10, 6))]
    merged = Checkpoint.merge([path for path, _ in saved])
    for name in _PROJECTIONS:
        weights = [getattr(substrate, name).data for _, substrate in saved]
        np.testing.assert_allclose(getattr(merged, name).data, np.mean(weights, axis=0))
    joined = [step for _, substrate in saved for step in substrate.spike_history]
    np.testing.assert_array_equal(merged.spike_history, joined)
    assert merged.extract_state()["total_steps"] == 60


@pytest.mark.parametrize("other", [{"seed": 2}, {"n_memory": 6}])
def test_another_network_is_refused(other: dict[str, int], tmp_path: Path) -> None:
    """Weights of another network belong to other synapses and have no mean with these."""
    first, _ = _session(tmp_path / "first.npz", 5, 1.0)
    second, _ = _session(tmp_path / "second.npz", 5, 1.0, **other)
    with pytest.raises(ValueError, match="other connections than .*first.npz"):
        Checkpoint.merge([first, second])
