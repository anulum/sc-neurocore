# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN datastream generation contracts

"""Shape, bounds and refusals of the generated datastream of the sixteen layers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.scpn import generate_scpn_datastream
from tests.studio_linked_installation import changed_installation, run_in_installation

_NO_COUPLING = """
def build_knm_matrix(n_layers=N_LAYERS):
    return np.zeros((n_layers, n_layers))
"""

_GENERATE = """
import json
from sc_neurocore.scpn import generate_scpn_datastream
stream = generate_scpn_datastream(n_steps=3, seed=4)
print(json.dumps({
    "largest_coupling": float(abs(stream.knm).max()),
    "shape": list(stream.probabilities.shape),
    "within_bounds": bool(((stream.probabilities >= 0) & (stream.probabilities <= 1)).all()),
}))
"""


def test_generated_stream_has_canonical_shape_and_metadata() -> None:
    """Sixteen layers with a symmetric coupling, no self-coupling and binary spikes."""
    stream = generate_scpn_datastream(n_steps=12, dt_s=0.02, seed=11)

    assert stream.n_steps == 12
    assert stream.n_layers == 16
    assert stream.probabilities.shape == (12, 16)
    assert stream.spike_train.shape == (12, 16)
    assert stream.omega_rad_s.shape == (16,)
    assert stream.knm.shape == (16, 16)
    assert np.allclose(stream.knm, stream.knm.T)
    assert np.allclose(np.diag(stream.knm), 0.0)
    assert set(np.unique(stream.spike_train)).issubset({0, 1})


def test_rotation_angles_match_quantum_bridge_convention() -> None:
    """The angle of a layer is its firing rate times pi."""
    stream = generate_scpn_datastream(n_steps=20, seed=7)
    expected = stream.spike_train.mean(axis=0) * np.pi

    np.testing.assert_allclose(stream.rotation_angles_rad, expected, atol=1e-12)
    assert np.all((stream.rotation_angles_rad >= 0.0) & (stream.rotation_angles_rad <= np.pi))


def test_quantum_amplitudes_obey_born_rule() -> None:
    """The squared amplitudes of a layer are its firing rate and the rest to one."""
    stream = generate_scpn_datastream(n_steps=24, seed=9)
    amplitudes = stream.quantum_amplitudes

    assert amplitudes.shape == (16, 2)
    recovered = amplitudes[:, 1] ** 2
    np.testing.assert_allclose(recovered, stream.firing_rates, atol=1e-12)
    np.testing.assert_allclose(np.sum(amplitudes**2, axis=1), 1.0, atol=1e-12)


def test_generation_rejects_invalid_probability_bounds() -> None:
    """The bounds of the spike probability are ordered and lie between zero and one."""
    with pytest.raises(ValueError, match="spike_floor"):
        generate_scpn_datastream(spike_floor=0.5, spike_ceiling=0.5)

    with pytest.raises(ValueError, match="spike_floor"):
        generate_scpn_datastream(spike_floor=-0.1, spike_ceiling=0.9)

    with pytest.raises(ValueError, match="spike_floor"):
        generate_scpn_datastream(spike_floor=0.1, spike_ceiling=1.1)


def test_generation_handles_zero_coupling_span(tmp_path: Path) -> None:
    """A coupling matrix without a spread leaves the rates without a coupling bias."""
    source = changed_installation(tmp_path, "scpn/params.py", _NO_COUPLING)
    answer = run_in_installation(source, _GENERATE)
    assert answer == {"largest_coupling": 0.0, "shape": [3, 16], "within_bounds": True}


def test_generation_rejects_invalid_window() -> None:
    """A stream needs at least one step and a positive step length."""
    with pytest.raises(ValueError, match="n_steps"):
        generate_scpn_datastream(n_steps=0)

    with pytest.raises(ValueError, match="dt_s"):
        generate_scpn_datastream(dt_s=0.0)
