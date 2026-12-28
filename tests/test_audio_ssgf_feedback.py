# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The geometry of the SSGF engine follows the coherence it reaches

"""Check the learning of the geometry and the measured phase velocity against the dynamics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sc_neurocore.audio import SSGFConfig, SSGFEngine
from sc_neurocore.scpn.params import OMEGA_N

#: A cycle that is long enough for the geometry to move the phases, without learning.
CYCLE = SSGFConfig(N=6, z_dim=15, lr_z=0.0, sigma_g=0.8, micro_steps=40, dt=0.01)


def _second_step(config: SSGFConfig, index: int = 0, change: float = 0.0) -> SSGFEngine:
    """Return an engine before its second step, with one latent number changed.

    The first step still runs with the old geometry and takes the changed number over at its
    end. So engines that differ only in ``change`` have equal phases and equal noise.
    """
    engine = SSGFEngine(replace(config, lr_z=0.0))
    engine.z[index] += change
    engine.outer_step()
    return engine


def _learned_gradient(config: SSGFConfig) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """Return the gradient that the second step descends along."""
    engine = _second_step(config)
    before = engine.z.copy()
    engine.cfg.lr_z = 1.0
    engine.outer_step()
    gradient: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = before - engine.z
    return gradient


@pytest.mark.parametrize(
    "config",
    [
        CYCLE,
        replace(CYCLE, micro_steps=1),
        replace(CYCLE, z_dim=4),
        replace(CYCLE, z_dim=20),
        replace(CYCLE, seed=7, field_pressure=2.0, noise=0.0),
    ],
    ids=["cycle", "one-micro-step", "repeated-latent", "unused-latent", "field"],
)
def test_the_geometry_descends_along_the_cost_of_its_own_cycle(config: SSGFConfig) -> None:
    """The gradient is the change of the returned cost with each latent number."""
    width = 1e-5
    measured = [
        (
            _second_step(config, index, width).outer_step()
            - _second_step(config, index, -width).outer_step()
        )
        / (2.0 * width)
        for index in range(config.z_dim)
    ]
    assert _learned_gradient(config) == pytest.approx(measured, abs=1e-9)


def test_a_strongly_coupled_pair_keeps_the_exact_gradient() -> None:
    """A coupling far above the bend of the decoder follows the latent number one to one."""
    config = SSGFConfig(N=2, z_dim=1, lr_z=0.0, sigma_g=0.05, micro_steps=5, dt=0.01, noise=0.0)
    width = 1e-4
    costs = [_second_step(config, 0, 25.0 + side).outer_step() for side in (width, -width)]
    engine = _second_step(config, 0, 25.0)
    before = float(engine.z[0])
    engine.cfg.lr_z = 1.0
    engine.outer_step()
    assert engine.W[0, 1] == pytest.approx(engine.z[0], abs=1e-8)
    assert before - float(engine.z[0]) == pytest.approx((costs[0] - costs[1]) / (2 * width))


def test_learning_raises_the_coherence() -> None:
    """With the same phases and noise, the learning engine is the more coherent one."""
    config = replace(CYCLE, N=16, z_dim=120, sigma_g=0.05, micro_steps=20)

    def coherence(rate: float) -> float:
        """Return the mean coherence of the last hundred of three hundred steps."""
        engine = SSGFEngine(replace(config, lr_z=rate))
        reached = []
        for _ in range(300):
            engine.outer_step()
            reached.append(engine.R_global)
        return float(np.mean(reached[-100:]))

    assert coherence(20.0) > coherence(0.0) + 0.05


@pytest.mark.parametrize("micro_steps", [1, 10, 200])
@pytest.mark.parametrize(
    ("rate", "expected"),
    [(100.0, 100.0 / (2 * np.pi)), (-100.0, 100.0 / (2 * np.pi)), (1.0, 0.5), (300.0, 40.0)],
    ids=["forward", "backward", "below-the-range", "above-the-range"],
)
def test_the_binaural_frequency_is_the_turning_rate_of_the_second_oscillator(
    micro_steps: int, rate: float, expected: float
) -> None:
    """Without coupling, field and noise the oscillator turns at its own rate.

    The number of integration steps in a cycle does not change that, nor does the passage of
    the phase through a full turn: 200 steps are more than three turns.
    """
    engine = SSGFEngine(
        SSGFConfig(micro_steps=micro_steps, sigma_g=0.0, noise=0.0, field_pressure=0.0)
    )
    engine.K[:] = 0.0
    engine.omega[1] = rate
    for _ in range(400 // micro_steps):
        engine.outer_step()
        assert engine.get_audio_mapping()["binaural_hz"] == pytest.approx(expected, abs=5e-4)


def test_the_default_engine_turns_close_to_the_natural_frequency_of_its_layer() -> None:
    """The second layer turns at 40 Hz of its own, and the noise moves the rate about it."""
    engine = SSGFEngine()
    frequencies = []
    for _ in range(100):
        engine.outer_step()
        frequencies.append(float(engine.get_audio_mapping()["binaural_hz"]))
    assert OMEGA_N[1] / (2 * np.pi) == pytest.approx(40.0, abs=1e-3)
    assert min(frequencies) > 39.0
    assert 20 <= sum(frequency < 40.0 for frequency in frequencies) <= 80


def test_an_engine_that_has_not_run_or_does_not_move_has_no_velocity() -> None:
    """The lowest frequency stands for a phase at rest."""
    assert SSGFEngine().get_audio_mapping()["binaural_hz"] == 0.5
    still = SSGFEngine(SSGFConfig(micro_steps=0))
    still.outer_step()
    assert still.get_audio_mapping()["binaural_hz"] == 0.5
