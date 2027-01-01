# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for SSGF audio mapping contracts

"""Contracts for SSGF small-N audio mapping fallback branches."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.audio.ssgf_engine import SSGFConfig, SSGFEngine


def test_ssgf_n2_mapping_uses_all_small_network_fallbacks() -> None:
    """Two oscillators leave every value at its fallback."""
    engine = SSGFEngine(SSGFConfig(N=2))

    engine.outer_step()
    mapping = engine.get_audio_mapping()

    assert mapping["binaural_hz"] == 10.0
    assert mapping["pulse_rate"] == 8.0
    assert mapping["spatial_angle"] == 0.0


def test_ssgf_n3_mapping_preserves_pulse_and_spatial_fallbacks() -> None:
    """Three oscillators are too few for the pulse and the angle."""
    engine = SSGFEngine(SSGFConfig(N=3))

    engine.outer_step()
    mapping = engine.get_audio_mapping()

    assert mapping["pulse_rate"] == 8.0
    assert mapping["spatial_angle"] == 0.0


def test_ssgf_n5_mapping_preserves_spatial_fallback() -> None:
    """Five oscillators are too few for the angle."""
    engine = SSGFEngine(SSGFConfig(N=5))

    engine.outer_step()
    mapping = engine.get_audio_mapping()

    assert mapping["spatial_angle"] == 0.0


def test_ssgf_coupling_follows_its_configuration() -> None:
    """The base and the decay of the coupling reach the oscillators."""
    plain = SSGFEngine(SSGFConfig(N=8))
    strong = SSGFEngine(SSGFConfig(N=8, K_base=0.9))
    short = SSGFEngine(SSGFConfig(N=8, K_alpha=2.0))
    assert strong.K[0, 5] == pytest.approx(2.0 * plain.K[0, 5])
    assert short.K[0, 5] == pytest.approx(0.45 * np.exp(-10.0))
    strong.outer_step()
    plain.outer_step()
    assert not np.array_equal(strong.theta, plain.theta)
