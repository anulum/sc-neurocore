# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Parity of the plastic synapses in Python and in the engine

"""The synapses of the engine give the same values as the Python ones for the same spikes."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.synapses import (
    DopamineStdpSynapse,
    ShortTermPlasticitySynapse,
    TripletSTDP,
)
from tests.engine_requirement import require_engine

engine = require_engine()


@pytest.mark.parametrize("kind", ["depressing", "facilitating"])
def test_short_term_plasticity_agrees(kind: str) -> None:
    """Both presets give the same current, resources and release probability at every step."""
    native = getattr(engine.RustShortTermPlasticitySynapse, kind)()
    model = getattr(ShortTermPlasticitySynapse, f"new_{kind}")()
    for spike in np.random.default_rng(1).random(400) < 0.1:
        assert native.step(bool(spike)) == pytest.approx(model.step(bool(spike)), abs=1e-12)
        state = native.get_state()
        assert state["x"] == pytest.approx(model.x, abs=1e-12)
        assert state["u"] == pytest.approx(model.u, abs=1e-12)
    assert model.x < 1.0


def test_dopamine_stdp_agrees() -> None:
    """Weight, eligibility and dopamine agree under random spikes and rewards."""
    rng = np.random.default_rng(2)
    native, model = engine.RustDopamineStdpSynapse(), DopamineStdpSynapse()
    for pre, post, reward in rng.random((400, 3)):
        spikes = bool(pre < 0.2), bool(post < 0.2)
        native.step(*spikes, 0.1 * reward)
        model.step(*spikes, 0.1 * reward)
        assert native.weight == pytest.approx(model.weight, abs=1e-12)
        assert native.eligibility == pytest.approx(model.eligibility, abs=1e-12)
        assert native.dopamine == pytest.approx(model.dopamine, abs=1e-12)
    assert model.weight != 0.5


def test_triplet_stdp_agrees() -> None:
    """The triplet rule moves the weight by the same constants of the visual cortex."""
    rng = np.random.default_rng(3)
    native, model = engine.RustTripletStdpSynapse(), TripletSTDP()
    for pre, post in rng.random((400, 2)):
        spikes = bool(pre < 0.1), bool(post < 0.1)
        native.step(*spikes)
        model.step(*spikes)
        assert native.weight == pytest.approx(model.weight, abs=1e-12)
    assert model.weight != 0.5
