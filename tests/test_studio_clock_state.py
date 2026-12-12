# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio state observation across simulation boundaries

"""Verify full-state comparisons and evidence limits with actual model instances."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.neurons.models.amari_field import AmariNeuralField
from sc_neurocore.neuro_symbolic.predictive_coding import Hypervector
from sc_neurocore.studio.state_layout import (
    StateObservationError,
    attribute_fingerprints,
    declared_state,
    observe_layout,
    snapshot,
    undeclared_mutations,
)


def test_a_local_drive_at_the_far_end_of_the_field_cannot_disappear() -> None:
    """Two updates differing only in the final sample must yield distinct state evidence."""
    control = AmariNeuralField(n=320)
    driven = AmariNeuralField(n=320)
    impulse = np.zeros(control.n)
    control.step(impulse)
    impulse[-1] = 1.0
    driven.step(impulse)
    assert control.u is not None and driven.u is not None
    np.testing.assert_array_equal(control.u[:-1], driven.u[:-1])
    assert control.u[-1] != driven.u[-1]
    assert attribute_fingerprints(control)["u"] != attribute_fingerprints(driven)["u"]


def test_a_partial_field_snapshot_must_not_be_certified_as_complete() -> None:
    """A replay must retain a missing initial state and reject a damaged vector."""
    field = AmariNeuralField()
    layout = observe_layout(
        field, *declared_state("AmariNeuralField"), n_steps=2, element_budget=10000
    )
    assert layout.complete
    initial = snapshot(field, layout)
    field.step(0.25)
    final = snapshot(field, layout)
    assert not np.array_equal(initial["u"], final["u"])
    note = "initial vector unavailable"
    limited = layout.with_custody_notes([note]).to_public_dict()
    assert limited["complete"] is False
    assert limited["incomplete_reasons"] == [note]
    with pytest.raises(StateObservationError, match="disappeared"):
        snapshot({}, layout)
    with pytest.raises(StateObservationError, match="no longer a vector"):
        snapshot({"u": 0.0}, layout)


def test_unregistered_packed_state_reports_a_changed_or_lost_buffer() -> None:
    """XOR binding changes the packed words but preserves their dimensionality."""
    vector = Hypervector.zeros(dim=130)
    source, profile, state = declared_state(type(vector).__name__)
    layout = observe_layout(vector, source, profile, state, n_steps=1, element_budget=130)
    assert not layout.complete
    before = attribute_fingerprints(vector)
    mask = Hypervector.random(7, dim=130)
    bound = vector.bind(mask)
    assert undeclared_mutations(before, attribute_fingerprints(bound), layout) == ("data",)
    restored = bound.bind(mask)
    assert attribute_fingerprints(restored) == before
    del restored.data
    assert undeclared_mutations(before, attribute_fingerprints(restored), layout) == ("data",)
