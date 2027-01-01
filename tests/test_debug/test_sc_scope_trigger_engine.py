# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTriggerEngine from former test_sc_scope.py

"""Focused suite: TestTriggerEngine from former test_sc_scope.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.debug.sc_scope import (
    BitstreamSample,
    TriggerCondition,
    TriggerEngine,
    TriggerType,
)


class TestTriggerEngine:
    """Triggers on captured samples."""

    def test_density_above(self) -> None:
        """A density above the level fires one trigger."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.DENSITY_ABOVE, threshold=0.9, layer_id=0))
        # High density sample
        words = np.array([0xFFFF_FFFF] * 8, dtype=np.uint32)
        s = BitstreamSample(0, 0, 0, words)
        events = te.evaluate(s)
        assert len(events) == 1
        assert events[0].trigger_type == TriggerType.DENSITY_ABOVE

    def test_density_below(self) -> None:
        """A density below the level fires one trigger."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.DENSITY_BELOW, threshold=0.1, layer_id=0))
        words = np.array([0] * 8, dtype=np.uint32)
        s = BitstreamSample(0, 0, 0, words)
        events = te.evaluate(s)
        assert len(events) == 1

    def test_no_trigger_when_disabled(self) -> None:
        """A disabled trigger never fires."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.DENSITY_ABOVE, enabled=False))
        words = np.array([0xFFFF_FFFF] * 8, dtype=np.uint32)
        s = BitstreamSample(0, 0, 0, words)
        assert len(te.evaluate(s)) == 0

    def test_wrong_layer_skipped(self) -> None:
        """A trigger ignores samples from other layers."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.DENSITY_ABOVE, threshold=0.5, layer_id=1))
        words = np.array([0xFFFF_FFFF] * 8, dtype=np.uint32)
        s = BitstreamSample(0, layer_id=0, neuron_id=0, words=words)
        assert len(te.evaluate(s)) == 0

    def test_event_count(self) -> None:
        """Fired triggers are counted."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.SPIKE_DETECTED, layer_id=0))
        rng = np.random.default_rng(42)
        for i in range(5):
            words = rng.integers(1, 0xFFFF_FFFF, size=4, dtype=np.uint32)
            s = BitstreamSample(i * 100, 0, 0, words)
            te.evaluate(s)
        assert te.event_count > 0

    def test_clear(self) -> None:
        """Clearing forgets every fired event."""
        te = TriggerEngine()
        te.add_trigger(TriggerCondition(TriggerType.SPIKE_DETECTED, layer_id=0))
        words = np.array([0xFFFF_FFFF] * 4, dtype=np.uint32)
        te.evaluate(BitstreamSample(0, 0, 0, words))
        te.clear()
        assert te.event_count == 0

    def test_correlation_with_another_layer(self) -> None:
        """Equal streams fire, opposite ones and those without a partner do not."""
        te = TriggerEngine()
        te.add_trigger(
            TriggerCondition(TriggerType.SCC_ABOVE, threshold=0.9, layer_id=1, other_layer_id=0)
        )
        words = np.array([0x0F0F_0F0F, 0x3333_3333], dtype=np.uint32)
        assert te.evaluate(BitstreamSample(0, 1, 0, words)) == []
        te.evaluate(BitstreamSample(1, 0, 0, words))
        (event,) = te.evaluate(BitstreamSample(2, 1, 0, words))
        assert (event.measured_value, event.threshold) == (1.0, 0.9)
        assert te.evaluate(BitstreamSample(3, 1, 0, ~words)) == []
        assert te.evaluate(BitstreamSample(4, 1, 0, words[:1])) == []

    @pytest.mark.parametrize("other", [None, 2])
    def test_a_correlation_needs_another_layer(self, other: int | None) -> None:
        """A trigger that could never fire is refused."""
        condition = TriggerCondition(TriggerType.SCC_ABOVE, layer_id=2, other_layer_id=other)
        with pytest.raises(ValueError, match="other_layer_id"):
            TriggerEngine().add_trigger(condition)
