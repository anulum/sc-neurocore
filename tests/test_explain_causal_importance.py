# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Causal importance of input neurons

"""The importance of an input neuron, measured by silencing it."""

from __future__ import annotations

from typing import Any
import numpy as np
from sc_neurocore.explain import (
    CausalImportance,
)
from tests.explain_support import (
    _make_spikes,
)


class TestCausalImportance:
    """Causal importance of input neurons."""

    def _run_fn(self, spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return spikes.sum(axis=0).astype(np.float64)

    def test_basic(self) -> None:
        """The importance map has one value per input neuron."""
        spikes = _make_spikes()
        ci = CausalImportance(run_fn=self._run_fn)
        result = ci.explain(spikes, output_neuron=0)
        assert result.importance_map.shape == (1, 8)
        assert result.method == "causal_importance"

    def test_active_neuron_important(self) -> None:
        """An active neuron matters at least as much as a silent one."""
        spikes = np.zeros((10, 4), dtype=np.int8)
        spikes[:, 0] = 1  # neuron 0 fires every step

        ci = CausalImportance(run_fn=self._run_fn)
        result = ci.explain(spikes, output_neuron=0)
        # Silencing neuron 0 causes biggest change
        assert result.importance_map[0, 0] >= result.importance_map[0, 1]

    def test_silent_neuron_unimportant(self) -> None:
        """A silent neuron has no importance."""
        spikes = np.zeros((10, 4), dtype=np.int8)
        spikes[:, 0] = 1

        ci = CausalImportance(run_fn=self._run_fn)
        result = ci.explain(spikes, output_neuron=0)
        # Neuron 2 never fires, silencing it changes nothing
        assert result.importance_map[0, 2] == 0.0

    def test_an_output_that_ignores_the_input(self) -> None:
        """Where silencing changes nothing no neuron has an importance."""
        ci = CausalImportance(run_fn=lambda spikes: np.ones(2))
        result = ci.explain(_make_spikes(), output_neuron=1)
        assert not result.importance_map.any()

    def test_scalar_output(self) -> None:
        """A scalar output still gives an importance per neuron."""

        def scalar_fn(s: np.ndarray[Any, Any]) -> Any:
            return np.float64(s.sum())

        spikes = _make_spikes(N=4)
        ci = CausalImportance(run_fn=scalar_fn)
        result = ci.explain(spikes, output_neuron=0)
        assert result.importance_map.shape == (1, 4)
