# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Guidance without an endpoint

"""Learn and process content without a configured model."""

from __future__ import annotations

import numpy as np

from sc_neurocore.quantum_cognition.gotm_brain import GOTMBrain


class TestGOTMBrainLLM:
    """Default guidance and threshold crossings in an emulated brain."""

    def test_fallback_directive(self) -> None:
        """An unconfigured brain stabilises regardless of installed modules."""
        brain = GOTMBrain(n_neurons=4)
        assert brain.get_learning_state()["has_llm"] is False
        assert brain.get_llm_guidance("a proof by induction") == "STABILIZE"

    def test_process_content(self) -> None:
        """The driven cells at both ends of a vector fire in index order."""
        brain = GOTMBrain(n_neurons=8, seed=42)
        vector = np.full(8, 0.5)
        vector[[0, 7]] = 10.0
        assert brain.process_content(vector, "FOCUS") == [0, 7]
        assert brain.get_learning_state()["total_spikes"] == 2
