# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestNaturalLanguageExplainer from former test_explainability.py

"""Focused suite: TestNaturalLanguageExplainer from former test_explainability.py."""

from __future__ import annotations


import numpy as np
from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMProvider,
)
from sc_neurocore.explainability.explainability import (
    CausalAttribution,
    NaturalLanguageExplainer,
    SensitivityResult,
    SpikeDecision,
    SpikeDecisionTree,
)
from tests.test_bridges.local_llm_support import local_model


class TestNaturalLanguageExplainer:
    """Plain-language explanations of spike decisions."""

    def test_explain_spike(self) -> None:
        """A spike is explained with the neuron and its SCC."""
        tree = SpikeDecisionTree()
        bs = np.ones(100, dtype=np.uint8)
        node = tree.add_decision(
            "n0", bs, threshold=50, scc=0.3, contributing_neurons=["in_a", "in_b"]
        )
        text = NaturalLanguageExplainer.explain_node(node)
        assert "fired" in text
        assert "n0" in text
        assert "SCC" in text
        assert "in_a" in text

    def test_explain_no_spike(self) -> None:
        """A silent neuron is explained as not firing."""
        tree = SpikeDecisionTree()
        bs = np.zeros(100, dtype=np.uint8)
        node = tree.add_decision("n0", bs, threshold=50)
        text = NaturalLanguageExplainer.explain_node(node)
        assert "NOT" in text

    def test_explain_attribution(self) -> None:
        """An attribution names the output and its contributor."""
        attr = CausalAttribution("out", {"a": 80.0, "b": 20.0}, 100.0)
        text = NaturalLanguageExplainer.explain_attribution(attr)
        assert "out" in text
        assert "a" in text

    def test_explain_sensitivity_robust(self) -> None:
        """A decision no perturbation flips is called robust."""
        results = [
            SensitivityResult("n0", 50, 49, SpikeDecision.SPIKE, SpikeDecision.SPIKE, False),
            SensitivityResult("n0", 50, 51, SpikeDecision.SPIKE, SpikeDecision.SPIKE, False),
        ]
        text = NaturalLanguageExplainer.explain_sensitivity(results)
        assert "robust" in text

    def test_explain_sensitivity_flip(self) -> None:
        """A decision a perturbation flips is called out."""
        results = [
            SensitivityResult("n0", 50, 51, SpikeDecision.SPIKE, SpikeDecision.NO_SPIKE, True),
        ]
        text = NaturalLanguageExplainer.explain_sensitivity(results)
        assert "flip" in text

    def test_explain_node_with_local_llm(self) -> None:
        """A local model rewrites a node's base explanation."""
        tree = SpikeDecisionTree()
        bs = np.ones(100, dtype=np.uint8)
        node = tree.add_decision("n0", bs, threshold=50)
        with local_model({"choices": [{"message": {"content": "Local rewrite"}}]}) as model:
            config = LocalLLMConfig(
                base_url=model.base_url, provider=LocalLLMProvider.CHAT_COMPLETIONS
            )
            text = NaturalLanguageExplainer.explain_node_with_local_llm(
                node, bridge=LocalLLMBridge(config)
            )
        [prompt] = model.prompts
        assert "Base explanation:" in prompt
        assert text == "Local rewrite"
