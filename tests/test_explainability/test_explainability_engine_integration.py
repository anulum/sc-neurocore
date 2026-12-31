# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEngineIntegration from former test_explainability.py

"""Focused suite: TestEngineIntegration from former test_explainability.py."""

from __future__ import annotations


from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMProvider,
)
from sc_neurocore.explainability.explainability import (
    ExplainabilityEngine,
)
from tests.test_bridges.local_llm_support import local_model


class TestEngineIntegration:
    """The explainability engine's integrated trackers."""

    def test_temporal_tracking(self) -> None:
        """The engine records each timestep."""
        engine = ExplainabilityEngine(seed=0xACE1)
        engine.explain_spike("n0", 32768, 64, 20, timestep=0)
        engine.explain_spike("n1", 32768, 64, 20, timestep=1)
        assert engine.temporal.num_timesteps == 2

    def test_multi_layer_tracking(self) -> None:
        """The engine records each layer."""
        engine = ExplainabilityEngine(seed=0xACE1)
        engine.explain_spike("n0", 32768, 64, 20, layer_id="L1")
        engine.explain_spike("n1", 32768, 64, 20, layer_id="L2")
        assert len(engine.multi_layer.layer_ids) == 2

    def test_symbolic_path_tracking(self) -> None:
        """The engine records the symbolic path."""
        engine = ExplainabilityEngine(seed=0xACE1)
        engine.explain_spike("n0", 32768, 64, 20)
        assert engine.symbolic.length == 1

    def test_explain_spike_with_local_llm(self) -> None:
        """A local model rewrites the base explanation of a spike."""
        engine = ExplainabilityEngine(seed=0xACE1)
        answer = {"choices": [{"message": {"content": "Enhanced local explanation"}}]}
        with local_model(answer) as model:
            config = LocalLLMConfig(
                base_url=model.base_url, provider=LocalLLMProvider.CHAT_COMPLETIONS
            )
            node, text = engine.explain_spike_with_local_llm(
                "n0",
                32768,
                64,
                20,
                bridge=LocalLLMBridge(config),
            )
        [prompt] = model.prompts
        assert "Base explanation:" in prompt
        assert node.neuron_id == "n0"
        assert text == "Enhanced local explanation"
        lst = engine.symbolic.to_list()
        assert "popcount" in lst[0]["reason"]

    def test_to_dict_has_all_fields(self) -> None:
        """A decision node exports its SCC influence, margin and confidence."""
        engine = ExplainabilityEngine(seed=0xACE1)
        engine.explain_spike(
            "n0", 32768, 64, 20, scc=0.2, layer_id="L1", timestep=3, contributing_neurons=["src0"]
        )
        d = engine.tree.to_dict()
        assert "scc_influence" in d
        assert "margin" in d
        assert "confidence" in d
        assert "timestep" in d
        assert "layer_id" in d
        assert "contributing_neurons" in d
