# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM spike-prompt adapter tests

"""Validate spike summaries and their delivery to the local-LLM bridge."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMProvider,
    SpikePromptAdapter,
)
from tests.test_bridges.local_llm_support import local_model


def test_raster_summary_reports_density_and_top_neurons() -> None:
    """The summary states the size, the density and the most active neurons by their labels."""
    raster = np.array(
        [
            [1, 0, 1],
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 1],
        ],
        dtype=bool,
    )
    text = SpikePromptAdapter.raster_summary(raster, dt_ms=2.0, neuron_labels=["a", "b", "c"])
    assert "timesteps=4" in text
    assert "neurons=3" in text
    assert "density=" in text
    assert "- c:" in text


def test_raster_summary_rejects_non_matrix() -> None:
    """A raster needs one axis for time and one for neurons."""
    with pytest.raises(ValueError, match="shape"):
        SpikePromptAdapter.raster_summary(np.array([1, 0, 1], dtype=bool))


def test_analyse_spike_raster_forwards_summary() -> None:
    """The model receives the question together with the summary of the raster."""
    answer = {
        "model": "local-chat",
        "choices": [{"message": {"role": "assistant", "content": "analysis"}}],
        "usage": {},
    }
    raster = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
    with local_model(answer) as model:
        config = LocalLLMConfig(base_url=model.base_url, provider=LocalLLMProvider.CHAT_COMPLETIONS)
        result = LocalLLMBridge(config).analyse_spike_raster(
            raster, question="Describe this activity.", neuron_labels=["x", "y"]
        )
    assert result.text == "analysis"
    [prompt] = model.prompts
    assert prompt.startswith("Describe this activity.")
    assert SpikePromptAdapter.raster_summary(raster, neuron_labels=["x", "y"]) in prompt


def test_summarise_rates_handles_empty_input() -> None:
    """An empty rate vector yields an explicit no-neurons message."""
    assert SpikePromptAdapter.summarise_rates(np.zeros(0)) == "No neurons were provided."


def test_raster_summary_handles_empty_raster() -> None:
    """A raster with a zero-length axis is reported as empty."""
    assert SpikePromptAdapter.raster_summary(np.zeros((0, 3))) == "Empty spike raster."


def test_raster_summary_rejects_non_positive_dt() -> None:
    """A non-positive timestep is rejected because it yields a zero duration."""
    with pytest.raises(ValueError, match="dt_ms must be positive"):
        SpikePromptAdapter.raster_summary(np.ones((2, 3)), dt_ms=0.0)
