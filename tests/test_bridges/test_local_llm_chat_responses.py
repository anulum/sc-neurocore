# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM chat response parsing tests

"""Validate Ollama and chat-completions requests and the parsing of their responses."""

from __future__ import annotations

import pytest

from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMError,
    LocalLLMProvider,
)
from tests.test_bridges.local_llm_support import local_model


def test_chat_ollama_parses_response() -> None:
    """An Ollama server is asked at its own path, and its answer and counts are returned."""
    answer = {
        "model": "local-ollama",
        "message": {"role": "assistant", "content": "local answer"},
        "prompt_eval_count": 17,
        "eval_count": 9,
        "done_reason": "stop",
    }
    with local_model(answer) as model:
        config = LocalLLMConfig(
            base_url=model.base_url, provider=LocalLLMProvider.OLLAMA, model="local-ollama"
        )
        result = LocalLLMBridge(config).chat("hello")
    [(path, asked)] = model.requests
    assert path == "/api/chat"
    assert asked["model"] == "local-ollama"
    assert asked["stream"] is False
    assert model.prompts == ["hello"]
    assert result.text == "local answer"
    assert result.model == "local-ollama"
    assert result.finish_reason == "stop"
    assert (result.prompt_tokens, result.completion_tokens) == (17, 9)


def test_chat_completions_parses_response() -> None:
    """A chat-completions server is asked at its own path, and its answer and usage are returned."""
    answer = {
        "model": "local-chat",
        "choices": [
            {
                "message": {"role": "assistant", "content": "compat answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 21, "completion_tokens": 11},
    }
    with local_model(answer) as model:
        config = LocalLLMConfig(
            base_url=model.base_url, provider=LocalLLMProvider.CHAT_COMPLETIONS, model="local-chat"
        )
        result = LocalLLMBridge(config).chat("hello")
    [(path, asked)] = model.requests
    assert path == "/v1/chat/completions"
    assert asked["model"] == "local-chat"
    assert model.prompts == ["hello"]
    assert result.text == "compat answer"
    assert result.model == "local-chat"
    assert (result.prompt_tokens, result.completion_tokens) == (21, 11)


def test_chat_rejects_malformed_response() -> None:
    """An Ollama answer without a message is refused."""
    with local_model({"model": "broken"}) as model:
        config = LocalLLMConfig(base_url=model.base_url, provider=LocalLLMProvider.OLLAMA)
        with pytest.raises(LocalLLMError, match="message.content"):
            LocalLLMBridge(config).chat("hello")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"choices": []}, "missing choices"),
        ({"choices": [123]}, "choice is malformed"),
        ({"choices": [{"finish_reason": "stop"}]}, "missing choices\\[0\\].message.content"),
    ],
)
def test_chat_completions_rejects_malformed_choices(raw: dict[str, object], match: str) -> None:
    """The chat-completions parser rejects missing, malformed and contentless choices."""
    with local_model(raw) as model:
        config = LocalLLMConfig(base_url=model.base_url, provider=LocalLLMProvider.CHAT_COMPLETIONS)
        with pytest.raises(LocalLLMError, match=match):
            LocalLLMBridge(config).chat("hello")
