# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM HTTP transport tests

"""Validate loopback transport policy and HTTP failure translation."""

from __future__ import annotations

import socket

import pytest

from sc_neurocore.bridges.local_llm import (
    LocalLLMBridge,
    LocalLLMConfig,
    LocalLLMError,
    LocalLLMProvider,
)
from tests.test_bridges.local_llm_support import local_model


def _ollama(base_url: str) -> LocalLLMBridge:
    """Return a bridge to an Ollama server at an address."""
    return LocalLLMBridge(LocalLLMConfig(base_url=base_url, provider=LocalLLMProvider.OLLAMA))


def test_a_model_that_never_answers_raises_local_error() -> None:
    """A model that takes the connection and does not answer in time is an error of the bridge."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        config = LocalLLMConfig(
            base_url=f"http://127.0.0.1:{silent.getsockname()[1]}",
            provider=LocalLLMProvider.OLLAMA,
            timeout_sec=0.2,  # expires: the server never answers
        )
        with pytest.raises(LocalLLMError, match="timed out"):
            LocalLLMBridge(config).chat("hello")


def test_a_non_http_scheme_is_rejected() -> None:
    """An address that is no HTTP address is refused."""
    config = LocalLLMConfig(
        base_url="file:///tmp/local-model.sock", provider=LocalLLMProvider.CHAT_COMPLETIONS
    )
    with pytest.raises(LocalLLMError, match="http or https"):
        LocalLLMBridge(config).chat("hello")


def test_a_non_loopback_host_is_rejected() -> None:
    """A model on another machine is refused."""
    with pytest.raises(LocalLLMError, match="loopback-local"):
        _ollama("http://10.0.0.5:11434").chat("hello")


def test_a_successful_answer_is_returned_as_the_decoded_object() -> None:
    """The result keeps the whole JSON object that the server sent."""
    with local_model({"message": {"content": "ok"}}) as model:
        result = _ollama(model.base_url).chat("hello")
    assert result.raw == {"message": {"content": "ok"}}


def test_an_http_error_carries_the_answer_of_the_server() -> None:
    """A failed request is reported with its status and what the server said."""
    with (
        local_model(b"server detail", status=500) as model,
        pytest.raises(LocalLLMError, match="HTTP error 500: server detail"),
    ):
        _ollama(model.base_url).chat("hello")


def test_a_refused_connection_is_an_unavailable_endpoint() -> None:
    """A port that is taken and does not listen refuses the connection."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        with pytest.raises(LocalLLMError, match="endpoint unavailable: .*refused"):
            _ollama(f"http://127.0.0.1:{taken.getsockname()[1]}").chat("hello")


@pytest.mark.parametrize(
    ("body", "reason"), [(b"not json", "invalid JSON"), (b"[1, 2, 3]", "non-object JSON")]
)
def test_an_answer_that_is_no_json_object_is_rejected(body: bytes, reason: str) -> None:
    """Text that is no JSON and JSON that is no object are both refused."""
    with local_model(body) as model, pytest.raises(LocalLLMError, match=reason):
        _ollama(model.base_url).chat("hello")
