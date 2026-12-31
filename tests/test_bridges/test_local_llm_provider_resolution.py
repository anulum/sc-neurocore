# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM provider resolution tests

"""Validate automatic provider selection and endpoint resolution."""

from __future__ import annotations

from pathlib import Path


from sc_neurocore.bridges.local_llm import (
    LocalLLMConfig,
    LocalLLMProvider,
)
from tests.studio_linked_installation import changed_installation, run_in_installation


def test_auto_provider_prefers_ollama_for_default_port() -> None:
    """The default address belongs to Ollama, and AUTO resolves to it."""
    config = LocalLLMConfig()
    assert config.resolved_provider() is LocalLLMProvider.OLLAMA


def test_auto_provider_falls_back_to_chat_completions_for_generic_host() -> None:
    """A non-Ollama base URL resolves AUTO to the chat-completions provider."""
    config = LocalLLMConfig(base_url="http://localhost:8000", provider=LocalLLMProvider.AUTO)

    assert config.resolved_provider() is LocalLLMProvider.CHAT_COMPLETIONS


def test_endpoint_rejects_unresolved_provider(tmp_path: Path) -> None:
    """A configuration that leaves AUTO unresolved is refused before anything is sent."""
    fault = "LocalLLMConfig.resolved_provider = lambda self: LocalLLMProvider.AUTO\n"
    source = changed_installation(tmp_path, "bridges/local_llm.py", fault)
    script = """
import json
from sc_neurocore.bridges.local_llm import LocalLLMBridge, LocalLLMConfig, LocalLLMError
try:
    LocalLLMBridge(LocalLLMConfig()).chat("hello")
except LocalLLMError as error:
    print(json.dumps({"refused": str(error)}))
"""
    assert run_in_installation(source, script) == {"refused": "Unsupported provider: auto"}
