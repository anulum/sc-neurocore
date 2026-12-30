# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Aggregate coverage edge contracts

"""Close genuine public and foreign-boundary branches in the aggregate gate."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

import pytest


def test_gotm_brain_import_detects_local_llm_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optional GOTM adapter advertises availability when both symbols exist."""
    module = importlib.import_module("sc_neurocore.quantum_cognition.gotm_brain")
    fake = ModuleType("llm")
    fake.Endpoint = object
    fake.chat = lambda *_args, **_kwargs: "ok"
    monkeypatch.setitem(sys.modules, "llm", fake)
    reloaded = importlib.reload(module)
    assert reloaded.HAS_LLM is True
    monkeypatch.undo()
    importlib.reload(reloaded)
