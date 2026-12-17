# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum cognition import path and local language-model adapter

"""Hold the quantum cognition package to an unchanged import path.

Each case starts a fresh interpreter, as an installation would, with a real
``llm`` module written to disk. A collection root that only names the module's
folder must not make it importable; a caller that puts the folder on its own
path gets the adapter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
_LLM = (
    '"""Local language-model adapter written by the import-path tests."""\n'
    "\n"
    "\n"
    "class Endpoint:\n"
    '    """Endpoint that keeps the requested model name."""\n'
    "\n"
    "    def __init__(self, model=None):\n"
    "        self.model = model\n"
    "\n"
    "\n"
    "def chat(prompt, **kwargs):\n"
    '    """Return one directive for any prompt."""\n'
    '    return "focus."\n'
)
_PROBE = (
    "import json, sys\n"
    "before = list(sys.path)\n"
    "import sc_neurocore.quantum_cognition\n"
    "from sc_neurocore.quantum_cognition import gotm_brain\n"
    "from sc_neurocore.quantum_cognition.__main__ import _make_llm_endpoint\n"
    "endpoint = _make_llm_endpoint('local-model')\n"
    "print(json.dumps({'unchanged': sys.path == before, 'has_llm': gotm_brain.HAS_LLM,\n"
    "    'llm_loaded': 'llm' in sys.modules, 'model': getattr(endpoint, 'model', None)}))\n"
)


def _run(script: str, cwd: Path, **environment: str) -> dict[str, Any]:
    """Run one probe in a fresh interpreter and return its JSON line."""
    env = dict(os.environ, **environment)
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
    return payload


@pytest.fixture
def collection(tmp_path: Path) -> Path:
    """Lay out a collection root whose agentic-shared folder holds an ``llm`` module."""
    shared = tmp_path / "collection" / "agentic-shared"
    shared.mkdir(parents=True)
    (shared / "llm.py").write_text(_LLM, encoding="utf-8")
    return shared.parent


def test_a_collection_root_alone_does_not_make_the_adapter_importable(
    collection: Path, tmp_path: Path
) -> None:
    """Naming the collection root adds nothing to the path and loads no ``llm`` module."""
    seen = _run(
        _PROBE, tmp_path, PYTHONPATH=str(_SOURCE_ROOT), SC_NEUROCORE_GOTM_ROOT=str(collection)
    )
    assert seen == {"unchanged": True, "has_llm": False, "llm_loaded": False, "model": None}


def test_a_caller_that_provides_the_adapter_gets_local_guidance(
    collection: Path, tmp_path: Path
) -> None:
    """With the adapter on the caller's own path, the brain and the CLI use it unchanged."""
    path = os.pathsep.join([str(_SOURCE_ROOT), str(collection / "agentic-shared")])
    seen = _run(_PROBE, tmp_path, PYTHONPATH=path)
    assert seen == {"unchanged": True, "has_llm": True, "llm_loaded": True, "model": "local-model"}
