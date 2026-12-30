# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning with a caller-selected guidance module

"""Run the public brain in a fresh interpreter with the caller's import path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "examples" / "quantum_guidance"


def reference_texts(folder: Path) -> Path:
    """Write passages about algebra, networks, equilibrium and topology.

    Parameters
    ----------
    folder : Path
        Temporary directory for this run.

    Returns
    -------
    Path
        The reference file for the local classifier.
    """
    texts = {
        "focus.": "A polynomial proof uses algebra and a unique factorisation.",
        "Explore,": "Coupled neurons exchange signals in a spin pool.",
        "stabilize": "The resting energy returns to equilibrium.",
        "ponder": "Topology studies the connectivity of surfaces.",
    }
    path = folder / "passages.json"
    path.write_text(json.dumps(texts), encoding="utf-8")
    return path


def observe(
    model: Path,
    *contexts: str,
    adapter: Path | None = ADAPTER,
    collection: Path | None = None,
) -> dict[str, Any]:
    """Ask a new process to import the brain and read the given contexts.

    Parameters
    ----------
    model : Path
        The caller's reference file, which may be missing.
    *contexts : str
        Contexts to submit in order.
    adapter : Path or None
        Directory to put on the caller's path, or None to leave it out.
    collection : Path or None
        Optional collection root, independent of the import path.

    Returns
    -------
    dict
        Import observations, model availability, errors and resulting directives.
    """
    env = os.environ.copy()
    env.pop("SC_NEUROCORE_GOTM_ROOT", None)
    if collection is not None:
        env["SC_NEUROCORE_GOTM_ROOT"] = str(collection)
    paths = [ROOT / "src", ROOT]
    if adapter is not None:
        paths.insert(0, adapter)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    result = subprocess.run(
        [sys.executable, "-P", "-m", "tests.gotm_brain_support", str(model), *contexts],
        env=env,
        cwd=model.parent,
        timeout=time_limit(300),
        check=True,
        capture_output=True,
        text=True,
    )
    report: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
    report["model_error"] = "LLM error:" in result.stderr
    return report


def _report() -> None:
    """Write the effects of importing and using the brain in this interpreter."""
    before = sys.path.copy()
    from sc_neurocore.quantum_cognition.gotm_brain import HAS_LLM, GOTMBrain

    loaded = "llm" in sys.modules
    endpoint = import_module("llm").Endpoint(model=sys.argv[1]) if HAS_LLM else None
    brain = GOTMBrain(n_neurons=4, llm_endpoint=endpoint)
    print(
        json.dumps(
            {
                "unchanged": sys.path == before,
                "loaded": loaded,
                "available": HAS_LLM,
                "active": brain.get_learning_state()["has_llm"],
                "directives": [brain.get_llm_guidance(text) for text in sys.argv[2:]],
                "unconfigured": GOTMBrain(n_neurons=4).get_llm_guidance("polynomial proof"),
            }
        )
    )


if __name__ == "__main__":
    _report()
