# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Training package in an environment with and without PyTorch

"""Import the training package where PyTorch is installed and where it is not."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import pytest
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = """
import json
from sc_neurocore import training
print(json.dumps([training.HAS_TORCH, [n for n in training.__all__ if hasattr(training, n)]]))
"""


def _import_with(site: Path) -> list[object]:
    """Import the package in a new interpreter that sees only the given site directory."""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", PROGRAM],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(site)])},
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    result: list[object] = json.loads(completed.stdout.splitlines()[-1])
    return result


def test_every_exported_name_exists_with_pytorch() -> None:
    """With PyTorch, the package has all the names that it lists."""
    pytest.importorskip("torch")
    from sc_neurocore import training

    assert training.HAS_TORCH is True
    assert [name for name in training.__all__ if not hasattr(training, name)] == []


def test_only_equilibrium_propagation_is_left_without_pytorch(tmp_path: Path) -> None:
    """Without PyTorch, the package says so and keeps the network that needs NumPy only."""
    installed = Path(sysconfig.get_paths()["platlib"])
    for name in {"numpy", "numpy.libs", "scipy", "scipy.libs"}:
        if (installed / name).exists():
            (tmp_path / name).symlink_to(installed / name)

    assert _import_with(tmp_path) == [False, ["HAS_TORCH", "EPNetwork"]]
