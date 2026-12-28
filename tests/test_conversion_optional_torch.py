# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public conversion without the optional Torch dependency

"""Convert networks in an interpreter that has only what the base package requires."""

from __future__ import annotations

import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = """
import importlib.util, json
import sc_neurocore.conversion as conversion

refusals = []
for call in (conversion.convert, conversion.replace_relu_with_qcfs):
    try:
        call(object())
    except ImportError as error:
        refusals.append(str(error))
try:
    conversion.QCFSActivation
except ImportError as error:
    refusals.append(str(error))
network = conversion.ConvertedSNN([[[1.0]]], [None], [1.0], T=2)
print(json.dumps({
    "torch": importlib.util.find_spec("torch") is not None,
    "refusals": refusals,
    "run": network.run([1.0]).tolist(),
    "replay": network.replay([[[1.0]]], max_working_bytes=112).output.tolist(),
}))
"""


def _name(distribution: str) -> str:
    """Return a distribution name in one spelling."""
    return distribution.lower().replace("_", "-").replace(".", "-")


def _base_distributions() -> set[str]:
    """Return the base requirements of the package and all that they require themselves."""
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lines = list(tomllib.loads(text)["project"]["dependencies"])
    names: set[str] = set()
    while lines:
        requirement = Requirement(lines.pop())
        applies = requirement.marker is None or requirement.marker.evaluate({"extra": ""})
        if applies and _name(requirement.name) not in names:
            names.add(_name(requirement.name))
            lines += metadata.requires(requirement.name) or []
    return names


def test_a_base_installation_converts_and_names_the_missing_torch(tmp_path: Path) -> None:
    """With the base requirements alone the converted network runs, and Torch calls are refused.

    The interpreter has the ``[project].dependencies`` that apply to it and coverage, which
    measures it like every other child. A base installation that cannot import the public
    conversion API fails here and not at a user.
    """
    base = _base_distributions()
    assert "torch" not in base
    installed = {_name(one.metadata["Name"]) for one in metadata.distributions()}
    python = reduced_interpreter(tmp_path / "base", withheld=installed - base - {"coverage"})
    answer = run_in_reduced_interpreter(python, _PROBE)
    assert answer["torch"] is False
    assert len(answer["refusals"]) == 3
    assert all("PyTorch required" in reason for reason in answer["refusals"][:2])
    assert "requires PyTorch" in answer["refusals"][2]
    assert answer["run"] == [2.0]
    assert answer["replay"] == [[1.0]]
