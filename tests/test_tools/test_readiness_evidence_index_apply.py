# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (apply) from former test_readiness_evidence_index.py

"""Apply real committed descriptor facets without weakening stronger evidence.

The tool runs in a child whose package is an installation of its own: the code is the committed
one, and the descriptor that the tool may write is a real file of the test.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import tomli_w

from sc_neurocore.neurons.model_catalogue import descriptor_path
from tests.studio_linked_installation import (
    REPOSITORY,
    SOURCE_PACKAGE,
    linked_installation,
    run_in_installation,
)

_APPLY = """
import json, sys
sys.path.append(sys.argv[1])
from pathlib import Path
from sc_neurocore.neurons.descriptor_tiers import silicon_tier
from sc_neurocore.neurons.model_catalogue import descriptor_path, load_descriptor
from tests.another_actor import another_actor
from tools import readiness_evidence_index as index

name, moment = sys.argv[2:]
entry = next(item for item in index.ENROLLED if item.class_name == name)
path = descriptor_path(name)
assert path.resolve().is_relative_to(Path.cwd().resolve()), f"{path} belongs to another tree"
if moment == "never":
    lines = index.apply_facets((entry,))
else:
    watched = {"before the check": load_descriptor, "after the write": index.write_settled}[moment]
    with another_actor(path.unlink, at=watched, after=moment == "after the write"):
        lines = index.apply_facets((entry,))
held = load_descriptor(name)
answer = {"lines": lines, "path": str(path)}
if held is not None:
    answer |= {
        "silicon_tier": silicon_tier(held),
        "dynamics_faithful": held.validation.dynamics_faithful,
        "compiles": held.silicon.compiles,
        "cosim_validated": held.silicon.cosim_validated,
    }
print(json.dumps(answer))
"""


def _installation(root: Path, class_name: str) -> tuple[Path, Path]:
    """Return an installation and its own copy of one model's descriptor.

    The catalogue looks for descriptors beside itself, so it is a real file there too.
    """
    relative = descriptor_path(class_name).relative_to(SOURCE_PACKAGE)
    source = linked_installation(root, real_files=[str(relative), "neurons/model_catalogue.py"])
    return source, source / "sc_neurocore" / relative


def _without_facets(descriptor: Path) -> None:
    """Take the evidence sections out of a descriptor, as before its first enrolment."""
    payload = tomllib.loads(descriptor.read_text(encoding="utf-8"))
    del payload["validation"], payload["silicon"]
    descriptor.write_text(tomli_w.dumps(payload), encoding="utf-8")


def _apply(source: Path, class_name: str, moment: str = "never") -> dict[str, Any]:
    """Apply the facets of one model in the installation and return what the tool says."""
    return run_in_installation(source, _APPLY, str(REPOSITORY), class_name, moment)


def test_apply_writes_facets_and_raises_live_tiers(tmp_path: Path) -> None:
    """The facets of an enrolled model are written to its descriptor and read back from there."""
    source, descriptor = _installation(tmp_path, "AdExNeuron")
    _without_facets(descriptor)
    answer = _apply(source, "AdExNeuron")
    assert answer["path"] == str(descriptor)
    assert [line.split(":")[0] for line in answer["lines"]] == ["APPLIED AdExNeuron"]
    written = tomllib.loads(descriptor.read_text(encoding="utf-8"))
    assert written["validation"]["dynamics_faithful"] is True
    assert written["silicon"]["compiles"] is True
    # Silicon climbs on compile/cosim anchors alone; science stays at the S0–S3
    # kernel until multi-backend + reproducibility curation reaches S3.
    assert answer["silicon_tier"] == 1
    assert answer["dynamics_faithful"] is True
    assert answer["compiles"] is True
    assert answer["cosim_validated"] is True


def test_apply_preserves_stronger_rulkov_facets(tmp_path: Path) -> None:
    """Applying an H0 floor must not erase an existing trajectory-backed H2 descriptor."""
    source, descriptor = _installation(tmp_path, "RulkovMapNeuron")
    before = descriptor.read_bytes()
    answer = _apply(source, "RulkovMapNeuron")
    assert answer["path"] == str(descriptor)
    assert answer["lines"] == [
        "PRESERVED RulkovMapNeuron: existing S5 H2 meets or exceeds h0_compile"
    ]
    assert descriptor.read_bytes() == before


def test_apply_reports_a_descriptor_that_vanishes_before_the_check(tmp_path: Path) -> None:
    """A descriptor removed after its first reading is named, and no file is written for it."""
    source, descriptor = _installation(tmp_path, "RulkovMapNeuron")
    answer = _apply(source, "RulkovMapNeuron", "before the check")
    assert answer["lines"] == ["MISS RulkovMapNeuron: descriptor reload failed"]
    assert not descriptor.exists()


def test_apply_reports_a_descriptor_that_vanishes_after_the_write(tmp_path: Path) -> None:
    """A descriptor removed after it was written is not reported as applied."""
    source, descriptor = _installation(tmp_path, "AdExNeuron")
    _without_facets(descriptor)
    answer = _apply(source, "AdExNeuron", "after the write")
    assert answer["lines"] == ["WROTE AdExNeuron but reload failed"]
    assert not descriptor.exists()
