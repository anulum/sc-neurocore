# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum cognition import path and guidance

"""Importing quantum cognition leaves the choice of local adapter to the caller."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.gotm_brain_support import ADAPTER, observe, reference_texts


@pytest.fixture
def collection(tmp_path: Path) -> Path:
    """Place the example module under a collection root, outside the source tree."""
    shared = tmp_path / "collection" / "agentic-shared"
    shared.mkdir(parents=True)
    shutil.copyfile(ADAPTER / "llm.py", shared / "llm.py")
    return shared.parent


def test_a_collection_root_alone_does_not_make_the_adapter_importable(
    collection: Path, tmp_path: Path
) -> None:
    """Naming a collection root adds nothing to the path and loads no adapter."""
    report = observe(
        reference_texts(tmp_path), "signals between neurons", adapter=None, collection=collection
    )
    assert report["unchanged"] is True
    assert report["loaded"] is False
    assert report["available"] is False
    assert report["active"] is False
    assert report["directives"] == ["STABILIZE"]


def test_a_caller_that_provides_the_adapter_gets_local_guidance(
    collection: Path, tmp_path: Path
) -> None:
    """Naming the directory on the search path is sufficient for guidance."""
    report = observe(
        reference_texts(tmp_path), "signals between neurons", adapter=collection / "agentic-shared"
    )
    assert report["unchanged"] is True
    assert report["loaded"] is True
    assert report["active"] is True
    assert report["directives"] == ["EXPLORE"]
