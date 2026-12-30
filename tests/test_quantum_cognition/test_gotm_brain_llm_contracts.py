# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Directives from a local corpus

"""Choose directives from novel texts and reject unusable guidance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.quantum_guidance.llm import Endpoint, chat
from tests.gotm_brain_support import observe, reference_texts


def test_gotm_brain_import_detects_local_llm(tmp_path: Path) -> None:
    """The same endpoint gives different directives despite case and punctuation."""
    model = reference_texts(tmp_path)
    algebra = "A proof by factorisation of polynomials"
    network = "How are neurons coupled?"
    endpoint = Endpoint(str(model))
    assert chat(algebra, endpoint=endpoint) == "focus."
    assert chat(network, endpoint=endpoint) == "Explore,"
    report = observe(model, algebra, network, "resting energy")
    assert report["directives"] == ["FOCUS", "EXPLORE", "STABILIZE"]


def test_gotm_brain_invalid_llm_directive_falls_back(tmp_path: Path) -> None:
    """A match outside the vocabulary and a query with no match both stabilise."""
    model = reference_texts(tmp_path)
    endpoint = Endpoint(str(model))
    assert chat("topology", endpoint=endpoint) == "ponder"
    assert chat("acoustics", endpoint=endpoint) == ""
    report = observe(model, "topology", "acoustics")
    assert report["directives"] == ["STABILIZE", "STABILIZE"]
    assert report["model_error"] is False


def test_gotm_brain_llm_exception_falls_back(tmp_path: Path) -> None:
    """An unreadable corpus still leaves the brain able to select a directive."""
    model = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        chat("polynomial", endpoint=Endpoint(str(model)))
    report = observe(model, "polynomial")
    assert report["active"] is True
    assert report["model_error"] is True
    assert report["directives"] == ["STABILIZE"]


def test_the_brain_submits_only_the_first_500_characters(tmp_path: Path) -> None:
    """The last complete keyword inside the limit counts and a later one does not."""
    model = reference_texts(tmp_path)
    report = observe(model, " " * 493 + "algebra", " " * 500 + "algebra")
    assert report["directives"] == ["FOCUS", "STABILIZE"]


def test_the_corpus_needs_a_unique_match_and_a_reply_budget(tmp_path: Path) -> None:
    """Ties, reversed file order and a zero budget cannot select a winner."""
    path = tmp_path / "classes.json"
    for first, second in (("focus", "explore"), ("explore", "focus")):
        path.write_text(json.dumps({first: "prism", second: "sphere"}), encoding="utf-8")
        endpoint = Endpoint(str(path))
        assert chat("prism sphere", endpoint=endpoint) == ""
        assert chat("prism", endpoint=endpoint, max_tokens=0) == ""
        assert chat("prism", endpoint=endpoint, max_tokens=1) == first


@pytest.mark.parametrize(
    "corpus",
    [
        [],
        {"a": "sphere"},
        {"a": "prism", " ": "sphere"},
        {"a": "prism", "b": 2},
        {"a": "", "b": "sphere"},
    ],
)
def test_invalid_reference_texts_are_rejected(tmp_path: Path, corpus: object) -> None:
    """Reject missing contrasts, empty labels and entries without text."""
    model = tmp_path / "classes.json"
    model.write_text(json.dumps(corpus), encoding="utf-8")
    with pytest.raises(ValueError, match="passage"):
        chat("sphere", endpoint=Endpoint(str(model)))
