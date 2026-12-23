# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Protocol members without a body are abstract

"""Check that a class cannot inherit an empty protocol member as if it did something."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from sc_neurocore.interfaces.bci_closed_loop import FeedbackSink, SpikeDecoder
from sc_neurocore.network.quiescence import Steppable
from tests.shipped_modules_support import shipped_module_paths

SOURCE = Path(__file__).resolve().parents[1] / "src"


def _documented_only(tree: ast.Module) -> Iterator[tuple[str, ast.FunctionDef]]:
    """Yield each protocol member that promises a value and has only a docstring as its body."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if not any(ast.unparse(base).partition("[")[0].endswith("Protocol") for base in node.bases):
            continue
        for member in node.body:
            if isinstance(member, ast.FunctionDef) and len(member.body) == 1:
                promised = member.returns is not None and ast.unparse(member.returns) != "None"
                if promised and ast.get_docstring(member) is not None:
                    yield f"{node.name}.{member.name}", member


def test_every_documented_member_that_returns_a_value_is_abstract() -> None:
    """Such a member returns None when it is inherited, whatever its annotation says."""
    seen, open_members = 0, []
    for path in shipped_module_paths(SOURCE):
        source = path.read_text("utf-8")
        if "Protocol" not in source:
            continue
        for name, member in _documented_only(ast.parse(source)):
            seen += 1
            if "abstractmethod" not in {ast.unparse(d) for d in member.decorator_list}:
                open_members.append(f"{path.relative_to(SOURCE)}: {name}")
    assert seen > 40
    assert open_members == []


@pytest.mark.parametrize("protocol", [Steppable, SpikeDecoder, FeedbackSink])
def test_a_class_that_leaves_a_member_out_cannot_be_created(protocol: type) -> None:
    """The omission is reported where the object is made, not where its None is used."""
    incomplete = type("Incomplete", (protocol,), {})
    with pytest.raises(TypeError, match="abstract"):
        incomplete()
