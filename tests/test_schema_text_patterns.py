# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Published schemas refuse a line feed behind a name

"""A name or digest that a published schema describes ends where its text ends.

A dollar sign alone lets one line feed through in readers that use Python's regular expressions,
as the ``jsonschema`` package does.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
EXAMPLES = ("a" * 64, "layer_0")


def _patterns(node: object) -> Iterator[str]:
    """Yield the pattern of every text in a schema."""
    if isinstance(node, dict):
        if isinstance(node.get("pattern"), str):
            yield node["pattern"]
        for value in node.values():
            yield from _patterns(value)
    elif isinstance(node, list):
        for value in node:
            yield from _patterns(value)


def test_a_line_feed_beside_a_name_is_no_part_of_it() -> None:
    """Every pattern takes an example of its kind and refuses it with a line feed at either end."""
    found = {
        path.relative_to(SCHEMAS).as_posix(): list(
            _patterns(json.loads(path.read_text(encoding="utf-8")))
        )
        for path in SCHEMAS.rglob("*.json")
    }
    assert found["scnir/scnir.schema.json"]
    assert found["mlperf_sc/mlperf_sc_result.schema.json"]
    for name, patterns in found.items():
        for pattern in patterns:
            taken = [text for text in EXAMPLES if re.search(pattern, text)]
            assert taken, f"{name}: no example for {pattern}"
            for text in taken:
                assert re.search(pattern, f"{text}\n") is None, f"{name}: {pattern}"
                assert re.search(pattern, f"\n{text}") is None, f"{name}: {pattern}"
