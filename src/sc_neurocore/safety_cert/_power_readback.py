# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Serial readback evidence for instrument captures

"""Check that an instrument capture records the compiled experiment's words."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import TypedDict


class VerifiedReadback(TypedDict):
    """Digest, programming identity and size of a checked serial readback."""

    sha256: str
    program_image_sha256: str
    verified_transactions: int


def _words(value: object, field: str) -> tuple[tuple[int, ...], ...]:
    """Read ordered rows of unsigned words, rejecting JSON booleans."""
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array of word rows")
    rows: list[tuple[int, ...]] = []
    for row in value:
        if not isinstance(row, list) or any(type(word) is not int or word < 0 for word in row):
            raise ValueError(f"{field} must contain unsigned integer words")
        rows.append(tuple(row))
    return tuple(rows)


@dataclass(frozen=True)
class ReadbackContract:
    """Input and result words that were exercised by the serial RTL co-simulation."""

    operands: tuple[tuple[int, ...], ...]
    scores: tuple[tuple[int, ...], ...]

    @classmethod
    def from_sweep(
        cls, workload: dict[str, object], core: dict[str, object], core_rtl_sha256: object
    ) -> ReadbackContract:
        """Bind the serial operand and score rows to the verified inner core."""
        rtl = core.get("rtl")
        if (
            not isinstance(rtl, str)
            or core.get("rtl_sha256") != core_rtl_sha256
            or sha256(rtl.encode()).hexdigest() != core_rtl_sha256
        ):
            raise ValueError("Serial readback reference does not bind the wrapped core")
        inputs = _words(workload.get("inputs"), "Sweep input words")
        weights = _words(workload.get("weights"), "Sweep weight words")
        scores = _words(core.get("scores"), "Sweep score words")
        if not inputs or not inputs[0] or not weights:
            raise ValueError("The serial readback workload must contain operands and scores")
        width = len(inputs[0])
        if any(len(row) != width for row in (*inputs, *weights)):
            raise ValueError("Serial operand rows do not match the sweep workload")
        if len(inputs) != len(scores) or any(len(row) != len(weights) for row in scores):
            raise ValueError("Serial score rows do not match the sweep workload")
        flat_weights = tuple(word for row in weights for word in row)
        return cls(tuple(row + flat_weights for row in inputs), scores)

    def verify(
        self, value: object, *, capture_id: str, rail_sha256: str, rtl_sha256: str
    ) -> VerifiedReadback:
        """Check ordered serial words and bind them to one captured rail trace."""
        if not isinstance(value, dict) or value.get("schema") != "sc-neurocore.serial-readback/v1":
            raise ValueError("An instrument capture requires a version 1 serial readback")
        if value.keys() != {
            "schema",
            "capture_id",
            "rail_sha256",
            "rtl_sha256",
            "program_image_sha256",
            "operand_words",
            "score_words",
        }:
            raise ValueError("Serial readback must contain exactly the seven version 1 fields")
        if (
            value.get("capture_id") != capture_id
            or value.get("rail_sha256") != rail_sha256
            or value.get("rtl_sha256") != rtl_sha256
        ):
            raise ValueError("Serial readback does not bind the capture ID, rail bytes and RTL")
        image = value.get("program_image_sha256")
        if not isinstance(image, str) or re.fullmatch(r"[a-f0-9]{64}", image) is None:
            raise ValueError("Serial readback requires a programming image SHA-256")
        if _words(value.get("operand_words"), "Captured operand words") != self.operands:
            raise ValueError("Serial operand words differ from the compiled workload")
        if _words(value.get("score_words"), "Captured score words") != self.scores:
            raise ValueError("Serial score words differ from the verified RTL scores")
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return VerifiedReadback(
            sha256=sha256(encoded).hexdigest(),
            program_image_sha256=image,
            verified_transactions=len(self.operands),
        )
