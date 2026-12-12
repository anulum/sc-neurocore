# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiler timing evidence

"""Check compiler timings against the observations retained by each producer."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Mapping
from typing import Any

_EQUATION = {"equation-ir-call-domain-analysis", "equation-ir-initial-and-held-state"}


def _duration(value: object, equation: bool) -> bool:
    """Require integer timer ticks for Python and allow Rust per-iteration fractions."""
    if type(value) is int:
        return 0 < value <= sys.float_info.max
    return not equation and isinstance(value, float) and math.isfinite(value) and value > 0


def compiler_timing_failures(
    gate_id: str, gate: Mapping[str, Any], payload: Mapping[str, Any]
) -> Iterator[tuple[str, str]]:
    """Yield the reason and metric path for each inconsistent compiler measurement.

    The manifest identifies the expected cases and sample counts. Python converts
    integer nanoseconds to milliseconds. Rust sorts the per-iteration timings
    and writes the middle entry in nanoseconds. Both registered runs use odd
    sample counts, so no interpolation or rounding tolerance is needed.
    """
    equation = gate_id in _EQUATION
    if not equation and gate_id != "compound-ir-public-compile":
        return
    count_key = "samples_per_case" if equation else "repeats"
    metric = "median_ms" if equation else "median_ns"
    count = gate.get("expected_values", {}).get(count_key)
    if (
        type(count) is not int
        or count <= 0
        or count % 2 == 0
        or type(payload.get(count_key)) is not int
    ):
        yield "invalid_compiler_sample_count", count_key
        return
    names = {
        path.removeprefix("cases.").removesuffix("." + metric)
        for path in gate.get("required_numbers", [])
        if path.startswith("cases.") and path.endswith("." + metric)
    }
    cases = payload.get("cases")
    if not names or not isinstance(cases, dict) or names != cases.keys():
        yield "compiler_case_set_mismatch", "cases"
        return
    for name, case in cases.items():
        samples = case.get("samples_ns") if isinstance(case, dict) else None
        if not isinstance(samples, list) or len(samples) != count:
            yield "compiler_sample_count_mismatch", f"cases.{name}.samples_ns"
        elif not all(_duration(sample, equation) for sample in samples):
            yield "invalid_compiler_duration", f"cases.{name}.samples_ns"
        else:
            middle = sorted(samples)[count // 2]
            if case.get(metric) != (middle / 1e6 if equation else middle):
                yield "compiler_median_mismatch", f"cases.{name}.{metric}"
