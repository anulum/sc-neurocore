# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wide exponential enclosures and generated power kernels

"""Validate wide code bounds and the joins of the exhaustive Q32.32 interval."""

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.wide_exponential_ranges import (
    q3232_offset_exp_fourth_power_excludes_zero,
    wide_exponential_bounds,
)
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tools.host_limits import time_limit


@pytest.mark.parametrize("width,fraction", [(33, 0), (33, 32), (47, 21), (64, 32), (64, 63)])
@pytest.mark.parametrize("function", ("exp", "exprel"))
def test_wide_enclosures_include_integer_program_at_clipping_edges(
    function: str, width: int, fraction: int
) -> None:
    """Include the extremes of fractional precision and both branches around zero."""
    unit = program(function, width, fraction)
    scale = 1 << fraction
    rail = (1 << (width - 1)) - 1
    centres = {-rail - 1, rail, -scale // 8, scale // 8, 0, -64 * scale, 64 * scale}
    for centre in centres:
        for code in range(max(-rail - 1, centre - 1), min(rail, centre + 1) + 1):
            lo, hi = wide_exponential_bounds(function, (code, code), width, fraction)
            assert 0 <= lo <= unit.evaluate(code) <= hi <= rail


def test_changed_wide_relative_exponential_loses_positive_bound() -> None:
    """A rewired result can return zero at the removable singularity."""
    unit = program("exprel", 64, 32)
    saved = unit.output
    assert wide_exponential_bounds("exprel", (0, 1), 64, 32)[0] > 0
    try:
        unit.output = unit.steps[0].name
        assert unit.evaluate(0) == 0
        assert wide_exponential_bounds("exprel", (0, 1), 64, 32) == (-(1 << 63), (1 << 63) - 1)
    finally:
        unit.output = saved
    assert wide_exponential_bounds("exprel", (0, 1), 64, 32)[0] > 0


def test_generated_fourth_power_at_both_joins_and_rails(tmp_path: Path) -> None:
    """Compare the generated C kernel with three signed narrowing products."""
    scale, sign = 1 << 32, 1 << 63
    codes = [-sign, *(edge * scale + delta for edge in (5, 22) for delta in (-1, 0, 1)), sign - 1]
    kernel = generate_bittrue_kernel_from_neuron(
        EquationNeuron({"v": "(1 + exp(I)) ** 4"}, method="map"),
        "base",
        data_width=64,
        fraction=32,
        function_lowering="v2",
    )
    source, binary = tmp_path / "power.c", tmp_path / "power"
    source.write_text(
        kernel
        + r"""
#include <inttypes.h>
#include <stdio.h>
int main(void) {
    base_state_t state = {0};
    int64_t code;
    while (scanf("%" SCNd64, &code) == 1) {
        base_step(&state, code);
        printf("%" PRId64 "\n", state.v);
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=time_limit(60),
    )
    result = subprocess.run(
        [str(binary)],
        input="\n".join(map(str, codes)),
        text=True,
        capture_output=True,
        check=True,
        timeout=time_limit(10),
    )
    exp = program("exp", 64, 32)
    assert q3232_offset_exp_fourth_power_excludes_zero()
    for code, observed in zip(codes, result.stdout.splitlines(), strict=True):
        base = scale + exp.evaluate(code)
        power = base
        for _ in range(3):
            power = ((power * base // scale + sign) % (2 * sign)) - sign
        assert int(observed) == power != 0
