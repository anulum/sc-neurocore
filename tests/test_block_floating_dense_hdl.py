# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for block-floating dense HDL reference

"""The block-floating dense circuit against exact integers and its Python reference."""

from __future__ import annotations

from pathlib import Path
from random import Random

import numpy as np
import pytest

from sc_neurocore.compiler.block_floating_quantization import CompiledBlockFloatingDense
from sc_neurocore.compiler.quantizer import BlockFloatingMode
from tests.dense_rtl_support import DenseAnswer, DenseCase, answers
from tests.neuron_rtl_support import needs_icarus

pytestmark = needs_icarus

_PORTS = ("mantissas_bfp", "exponents_bfp")
_FULL = 2147418112
_BIAS = 3


def _cases(shape: tuple[int, int], block: int, lowest: int, seed: int) -> list[DenseCase]:
    """Return random cases with exponents from the lowest one on."""
    draw = Random(seed)
    outputs, inputs = shape

    def code(limit: int) -> int:
        spread = draw.choice((1, 300, limit))
        return draw.choice((-spread, spread, draw.randint(-spread, spread)))

    return [
        DenseCase(
            tuple(code(2**31 - 1) for _ in range(inputs)),
            tuple(tuple(code(32767) for _ in range(inputs)) for _ in range(outputs)),
            tuple(draw.randint(lowest, 7) for _ in range(-(-outputs * inputs // block))),
        )
        for _ in range(120)
    ]


def _exact(case: DenseCase, block: int) -> DenseAnswer:
    """Return the answer in integers: each product is shifted down before it is added."""
    outputs, bounds = [], []
    for row, weights in enumerate(case.weights):
        total = bound = 0
        for column, (weight, value) in enumerate(zip(weights, case.inputs, strict=True)):
            shift = case.exponents[(row * len(weights) + column) // block] - _BIAS
            product = weight * value * 2 ** max(shift, 0)
            total += product // 2 ** max(-shift, 0)
            bound += -(-abs(product) // 2 ** max(-shift, 0))
        outputs.append(total)
        bounds.append(bound)
    return DenseAnswer(
        tuple(min(max(total, -(2**31)), 2**31 - 1) for total in outputs),
        tuple(bounds),
        tuple(not -(2**31) <= total < 2**31 for total in outputs),
        tuple(bound > 2**31 - 1 for bound in bounds),
    )


@pytest.mark.parametrize(("shape", "block"), [((1, 1), 1), ((3, 2), 4), ((2, 5), 3)])
def test_every_lane_follows_the_exact_integers(
    tmp_path: Path, shape: tuple[int, int], block: int
) -> None:
    """Outputs, overflow lanes, bounds and the verdict hold for every shared exponent."""
    cases = _cases(shape, block, 0, seed=block)
    found = answers(
        tmp_path, "sc_block_floating_dense", _PORTS, cases, options=f", .BLOCK_SIZE({block})"
    )
    assert found == [_exact(case, block) for case in cases]
    lanes = [lane for answer in found for lane in zip(answer.overflows, answer.violations)]
    assert {(True, True), (False, False)} <= set(lanes)


def test_the_python_reference_gives_the_same_words(tmp_path: Path) -> None:
    """Without a shift to the right the envelope report has the words of the circuit."""
    cases = _cases((3, 2), 4, _BIAS, seed=11)
    found = answers(tmp_path, "sc_block_floating_dense", _PORTS, cases, options=", .BLOCK_SIZE(4)")
    mode = BlockFloatingMode(mantissa_bits=16, exponent_bits=3, block_size=4)
    for case, answer in zip(cases, found, strict=True):
        dense = CompiledBlockFloatingDense(
            mantissas=np.array(case.weights), exponents=np.array(case.exponents), mode=mode
        )
        report = dense.precision_envelope_report(np.array(case.inputs) / 65536.0)
        assert tuple(report.output_codes.tolist()) == answer.outputs
        assert tuple(report.abs_bound_codes.tolist()) == answer.bounds
        assert tuple(report.overflow_mask.tolist()) == answer.overflows


def test_the_python_reference_rounds_the_sum_and_the_circuit_each_product(tmp_path: Path) -> None:
    """With shifts to the right both stay within one code of each other for each input."""
    cases = _cases((2, 5), 3, 0, seed=7)
    found = answers(tmp_path, "sc_block_floating_dense", _PORTS, cases, options=", .BLOCK_SIZE(3)")
    mode = BlockFloatingMode(mantissa_bits=16, exponent_bits=3, block_size=3)
    apart = set()
    for case, answer in zip(cases, found, strict=True):
        dense = CompiledBlockFloatingDense(
            mantissas=np.array(case.weights), exponents=np.array(case.exponents), mode=mode
        )
        report = dense.precision_envelope_report(np.array(case.inputs) / 65536.0)
        for lane in range(2):
            output = int(report.output_codes[lane]) - answer.outputs[lane]
            bound = answer.bounds[lane] - int(report.abs_bound_codes[lane])
            assert 0 <= output <= 5 and 0 <= bound <= 5
            apart.add(output > 0)
    assert apart == {False, True}


def test_a_negative_product_counts_with_its_magnitude(tmp_path: Path) -> None:
    """Lanes that cancel, saturate upwards and saturate downwards keep their exact bounds."""
    case = DenseCase((_FULL, _FULL), ((1, -1), (32767, 32767), (-32768, -32768)), (_BIAS,))
    small = DenseCase((65536, -65536), ((1, 1), (-1, 0), (0, 0)), (_BIAS,))
    found = answers(tmp_path, "sc_block_floating_dense", _PORTS, [case, small])
    assert found == [
        DenseAnswer(
            (0, 2**31 - 1, -(2**31)),
            (2 * _FULL, 140728898551808, 140733193388032),
            (False, True, True),
            (True, True, True),
        ),
        DenseAnswer((0, -65536, 0), (131072, 65536, 0), (False,) * 3, (False,) * 3),
    ]


def test_the_ends_of_the_output_range_are_no_overflow(tmp_path: Path) -> None:
    """Both limits pass as they are; one code beyond them is an overflow."""
    top, low = 2**31 - 1, -(2**31)
    pairs = ((top, 0), (low, 0), (top, 1), (low, -1))
    cases = [DenseCase(pair, ((1, 1),), (_BIAS,)) for pair in pairs]
    found = answers(tmp_path, "sc_block_floating_dense", _PORTS, cases)
    assert [answer.outputs[0] for answer in found] == [top, low, top, low]
    assert [answer.overflows[0] for answer in found] == [False, False, True, True]
    assert [answer.violations[0] for answer in found] == [False, True, True, True]


def test_a_bound_beyond_its_port_is_the_greatest_word(tmp_path: Path) -> None:
    """A narrow bound port reports its greatest word instead of a wrapped sum."""
    cases = [DenseCase((-(2**31),), ((weight,),), (_BIAS,)) for weight in (-2, -3, -4, -32768)]
    found = answers(tmp_path, "sc_block_floating_dense", _PORTS, cases, bound_width=33)
    assert [answer.bounds[0] for answer in found] == [2**32, 3 * 2**31, 2**33 - 1, 2**33 - 1]
