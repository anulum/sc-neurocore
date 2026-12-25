# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for mixed-precision dense HDL reference

"""The mixed Q8.8 by Q16.16 dense circuit against its Python reference."""

from __future__ import annotations

from pathlib import Path
from random import Random

import numpy as np
import pytest

from sc_neurocore.compiler.mixed_dense_quantization import CompiledMixedDense
from sc_neurocore.compiler.quantizer import QFormatMixed
from tests.dense_rtl_support import DenseAnswer, DenseCase, answers
from tests.neuron_rtl_support import needs_icarus

pytestmark = needs_icarus

_PORTS = ("weights_q88", "")
_FULL = 2147418112
_LIMITS = (-32768, -32767, -1, 0, 1, 32767)
_INPUT_LIMITS = (-(2**31), -(2**31) + 1, -1, 0, 1, 2**31 - 1)


def _cases(inputs: int, outputs: int, count: int, seed: int) -> list[DenseCase]:
    """Return random cases, a third of whose codes lie at the ends of their range."""
    draw = Random(seed)

    def code(limits: tuple[int, ...]) -> int:
        spread = draw.randrange(1, limits[-1])
        return draw.choice(limits) if draw.random() < 1 / 3 else draw.randint(-spread, spread)

    return [
        DenseCase(
            tuple(code(_INPUT_LIMITS) for _ in range(inputs)),
            tuple(tuple(code(_LIMITS) for _ in range(inputs)) for _ in range(outputs)),
        )
        for _ in range(count)
    ]


def _reference(case: DenseCase) -> DenseAnswer:
    """Return the answer of the Python reference, whose guard limit is the output range."""
    dense = CompiledMixedDense(np.array(case.weights), 1.0, QFormatMixed())
    report = dense.precision_envelope_report(np.array(case.inputs) / 65536.0)
    bounds = tuple(report.abs_bound_codes.tolist())
    return DenseAnswer(
        tuple(report.output_codes.tolist()),
        bounds,
        tuple(report.overflow_mask.tolist()),
        tuple(bound > 2**31 - 1 for bound in bounds),
    )


@pytest.mark.parametrize(("inputs", "outputs"), [(1, 1), (2, 3), (5, 2)])
def test_every_lane_follows_the_python_reference(tmp_path: Path, inputs: int, outputs: int) -> None:
    """Outputs, overflow lanes, bounds and the verdict on them are those of the reference."""
    cases = _cases(inputs, outputs, 120, seed=inputs)
    found = answers(tmp_path, "sc_mixed_precision_dense", _PORTS, cases)
    assert found == [_reference(case) for case in cases]
    lanes = [lane for answer in found for lane in zip(answer.overflows, answer.violations)]
    assert {(True, True), (False, False)} <= set(lanes)


def test_a_negative_product_counts_with_its_magnitude(tmp_path: Path) -> None:
    """Lanes that cancel, saturate upwards and saturate downwards keep their exact bounds."""
    case = DenseCase((_FULL, _FULL), ((256, -256), (32767, 32767), (-32768, -32768)))
    small = DenseCase((65536, -65536), ((256, 256), (-256, 0), (0, 0)))
    found = answers(tmp_path, "sc_mixed_precision_dense", _PORTS, [case, small])
    assert found == [
        DenseAnswer(
            (0, 2**31 - 1, -(2**31)),
            (2 * _FULL, 549722259968, 549739036672),
            (False, True, True),
            (True, True, True),
        ),
        DenseAnswer((0, -65536, 0), (131072, 65536, 0), (False,) * 3, (False,) * 3),
    ]


def test_the_ends_of_the_output_range_are_no_overflow(tmp_path: Path) -> None:
    """Both limits pass as they are; one code beyond them is an overflow."""
    top, low = 2**31 - 1, -(2**31)
    pairs = ((top, 0), (low, 0), (top, 1), (low, -1))
    cases = [DenseCase(pair, ((256, 256),)) for pair in pairs]
    found = answers(tmp_path, "sc_mixed_precision_dense", _PORTS, cases)
    assert [answer.outputs[0] for answer in found] == [top, low, top, low]
    assert [answer.overflows[0] for answer in found] == [False, False, True, True]
    assert [answer.violations[0] for answer in found] == [False, True, True, True]


def test_a_bound_beyond_its_port_is_the_greatest_word(tmp_path: Path) -> None:
    """A narrow bound port reports its greatest word instead of a wrapped sum."""
    top, over = DenseCase((2**31 - 1,), ((512,),)), DenseCase((-(2**31),), ((-512,),))
    found = answers(tmp_path, "sc_mixed_precision_dense", _PORTS, [top, over], bound_width=33)
    assert [answer.bounds for answer in found] == [(2**32 - 2,), (2**32,)]
    wide = DenseCase((-(2**31),), ((-32768,),))
    found = answers(tmp_path, "sc_mixed_precision_dense", _PORTS, [wide], bound_width=33)
    assert (found[0].bounds, found[0].violations) == ((2**33 - 1,), (True,))


def test_integer_weights_need_no_rescaling(tmp_path: Path) -> None:
    """Without fraction bits in the weights a product is an output code."""
    case = DenseCase((7, -5), ((3, 4), (-3, 4)))
    found = answers(
        tmp_path, "sc_mixed_precision_dense", _PORTS, [case], options=", .WEIGHT_FRAC(0)"
    )
    assert (found[0].outputs, found[0].bounds) == ((1, -41), (41, 41))
