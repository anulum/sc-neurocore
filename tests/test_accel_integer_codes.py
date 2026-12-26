# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the exact conversion to integer codes

"""A number reaches a fixed-point kernel unchanged or not at all."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.integer_codes import integer_codes


def test_codes_in_the_right_type_are_not_copied() -> None:
    """An array that already is what the kernel reads is handed on as it is."""
    codes = np.arange(6, dtype=np.int16)
    assert np.shares_memory(integer_codes(codes, np.int16, "Codes"), codes)


@pytest.mark.parametrize(
    "values",
    [
        [[-32768, 0], [7, 32767]],
        np.array([[-32768, 0], [7, 32767]], dtype=np.int64, order="F"),
        [[-32768.0, -0.0], [7.0, 32767.0]],
        np.array([[-32768, 0], [7, 32767]], dtype=object),
    ],
    ids=["list", "column-major", "float", "object"],
)
def test_whole_numbers_of_any_type_arrive_in_row_major_order(values: npt.ArrayLike) -> None:
    """Neither the type nor the memory order of the input changes a number or its place."""
    codes = integer_codes(values, np.int16, "Codes")
    assert codes.dtype == np.int16
    assert codes.flags.c_contiguous
    assert codes.tolist() == [-32768, 0, 7, 32767]


@pytest.mark.parametrize("value", [7, 7.0, np.int16(7), np.uint64(7)])
def test_a_single_number_is_a_row_of_one(value: npt.ArrayLike) -> None:
    """A batch of one weight and one input may be given without brackets."""
    assert integer_codes(value, np.int16, "Codes").tolist() == [7]


def test_no_numbers_are_an_empty_row() -> None:
    """NumPy makes an empty list an array of floats; there is no number in it to refuse."""
    codes = integer_codes([], np.int32, "Codes")
    assert codes.dtype == np.int32
    assert codes.shape == (0,)


@pytest.mark.parametrize(
    "values",
    [[32768], [-32769], np.array([65535], dtype=np.uint16), [0.5], [np.nan], [np.inf], [1 << 80]],
    ids=["above", "below", "unsigned", "fraction", "nan", "infinite", "huge"],
)
def test_a_number_that_would_change_is_refused(values: npt.ArrayLike) -> None:
    """NumPy would store each of these as another number, most of them without a word."""
    with pytest.raises(ValueError, match="^Codes must be whole numbers from -32768 to 32767$"):
        integer_codes(values, np.int16, "Codes")
