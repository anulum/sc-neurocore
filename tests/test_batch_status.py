# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the status of the native single-neuron batches
"""Every status of a native batch is an error of its kind, and only 0 is none."""

from __future__ import annotations

import pytest

from sc_neurocore.accel.batch_status import check_batch_status


def test_a_complete_batch_passes() -> None:
    """A kernel returns 0 after it wrote its traces."""
    check_batch_status("alpha_simulate_c", 0)


@pytest.mark.parametrize(
    ("status", "error", "text"),
    [
        (1, RuntimeError, "alpha_simulate_c rejected code 1"),
        (2, ValueError, "alpha_simulate_c rejected configuration"),
        (3, ValueError, "alpha_simulate_c rejected current"),
        (4, FloatingPointError, "alpha_simulate_c rejected candidate"),
        (5, MemoryError, "trace buffers cannot be allocated"),
        (6, RuntimeError, "alpha_simulate_c rejected code 6"),
        (-1, RuntimeError, "alpha_simulate_c rejected code -1"),
    ],
)
def test_a_refusal_is_an_error_of_its_kind(status: int, error: type[Exception], text: str) -> None:
    """The text names the function and says what it refused."""
    with pytest.raises(error) as refused:
        check_batch_status("alpha_simulate_c", status)
    assert type(refused.value) is error
    assert str(refused.value) == text


def test_a_kernel_names_its_state_and_its_memory() -> None:
    """Two refusals say more when the wrapper knows more."""
    with pytest.raises(FloatingPointError, match="^map_c rejected map candidate$"):
        check_batch_status("map_c", 4, candidate="map candidate")
    with pytest.raises(MemoryError, match="^map trace buffers cannot be allocated$"):
        check_batch_status("map_c", 5, traces="map trace buffers")
