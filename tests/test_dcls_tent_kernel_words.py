# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the words that every backend of the DCLS-max tent kernel computes with

"""Every backend reads the same spike flags and the same signed Q8.8 words."""

from __future__ import annotations

import sys
from functools import lru_cache
from types import FrameType
from typing import Any

import numpy as np
import numpy.testing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.accel.backend_selection import select_backend_order
from sc_neurocore.scpn.dcls_tent_kernel import (
    DclsBatchResult,
    available_backends,
    dcls_max_forward_batch,
    dcls_max_forward_batch_q88,
    dcls_max_forward_q88,
)

BACKENDS = ("python", "rust", "julia", "go", "mojo")
FIELDS = ("outputs_q88", "accumulators_q16_16", "overflow", "active_tap_counts", "max_gates_q88")
WORDS = st.integers(-32768, 32767)
FLAGS = st.one_of(st.integers(-300, 300), st.sampled_from([256, 65536, 2**63, 2**70, -(2**70)]))


@lru_cache(maxsize=1)
def built_backends() -> dict[str, bool]:
    """Return which backends this environment has, probed at the first test that asks."""
    return available_backends()


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    """Provide each backend that is built here."""
    name = str(request.param)
    if not built_backends()[name]:
        pytest.skip(f"{name} backend not built in this environment")
    return name


def fields(result: DclsBatchResult) -> dict[str, list[int]]:
    """Return every array of a result as plain numbers."""
    return {name: getattr(result, name).tolist() for name in FIELDS}


@pytest.mark.parametrize("flag", [2, 255, 256, -1, 65536, 2**70, 0.5, True])
@pytest.mark.parametrize("as_array", [False, True], ids=["list", "array"])
def test_any_spike_entry_other_than_zero_is_an_active_tap(
    backend: str, flag: Any, as_array: bool
) -> None:
    """A flag whose low byte is zero counts like every other one."""
    spikes: Any = np.array([flag, 0]) if as_array else [flag, 0]
    result = dcls_max_forward_batch(spikes, [256, 256], [0], [512], 2, backend=backend)
    assert fields(result) == {
        "outputs_q88": [256],
        "accumulators_q16_16": [65536],
        "overflow": [False],
        "active_tap_counts": [1],
        "max_gates_q88": [256],
    }


@pytest.mark.parametrize(
    ("place", "name"), [(0, "weights"), (1, "centres"), (2, "sigmas")], ids=["w", "c", "s"]
)
@pytest.mark.parametrize("value", [32768, -32769, 65792, 2**70, 0.5, float("nan"), float("inf")])
@pytest.mark.parametrize("as_array", [False, True], ids=["list", "array"])
def test_a_value_that_is_no_word_is_refused_by_every_backend(
    backend: str, place: int, name: str, value: Any, as_array: bool
) -> None:
    """A wider number would be cut to its low 16 bits and a fraction would be lost."""
    words: list[Any] = [[256], [0], [512]]
    words[place] = np.array([value]) if as_array else [value]
    weights, centres, sigmas = words
    reason = rf"^DCLS {name} \(signed Q8.8 words\) must be whole numbers from -32768 to 32767$"
    with pytest.raises(ValueError, match=reason):
        dcls_max_forward_batch([1], weights, centres, sigmas, 1, backend=backend)
    with pytest.raises(ValueError, match=reason):
        dcls_max_forward_batch_q88([1], weights, centres, sigmas, 1)


def test_the_automatic_choice_runs_the_first_backend_of_the_order() -> None:
    """The engine's function is entered when the engine leads the order of this host."""
    order = select_backend_order("dcls_max_forward_batch_q88")
    if next(name for name in order if built_backends()[name]) != "rust":
        pytest.skip("the engine does not lead the order of this host")
    entered: list[str] = []

    def note(frame: FrameType, event: str, argument: Any) -> None:
        if event == "c_call":
            entered.append(argument.__name__)

    former = sys.getprofile()
    sys.setprofile(note)
    try:
        dcls_max_forward_batch([1], [256], [0], [512], 1)
    finally:
        sys.setprofile(former)
    assert "py_dcls_max_forward_batch_q88" in entered


@pytest.mark.parametrize("backend_name", ["auto", "python"])
def test_the_limits_of_a_word_are_accepted(backend_name: str) -> None:
    """The lowest and the highest word pass as weights, centres and widths."""
    result = dcls_max_forward_batch(
        [1, 1], [-32768, 32767], [-32768, 32767], [32767, 32767], 1, backend=backend_name
    )
    assert fields(result) == {
        "outputs_q88": [0, 0],
        "accumulators_q16_16": [0, 0],
        "overflow": [False, False],
        "active_tap_counts": [1, 1],
        "max_gates_q88": [0, 0],
    }


@pytest.mark.parametrize(
    ("weight", "centre", "sigma", "name"),
    [
        (32768, 0, 512, "weights"),
        (256, 32768, 512, "centre and sigma"),
        (256, 0, 32768, "centre and sigma"),
        (256, 0, 2**70, "centre and sigma"),
        (256, 0.5, 512, "centre and sigma"),
    ],
)
def test_the_single_contraction_reads_the_same_words(
    weight: int, centre: Any, sigma: int, name: str
) -> None:
    """One synapse follows the contract of the batch."""
    with pytest.raises(ValueError, match=rf"^DCLS {name} \(signed Q8.8 words\) must be"):
        dcls_max_forward_q88([1], [weight], centre, sigma)
    assert dcls_max_forward_q88([256, 2**70, 0], [256, 0, 256], 0, 512).active_tap_count == 2


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_every_backend_gives_the_words_of_the_reference(data: st.DataObject) -> None:
    """The arrays agree for any flags and words, given as lists or as 64-bit arrays."""
    channels, taps = data.draw(st.integers(1, 4)), data.draw(st.integers(1, 12))
    size = channels * taps
    spikes = data.draw(st.lists(FLAGS, min_size=size, max_size=size))
    weights = data.draw(st.lists(WORDS, min_size=size, max_size=size))
    centres = data.draw(st.lists(WORDS, min_size=channels, max_size=channels))
    sigmas = data.draw(st.lists(st.integers(1, 32767), min_size=channels, max_size=channels))
    expected = fields(dcls_max_forward_batch_q88(spikes, weights, centres, sigmas, taps))
    wide, narrow = (
        [np.array(words, dtype=kind) for words in (weights, centres, sigmas)]
        for kind in (np.int64, np.int16)
    )
    flags = np.array([flag != 0 for flag in spikes], dtype=np.uint8) * 7
    for name, built in built_backends().items():
        if built:
            result = dcls_max_forward_batch(spikes, wide[0], wide[1], wide[2], taps, backend=name)
            assert fields(result) == expected, name
            result = dcls_max_forward_batch(
                flags, narrow[0], narrow[1], narrow[2], taps, backend=name
            )
            assert fields(result) == expected, name
    singles = [
        dcls_max_forward_q88(
            spikes[first : first + taps], weights[first : first + taps], centre, sigma
        )
        for first, centre, sigma in zip(range(0, size, taps), centres, sigmas, strict=True)
    ]
    npt.assert_array_equal([single.output_q88 for single in singles], expected["outputs_q88"])
    npt.assert_array_equal(
        [single.accumulator_q16_16 for single in singles], expected["accumulators_q16_16"]
    )
