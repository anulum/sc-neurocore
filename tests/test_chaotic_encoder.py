# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the bitstream encoder in chaotic mode

"""The bitstream encoder with the logistic map as its source of numbers."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.utils.bitstreams import BitstreamEncoder

_LENGTH = 10_000
#: Six standard deviations of a share of bits whose sum varies up to 2.2 times as much as for
#: independent ones.
_TOLERANCE = 6.0 * np.sqrt(2.2 * 0.25 / _LENGTH)


def _encoder(seed: int | None, length: int = _LENGTH) -> BitstreamEncoder:
    """Return a chaotic encoder for values from -1 to 3."""
    return BitstreamEncoder(x_min=-1.0, x_max=3.0, length=length, mode="chaotic", seed=seed)


@pytest.mark.parametrize("seed", [None, 0, 42, 249, 499, 749, -5, 2**40])
def test_every_seed_encodes_the_value(seed: int | None) -> None:
    """The share of ones is the place of the value in its range, whatever the seed.

    A start at 1/4, 1/2 or 3/4 would leave the map at one value and the bits all alike.
    """
    encoder = _encoder(seed)
    for value, share in ((-0.6, 0.1), (1.0, 0.5), (2.6, 0.9)):
        bits = encoder.encode(value)
        assert bits.shape == (_LENGTH,) and bits.dtype == np.uint8
        assert bits.mean() == pytest.approx(share, abs=_TOLERANCE)
        assert encoder.decode(bits) == pytest.approx(value, abs=4.0 * _TOLERANCE)


def test_the_ends_of_the_range_are_exact() -> None:
    """The smallest value gives only zeros and the largest only ones."""
    encoder = _encoder(42, 200)
    assert not encoder.encode(-1.0).any()
    assert encoder.encode(3.0).all()


def test_a_seed_names_one_stream() -> None:
    """Equal seeds repeat the stream, and other seeds give another one."""
    first = _encoder(1, 200).encode(1.0)
    np.testing.assert_array_equal(first, _encoder(1, 200).encode(1.0))
    for other in (2, 998, 1995):
        assert not np.array_equal(first, _encoder(other, 200).encode(1.0))


def test_streams_of_two_seeds_multiply() -> None:
    """The AND of two streams from different seeds has the product of their shares."""
    product = _encoder(1).encode(0.2) & _encoder(2).encode(0.6)
    assert product.mean() == pytest.approx(0.3 * 0.4, abs=_TOLERANCE)
