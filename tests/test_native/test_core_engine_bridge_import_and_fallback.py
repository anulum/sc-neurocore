# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The core-engine bridge without a usable library

"""Import of the core-engine bridge without a usable library, and what it computes then."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from core_engine_bridge_support import bridge_beside

from sc_neurocore._native import core_engine_bridge


def test_a_library_that_cannot_be_loaded_leaves_the_python_fallback(tmp_path: Path) -> None:
    """The bridge imports beside a damaged library and computes without it."""
    damaged = tmp_path / "damaged.so"
    damaged.write_bytes(b"\x7fELF and nothing behind it")
    bridge = bridge_beside(tmp_path / "beside_a_damaged_library", damaged)
    assert bridge.is_available() is False
    assert bridge.sc_multiply(0b1010, 0b1100) == 0b1000


def test_get_lib_raises_when_unloaded(plain_bridge: ModuleType) -> None:
    """Reject native dispatch when no core engine library is loaded."""
    with pytest.raises(RuntimeError, match="not loaded"):
        plain_bridge._get_lib()


def test_python_scc_fallback_honours_logical_bit_length(plain_bridge: ModuleType) -> None:
    """Only the bits within the given length take part in the correlation."""
    correlation = plain_bridge.sc_scc_packed
    assert correlation([0b1010_1010], [0b1010_1010], bit_length=8) == pytest.approx(1.0)
    assert correlation([0b1010_1010], [0b0101_0101], bit_length=8) == pytest.approx(-1.0)
    dirty = [0xFFFF_FFFF_FFFF_FF0F]
    assert correlation(dirty, dirty, bit_length=8) == pytest.approx(1.0)


def test_lfsr_and_scc_python_fallbacks_when_engine_absent(plain_bridge: ModuleType) -> None:
    """A stream of the Python register correlates fully with itself."""
    packed = plain_bridge.lfsr_encode_packed(seed=1, threshold=0x8000, bit_length=128)
    assert packed.dtype == np.uint64
    correlation = plain_bridge.sc_scc_packed_np(packed, packed, bit_length=128)
    assert correlation == pytest.approx(1.0)


def test_python_lfsr_fallback_escapes_zero_state() -> None:
    """Preserve progress if a direct helper call starts from the invalid zero state."""
    words = core_engine_bridge._python_lfsr_encode_packed(seed=0, threshold=1, bit_length=2)
    assert words == [1]
