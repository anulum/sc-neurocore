# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRuntimeConfig from former test_sc_runtime.py

"""Focused suite: TestRuntimeConfig from former test_sc_runtime.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.control.sc_runtime import (
    DecorrelatorType,
    ECCMode,
    RuntimeConfig,
    SCRuntimeEngine,
)


class TestRuntimeConfig:
    """The runtime configuration and its lengths."""

    def test_default_values(self) -> None:
        """The default is 256 bits, LFSR and no error correction."""
        c = RuntimeConfig()
        assert c.bitstream_length == 256
        assert c.decorrelator == DecorrelatorType.LFSR
        assert not c.ecc_enabled

    def test_effective_length_no_ecc(self) -> None:
        """Without error correction the length is unchanged."""
        c = RuntimeConfig(bitstream_length=256, ecc_enabled=False)
        assert c.effective_length == 256

    def test_effective_length_with_ecc(self) -> None:
        """Hamming adds three bits per four data bits."""
        c = RuntimeConfig(bitstream_length=256, ecc_enabled=True, ecc_mode=ECCMode.HAMMING)
        assert c.effective_length == 256 + (256 // 4) * 3

    def test_effective_length_secded(self) -> None:
        """SECDED adds four bits per four data bits."""
        c = RuntimeConfig(bitstream_length=256, ecc_enabled=True, ecc_mode=ECCMode.SECDED)
        assert c.effective_length == 256 + (256 // 4) * 4

    def test_effective_length_parity(self) -> None:
        """Parity adds one bit per eight data bits."""
        c = RuntimeConfig(bitstream_length=256, ecc_enabled=True, ecc_mode=ECCMode.PARITY)
        assert c.effective_length == 256 + (256 // 8)

    def test_copy_independent(self) -> None:
        """Changing a copy leaves the original unchanged."""
        c = RuntimeConfig(bitstream_length=512)
        d = c.copy()
        d.bitstream_length = 1024
        assert c.bitstream_length == 512

    def test_copy_preserves_ecc_mode(self) -> None:
        """A copy keeps the error-correction mode."""
        c = RuntimeConfig(ecc_mode=ECCMode.SECDED)
        d = c.copy()
        assert d.ecc_mode == ECCMode.SECDED

    @pytest.mark.parametrize("mode", [ECCMode.HAMMING, ECCMode.SECDED, ECCMode.PARITY])
    @pytest.mark.parametrize("length", [1, 8, 10, 15])
    def test_effective_length_is_the_length_of_a_protected_stream(
        self, mode: ECCMode, length: int
    ) -> None:
        """A last group that is not full is stored in full."""
        config = RuntimeConfig(bitstream_length=length, ecc_enabled=True, ecc_mode=mode)
        protected = SCRuntimeEngine(config).protect(np.ones(length, dtype=np.uint8))
        assert config.effective_length == len(protected)

    def test_further_bits_of_the_storage_count_with_a_code(self) -> None:
        """Bits that the storage adds belong to a protected stream only."""
        protected = RuntimeConfig(bitstream_length=8, ecc_enabled=True, ecc_overhead_bits=5)
        assert protected.effective_length == 14 + 5
        assert RuntimeConfig(bitstream_length=8, ecc_overhead_bits=5).effective_length == 8
