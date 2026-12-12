# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestQFormat from former test_quantizer.py

"""Focused suite: TestQFormat from former test_quantizer.py."""

from __future__ import annotations

import pytest
from sc_neurocore.compiler.quantizer import (
    QFormat,
)


class TestQFormat:
    """The fixed-point Q format description."""

    def test_parse_q88(self) -> None:
        """Q8.8 parses to 8 integer and 8 fraction bits."""
        q = QFormat.from_string("Q8.8")
        assert q.integer_bits == 8
        assert q.fraction_bits == 8
        assert q.total_bits == 16
        assert q.scale == 256

    def test_parse_q4_12(self) -> None:
        """Q4.12 parses to 16 bits with a scale of 4096."""
        q = QFormat.from_string("Q4.12")
        assert q.total_bits == 16
        assert q.scale == 4096

    def test_range_q88(self) -> None:
        """Q8.8 spans -128 to just under 128."""
        q = QFormat.from_string("Q8.8")
        assert q.min_val == -128.0
        assert q.max_val == pytest.approx(127.99609375)
        assert q.min_value == q.min_val
        assert q.max_value == q.max_val
        assert q.q_label == "Q8.8"

    def test_invalid_format_raises(self) -> None:
        """A malformed format string is rejected."""
        with pytest.raises(ValueError, match="Expected format"):
            QFormat.from_string("float32")

    def test_invalid_bit_contracts_raise(self) -> None:
        """Impossible bit counts are rejected."""
        with pytest.raises(ValueError, match="sign bit"):
            QFormat(0, 8)
        with pytest.raises(ValueError, match="non-negative"):
            QFormat(8, -1)
        with pytest.raises(TypeError, match="integer_bits"):
            QFormat(True, 8)


@pytest.mark.parametrize(("width", "fraction"), [(54, 53), (55, 54), (64, 63), (64, 32), (64, 0)])
def test_signed_endpoints_match_hardware_contracts(width: int, fraction: int) -> None:
    """Reports must never advertise a positive sign bit as a usable input."""
    import math

    from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
    from sc_neurocore.neurons.equation_builder import from_equations

    fmt = QFormat(width - fraction, fraction)
    upper = float(1 << (fmt.integer_bits - 1))
    last = math.nextafter(upper, 0.0)
    neuron = from_equations("dv/dt = I", init={"v": 0.0}, dt=1.0 if fraction == 0 else 0.5)
    contract = hardware_numeric_contract(neuron, fmt, function_lowering="v2")
    assert fmt.max_val == fmt.max_value == last
    assert contract.to_public_dict()["max_value"] == last
    assert contract.arithmetic is not None
    assert contract.arithmetic["max_value"] == last


@pytest.mark.parametrize("signed", [False, True])
def test_wide_profile_and_overflow_proof_reject_exclusive_limit(signed: bool) -> None:
    """Profiles and the static checker agree at and just below the upper boundary."""
    import math

    from sc_neurocore.compiler.overflow_proof import prove_no_overflow
    from sc_neurocore.compiler.platforms.registry import HardwareProfile
    from sc_neurocore.compiler.precision_config import PrecisionConfig

    config = PrecisionConfig(64, 63, signed)
    profile = HardwareProfile("test", "generic", "model", "simulation", 64, 63, signed)
    upper = 1.0 if signed else 2.0
    last = math.nextafter(upper, 0.0)
    assert config.max_value == profile.max_value == last
    assert config.can_represent(last)
    assert not config.can_represent(upper)
    assert PrecisionConfig(64, 0, signed).can_represent((1 << (64 - int(signed))) - 1)
    assert config.encode(1e308) == (1 << (64 - int(signed))) - 1
    assert prove_no_overflow("x", {"x": (0.0, last)}, 64, 63, signed).proven_safe
    unsafe = prove_no_overflow("x", {"x": (0.0, upper)}, 64, 63, signed)
    assert not unsafe.proven_safe
    assert unsafe.margin_hi < 0


def test_precision_encoding_promotes_numpy_scalars_before_scaling() -> None:
    """Using NumPy scalar arithmetic here would wrap or overflow the intermediate."""
    from fractions import Fraction

    import numpy as np

    from sc_neurocore.compiler.precision_config import PrecisionConfig

    config = PrecisionConfig(64, 63)
    assert config.encode(np.int64(1)) == (1 << 63) - 1
    assert config.encode(np.float32(0.5)) == 1 << 62
    upper = np.longdouble(1)
    last = np.nextafter(upper, np.longdouble(0))
    assert not config.can_represent(upper)
    assert config.encode(upper) == (1 << 63) - 1
    numerator, denominator = last.as_integer_ratio()
    scaled = numerator << 63
    assert config.can_represent(last) == (scaled <= ((1 << 63) - 1) * denominator)
    assert config.encode(last) == min(round(Fraction(scaled, denominator)), (1 << 63) - 1)
    assert not config.can_represent(np.longdouble(np.nan))
