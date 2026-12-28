# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Q8.8 reference for learnable spacings (DCLS)

"""DCLS Q8.8 reference and PyTorch cosimulation contract."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from cosim_dcls_q88_vs_pytorch import (
    dcls_q88_reference,
    run_deterministic_suite,
    tent_gate_q88,
)


def test_tent_gate_matches_delay_kernel_special_cases() -> None:
    """The gate is one at its centre, one half at half its width and zero outside."""
    assert tent_gate_q88(1, centre_q88=256, sigma_q88=512) == 256
    assert tent_gate_q88(0, centre_q88=256, sigma_q88=512) == 128
    assert tent_gate_q88(3, centre_q88=256, sigma_q88=512) == 0


def test_dcls_three_tap_accumulator_matches_hand_computation() -> None:
    """Three taps add up to the value that was computed by hand."""
    result = dcls_q88_reference([1, 1, 1], [256, 128, -64], 256, 512)
    assert result["accumulator_q16_16"] == 57_344
    assert result["output_q88"] == 224
    assert result["active_tap_count"] == 3
    assert result["max_gate_q88"] == 256
    assert result["overflow"] is False


def test_dcls_invalid_sigma_fails_closed() -> None:
    """A width of zero is refused."""
    with pytest.raises(ValueError, match="sigma must be positive"):
        dcls_q88_reference([1], [256], 0, 0)


def test_dcls_deterministic_suite_matches_pytorch_when_available() -> None:
    """Every fixed case passes, and agrees with PyTorch where it is installed."""
    report = run_deterministic_suite(require_torch=False)
    assert report["cases_passed"] == report["case_count"]
    assert report["max_abs_accumulator_diff"] == 0
    if report["pytorch_available"]:
        assert all(item["pytorch"] is not None for item in report["comparisons"])
