# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCocotbGen from former test_deployment.py

"""Focused suite: TestCocotbGen from former test_deployment.py."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.compiler.deployment import (
    generate_cocotb_testbench,
)


class TestCocotbGen:
    """Test Cocotb testbench generation."""

    def test_generates_testbench(self) -> None:
        """Should produce valid Cocotb Python code."""
        tb = generate_cocotb_testbench("sc_lif")
        assert "import cocotb" in tb
        assert "@cocotb.test()" in tb

    def test_spike_test(self) -> None:
        """Should include a spike detection test."""
        tb = generate_cocotb_testbench("sc_lif")
        assert "test_sc_lif_spikes" in tb
        assert "spike_count" in tb

    def test_zero_current_test(self) -> None:
        """Should include a zero-current no-spike test."""
        tb = generate_cocotb_testbench("sc_lif")
        assert "test_sc_lif_no_spike_zero_current" in tb

    def test_reset_test(self) -> None:
        """Should include a reset test."""
        tb = generate_cocotb_testbench("sc_lif")
        assert "test_sc_lif_reset_clears_state" in tb

    def test_clock_setup(self) -> None:
        """Should set up a clock."""
        tb = generate_cocotb_testbench("sc_lif")
        assert "Clock(dut.clk" in tb

    def test_custom_params(self) -> None:
        """Custom step count and current should be reflected."""
        tb = generate_cocotb_testbench("sc_lif", n_steps=500, input_current=100.0)
        assert "500" in tb
        assert "25600" in tb  # 100.0 * 256 = 25600

    def test_custom_module_name(self) -> None:
        """Custom module name should propagate."""
        tb = generate_cocotb_testbench("sc_izh_loihi")
        assert "test_sc_izh_loihi_spikes" in tb

    @pytest.mark.parametrize(
        "current",
        [
            128.0,
            -129.0,
            math.nextafter(127.99609375, math.inf),
            math.nextafter(-128.0, -math.inf),
            math.nan,
            math.inf,
            -math.inf,
        ],
    )
    def test_unrepresentable_drive_is_rejected(self, current: float) -> None:
        """Reject invalid values even when rounding would hide an excursion."""
        with pytest.raises(ValueError, match="input_current"):
            generate_cocotb_testbench("sc_lif", input_current=current)

    @pytest.mark.parametrize(
        "width, fraction, current, code",
        [
            (16, 8, -128.0, -32768),
            (16, 8, 127.99609375, 32767),
            (16, 8, 1.5 / 256, 2),
            (16, 8, -2.5 / 256, -2),
            (64, 63, math.nextafter(1.0, 0.0), (1 << 63) - 1024),
        ],
    )
    def test_drive_uses_the_selected_signed_word(
        self, width: int, fraction: int, current: float, code: int
    ) -> None:
        """Both current-driven tests must use the correct signed integer code."""
        source = generate_cocotb_testbench(
            "sc_lif", data_width=width, fraction=fraction, input_current=current
        )
        compile(source, "test_sc_lif.py", "exec")
        assert source.splitlines().count(f"    dut.I_t.value = {code}") == 2
        assert f"len(dut.I_t) == {width}" in source

    def test_wide_rail_does_not_round_up(self) -> None:
        """The exact positive Q1.63 limit is below the float 1.0."""
        with pytest.raises(ValueError, match=r"input_current=1.0.*Q1\.63"):
            generate_cocotb_testbench("sc_lif", data_width=64, fraction=63, input_current=1.0)

    def test_word_geometry(self) -> None:
        """Refuse an impossible binary point even for a zero drive."""
        with pytest.raises(ValueError, match="fraction"):
            generate_cocotb_testbench("sc_lif", data_width=8, fraction=9, input_current=0.0)
