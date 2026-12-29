# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDriftCompensation from former test_intelligence_drift_compensation.py

"""Focused suite: TestDriftCompensation from former test_intelligence_drift_compensation.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.neuron_rtl_support import needs_icarus, simulate

BENCH = """
module bench;
    reg clk = 0, rst = 1;
    wire due;
    wire [31:0] count;
    integer clocks, last = 0;
    timer_drift_ctrl dut(.clk(clk), .rst(rst), .refresh_trigger(due), .refresh_count(count));
    initial begin
        #1 clk = 1; #1 clk = 0; rst = 0;
        dut.counter = START;
        for (clocks = 1; clocks <= CLOCKS; clocks = clocks + 1) begin
            #1 clk = 1; #1 clk = 0;
            if (due) begin
                $display("%0d %0d", clocks - last, count);
                last = clocks;
            end
        end
        $finish(0);
    end
endmodule
"""


class TestDriftCompensation:
    """Analog drift compensation controller."""

    def test_basic_compensator(self) -> None:
        """The compensator emits a controller module and a refresh interval."""
        from sc_neurocore.compiler.intelligence import (
            generate_drift_compensator,
        )

        d = generate_drift_compensator("sc_analog")
        assert "module sc_analog_drift_ctrl" in d.verilog_controller
        assert "endmodule" in d.verilog_controller
        assert d.refresh_interval_ms > 0
        assert d.compensation_method == "periodic_refresh"

    def test_fast_drift(self) -> None:
        """Fast drift shortens the refresh interval."""
        from sc_neurocore.compiler.intelligence import (
            generate_drift_compensator,
        )

        d = generate_drift_compensator(
            "sc_rram",
            drift_rate_per_day=0.1,
            max_drift_tolerance=0.01,
        )
        # Should refresh very frequently
        assert d.refresh_interval_ms < 10_000_000

    def test_verilog_contains_counter(self) -> None:
        """The controller counts cycles to its refresh trigger."""
        from sc_neurocore.compiler.intelligence import (
            generate_drift_compensator,
        )

        d = generate_drift_compensator("sc_mem")
        assert "counter" in d.verilog_controller
        assert "refresh_trigger" in d.verilog_controller
        assert "REFRESH_CYCLES" in d.verilog_controller

    @needs_icarus
    @pytest.mark.parametrize(("cycles", "width"), [(1, 1), (2, 2), (5, 3), (8, 4)])
    def test_a_refresh_comes_once_in_every_interval(
        self, cycles: int, width: int, tmp_path: Path
    ) -> None:
        """The trigger comes after exactly the stated number of clocks, again and again."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        d = generate_drift_compensator(
            "timer",
            max_drift_tolerance=(cycles + 0.5) / 86400e6,
            drift_rate_per_day=1.0,
            clock_freq_mhz=1,
        )
        assert f"REFRESH_CYCLES = {width}'d{cycles};" in d.verilog_controller
        bench = BENCH.replace("START", "0").replace("CLOCKS", str(3 * cycles))
        assert simulate(tmp_path, bench, d.verilog_controller) == [
            f"{cycles} {count}" for count in (1, 2, 3)
        ]

    def test_an_interval_below_one_clock_is_one_clock(self) -> None:
        """The timer cannot be faster than its clock."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        d = generate_drift_compensator("timer", max_drift_tolerance=1e-30)
        assert "REFRESH_CYCLES = 1'd1;" in d.verilog_controller

    @needs_icarus
    def test_the_counter_reaches_an_interval_of_fifty_days(self, tmp_path: Path) -> None:
        """The default interval needs 49 bits; near its end the refresh comes on time."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        d = generate_drift_compensator("timer")
        assert d.refresh_interval_ms == 50 * 86400 * 1000
        cycles = 432_000_000_000_000
        assert f"REFRESH_CYCLES = 49'd{cycles};" in d.verilog_controller
        bench = BENCH.replace("START", f"49'd{cycles - 3}").replace("CLOCKS", "40")
        assert simulate(tmp_path, bench, d.verilog_controller) == ["3 1"]

    @pytest.mark.parametrize(
        ("tolerance", "clock_mhz"),
        [(0.0, 100), (float("nan"), 100), (float("inf"), 100), (0.05, 0)],
    )
    def test_an_interval_without_length_is_refused(self, tolerance: float, clock_mhz: int) -> None:
        """A tolerance or a clock that is not positive and finite gives no interval."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        with pytest.raises(ValueError, match="must be positive and finite"):
            generate_drift_compensator(
                "timer", max_drift_tolerance=tolerance, clock_freq_mhz=clock_mhz
            )

    @pytest.mark.parametrize("rate", [-0.02, float("nan"), float("inf")])
    def test_a_drift_without_a_size_is_refused(self, rate: float) -> None:
        """A negative or unknown drift was taken for none, an infinite one for a refresh a clock."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        with pytest.raises(ValueError, match="drift_rate_per_day must be zero or more and finite"):
            generate_drift_compensator("timer", drift_rate_per_day=rate)

    def test_an_interval_beyond_a_float_is_refused(self) -> None:
        """The smallest drift asks for an interval that no float holds."""
        from sc_neurocore.compiler.intelligence import generate_drift_compensator

        with pytest.raises(ValueError, match="beyond the range of a float"):
            generate_drift_compensator("timer", drift_rate_per_day=5e-324)
