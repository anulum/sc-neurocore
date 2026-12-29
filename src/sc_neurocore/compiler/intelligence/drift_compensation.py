# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Analog drift compensation

"""Analog drift compensation for memristive and analog CIM targets."""

from __future__ import annotations

import math
from dataclasses import dataclass

from sc_neurocore.hdl_gen._ident import comment_text, sanitize_ident


@dataclass
class DriftCompensator:
    """Analog drift compensation parameters.

    Attributes
    ----------
    refresh_interval_ms : float
        How often to re-calibrate (ms).
    drift_rate_per_day : float
        Expected weight drift per day.
    compensation_method : str
        ``"periodic_refresh"``, ``"adaptive"``, or ``"ecc"``.
    verilog_controller : str
        Generated Verilog refresh controller.
    """

    refresh_interval_ms: float
    drift_rate_per_day: float
    compensation_method: str
    verilog_controller: str


def generate_drift_compensator(
    module_name: str,
    *,
    drift_rate_per_day: float = 0.001,
    max_drift_tolerance: float = 0.05,
    clock_freq_mhz: int = 100,
    compensation_method: str = "periodic_refresh",
) -> DriftCompensator:
    """Generate the timer that requests a refresh of drifting analog weights.

    Parameters
    ----------
    module_name : str
        Name of the module that holds the weights; the timer is ``<name>_drift_ctrl``.
    drift_rate_per_day : float, default=0.001
        Expected size of the drift per day, not its direction. Without drift the timer runs at a
        fixed interval of 1e9 ms, about 11.6 days.
    max_drift_tolerance : float, default=0.05
        Drift at which a refresh is due.
    clock_freq_mhz : int, default=100
        Clock of the timer.
    compensation_method : str, default="periodic_refresh"
        Method that the refresh starts. It is named in the text of the module; the timer is the
        same for every method.

    Returns
    -------
    DriftCompensator
        The interval and the Verilog text. ``refresh_trigger`` is high for one clock in every
        interval, and the counter has as many bits as the interval needs.

    Raises
    ------
    ValueError
        If the tolerance or the clock is not positive and finite, the drift is negative or not
        finite, or the interval is beyond the range of a float.
    """
    module_name = sanitize_ident(module_name, "module name")
    if not (0 < max_drift_tolerance < math.inf and 0 < clock_freq_mhz < math.inf):
        raise ValueError("max_drift_tolerance and clock_freq_mhz must be positive and finite")
    if not 0 <= drift_rate_per_day < math.inf:
        raise ValueError("drift_rate_per_day must be zero or more and finite")
    if drift_rate_per_day > 0:
        days_to_tolerance = max_drift_tolerance / drift_rate_per_day
        refresh_ms = days_to_tolerance * 24 * 3600 * 1000
    else:
        refresh_ms = 1e9

    clocks = refresh_ms * clock_freq_mhz * 1000
    if clocks == math.inf:
        raise ValueError("the refresh interval is beyond the range of a float")
    cycles = max(1, int(clocks))
    width = cycles.bit_length()

    v = [
        f"// Drift compensation controller for {module_name}",
        f"// SC-NeuroCore — {comment_text(compensation_method)} method",
        f"// Refresh every {refresh_ms:.0f} ms ({cycles} cycles)",
        "",
        f"module {module_name}_drift_ctrl (",
        "    input  wire clk,",
        "    input  wire rst,",
        "    output reg  refresh_trigger,",
        "    output reg  [31:0] refresh_count",
        ");",
        "",
        f"    localparam [{width - 1}:0] REFRESH_CYCLES = {width}'d{cycles};",
        f"    reg [{width - 1}:0] counter;",
        "",
        "    always @(posedge clk or posedge rst) begin",
        "        if (rst) begin",
        "            counter <= 0;",
        "            refresh_trigger <= 0;",
        "            refresh_count <= 0;",
        "        end else begin",
        f"            if (counter == REFRESH_CYCLES - {width}'d1) begin",
        "                counter <= 0;",
        "                refresh_trigger <= 1;",
        "                refresh_count <= refresh_count + 1;",
        "            end else begin",
        f"                counter <= counter + {width}'d1;",
        "                refresh_trigger <= 0;",
        "            end",
        "        end",
        "    end",
        "",
        "endmodule",
    ]

    return DriftCompensator(
        refresh_interval_ms=round(refresh_ms, 2),
        drift_rate_per_day=drift_rate_per_day,
        compensation_method=compensation_method,
        verilog_controller="\n".join(v),
    )
