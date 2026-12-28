# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestQ412Precision from former test_cosim_lif.py

"""Check the leaky integrate-and-fire model at Q4.12 precision in simulation."""

from __future__ import annotations

import pytest
import subprocess
import sys
from sc_neurocore.compiler.equation_compiler import (
    Q88,
    compile_to_verilog,
    generate_testbench,
)
from sc_neurocore.neurons.equation_builder import from_equations
from tests.cosim_lif_support import (
    _INPUT_CURRENT,
    _N_STEPS,
)
from tests.cosim_support import (
    _lif_schema_precision_values,
    _python_spike_count,
    _verilog_spike_count,
    _verilog_spike_count_q412,
    HAS_IVERILOG,
    simulate,
)
from tools.host_limits import time_limit


def _scaled_lif_count(drive: float = _INPUT_CURRENT) -> int:
    """Run the same LIF in units of 16 mV and 2 ms so all operands fit Q4.12."""
    neuron = from_equations(
        "dv/dt = -(v - v_rest) / tau_m + I",
        params={"v_rest": -65 / 16, "tau_m": 10 / 2},
        init={"v": -65 / 16},
        threshold="v > -3.125",
        reset="v = v_rest",
        dt=1 / 2,
    )
    current = drive * 2 / 16
    name = "scaled_lif"
    rtl = compile_to_verilog(neuron, name, data_width=16, fraction=12)
    tb = generate_testbench(neuron, name, n_steps=_N_STEPS, input_current=current, fraction=12)
    assert sum(neuron.step(I=current) for _ in range(_N_STEPS)) == _python_spike_count(
        "lif", _N_STEPS, drive
    )
    return simulate(rtl, tb, name)


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
class TestQ412Precision:
    """Q4.12 precision mode: 4 integer + 12 fractional bits.

    Q4.12 has 1/4096 ≈ 0.00024 resolution (16× finer than Q8.8),
    which dramatically reduces the quantization gap at the cost of
    a narrower integer range ([-8, +7.9997] vs [-128, +127.996]).
    """

    def test_lif_q412_spikes(self) -> None:
        """Reject the raw drive and require the rescaled LIF to spike."""
        with pytest.raises(ValueError, match=r"parameter v_rest=-65\.0 outside signed Q4\.12"):
            _verilog_spike_count_q412("lif", _N_STEPS, _INPUT_CURRENT)
        # The scaled LIF divides the drive by eight. Exercise the raw current
        # on a model whose own parameters fit before checking spike parity.
        with pytest.raises(ValueError, match="input_current"):
            _scaled_lif_count(_INPUT_CURRENT * 8)
        vlog_spikes = _scaled_lif_count()
        assert vlog_spikes == _python_spike_count("lif", _N_STEPS, _INPUT_CURRENT) > 0

    @pytest.mark.parametrize("drive", [2.0, 5.0, _INPUT_CURRENT])
    def test_lif_q412_near_python(self, drive: float) -> None:
        """Compare the rescaled Q4.12 spike count with the original Python LIF."""
        py_spikes = _python_spike_count("lif", _N_STEPS, drive)
        vlog_spikes = _scaled_lif_count(drive)

        assert py_spikes == vlog_spikes
        gap_pct = abs(py_spikes - vlog_spikes) / max(py_spikes, 1) * 100
        print(
            f"\n  Q4.12 co-sim LIF: Python={py_spikes}, Verilog={vlog_spikes}, "
            f"gap={abs(py_spikes - vlog_spikes)} ({gap_pct:.1f}%)"
        )

        # Q4.12 should be within 5% of Python
        assert gap_pct < 5.0, (
            f"Q4.12 gap too large: {gap_pct:.1f}% (Python={py_spikes}, Verilog={vlog_spikes})"
        )

    def test_q412_vs_q88_comparison(self) -> None:
        """Compare Q4.12 vs Q8.8 accuracy for LIF.

        With the division fix and look-ahead threshold, both Q8.8 and Q4.12
        achieve near-perfect accuracy for LIF. This test verifies both
        formats are within 5% of Python and documents the comparison.
        """
        py_spikes = _python_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        q88_spikes = _verilog_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        q412_spikes = _scaled_lif_count()

        gap_q88 = abs(py_spikes - q88_spikes)
        gap_q412 = abs(py_spikes - q412_spikes)

        print(
            f"\n  Precision comparison LIF:"
            f"\n    Q8.8:  Python={py_spikes}, Verilog={q88_spikes}, gap={gap_q88}"
            f"\n    Q4.12: Python={py_spikes}, Verilog={q412_spikes}, gap={gap_q412}"
        )

        # Both should be within 5% of Python
        pct_q88 = gap_q88 / max(py_spikes, 1) * 100
        pct_q412 = gap_q412 / max(py_spikes, 1) * 100
        assert pct_q88 < 5.0, f"Q8.8 gap too large: {pct_q88:.1f}%"
        assert pct_q412 < 5.0, f"Q4.12 gap too large: {pct_q412:.1f}%"

    def test_q412_zero_current_lif_is_range_classified(self) -> None:
        """Q4.12 LIF zero-current is a range mismatch, not a parity claim."""
        params = _lif_schema_precision_values()
        q412 = Q88(data_width=16, fraction=12)
        incompatible = {
            name for name, value in params.items() if not q412.min_value <= value <= q412.max_value
        }
        report = q412.precision_report(dt=1.0, params=params)

        assert q412.min_value == pytest.approx(-8.0)
        assert q412.max_value == pytest.approx(7.999755859375)
        assert incompatible == {"v_rest", "tau_m", "v"}
        assert "Underflow: v_rest=-65.0 below Q4.12 min=-8.0000" in report
        assert "Overflow: tau_m=10.0 exceeds Q4.12 max=7.9998" in report
        assert "Underflow: v=-65.0 below Q4.12 min=-8.0000" in report

        cli = subprocess.run(
            [sys.executable, "-m", "sc_neurocore.neurons", "precision", "lif"],
            capture_output=True,
            check=True,
            text=True,
            timeout=time_limit(30),
        )
        compatible_line = next(
            line for line in cli.stdout.splitlines() if line.startswith("Compatible modes:")
        )
        assert "Q4.12" not in compatible_line
        assert "Q8.8" in compatible_line
        assert "Q16.16" in compatible_line
