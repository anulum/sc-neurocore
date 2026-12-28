# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDtUnderflowGuard from former test_equation_compiler.py

"""Focused suite: TestDtUnderflowGuard from former test_equation_compiler.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equation_compiler import (
    compile_to_verilog,
)
from sc_neurocore.neurons.equation_builder import (
    from_equations,
)


class TestDtUnderflowGuard:
    """Q8.8 fixed-point dt underflow detection (issue: silent dead Verilog)."""

    def test_dt_underflow_raises_value_error(self) -> None:
        """A dt below the smallest representable Q8.8 value must raise."""
        neuron = from_equations(
            "dv/dt = -v/tau",
            threshold="v > -50",
            reset="v = -65",
            params={"tau": 10.0},
            init={"v": -65.0},
            dt=0.001,  # 0.001 * 256 = 0.256 → 0 in Q8.8
        )
        with pytest.raises(ValueError, match="underflows in Q8.8"):
            compile_to_verilog(neuron)

    def test_dt_underflow_message_actionable(self) -> None:
        """The error must name the smallest representable value and suggest a fix."""
        neuron = from_equations(
            "dv/dt = -v/tau",
            threshold="v > -50",
            reset="v = -65",
            params={"tau": 10.0},
            init={"v": -65.0},
            dt=0.0001,
        )
        with pytest.raises(ValueError) as excinfo:
            compile_to_verilog(neuron)
        msg = str(excinfo.value)
        assert "0.00390625" in msg  # 1/256, the Q8.8 minimum
        assert "dt=1.0" in msg  # one of the suggested values
        assert "fraction=12" in msg  # the alternative format suggestion

    def test_dt_at_minimum_q88_compiles(self) -> None:
        """A dt of exactly 1/256 must compile (smallest valid Q8.8 value)."""
        neuron = from_equations(
            "dv/dt = -v/tau",
            threshold="v > -50",
            reset="v = -65",
            params={"tau": 10.0},
            init={"v": -65.0},
            dt=1.0 / 256,  # smallest non-zero Q8.8 value
        )
        verilog = compile_to_verilog(neuron)
        # Verify the dt multiplier is non-zero (16'sd1 in Q8.8)
        assert "* 16'sd1;" in verilog or "* 16'sd1\n" in verilog or "16'sd1)" in verilog

    def test_dt_zero_does_not_raise(self) -> None:
        """dt=0 is a degenerate but legal case (no advancement) — must not raise."""
        neuron = from_equations(
            "dv/dt = -v/tau",
            threshold="v > -50",
            reset="v = -65",
            params={"tau": 10.0},
            init={"v": -65.0},
            dt=0.0,
        )
        # No raise; the resulting Verilog will have * 16'sd0 by design
        verilog = compile_to_verilog(neuron)
        assert "16'sd0;" in verilog or "16'sd0\n" in verilog or "16'sd0)" in verilog

    def test_wider_fraction_accepts_smaller_dt(self) -> None:
        """Q4.12 (fraction=12) should accept dt values that fail in Q8.8."""
        neuron = from_equations(
            "dv/dt = -v/tau",
            threshold="v > -3.125",
            reset="v = -4.0625",
            params={"tau": 5.0},
            init={"v": -4.0625},
            dt=0.001,  # would fail in Q8.8 but ok in Q4.12 (0.001*4096 ≈ 4)
        )
        with pytest.raises(ValueError, match="underflows"):
            compile_to_verilog(neuron, fraction=8)
        verilog = compile_to_verilog(neuron, fraction=12)
        # 0.001 * 4096 = 4.096 → 4 in Q4.12; assert non-zero dt multiplier
        assert "* 16'sd4;" in verilog

    def test_cli_default_dt_no_longer_underflows(self, tmp_path: Path) -> None:
        """CLI compile with no --dt must succeed (default changed from 0.001 to 1.0)."""
        command = ["compile", "dv/dt = -v/tau", "--threshold", "v > -50", "--reset", "v = -65"]
        model = ["--params", "tau=10", "--init", "v=-65", "--module-name", "lif_default_dt"]
        assert main([*command, *model, "-o", str(tmp_path)]) == 0
        # Default dt=1.0 → 16'sd256 in Q8.8
        assert "* 16'sd256" in (tmp_path / "lif_default_dt.v").read_text(encoding="utf-8")

    def test_cli_explicit_dt_001_is_refused_with_exit_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Explicit --dt 0.001 is refused by the CLI, which names the lost step and writes nothing."""
        command = ["compile", "dv/dt = -v/tau", "--threshold", "v > -50", "--reset", "v = -65"]
        model = ["--params", "tau=10", "--init", "v=-65", "--dt", "0.001"]
        assert main([*command, *model, "-o", str(tmp_path)]) == 1
        assert list(tmp_path.iterdir()) == []
        diagnostic = capsys.readouterr().out
        assert "Error: equation format: Q8.8: time step dt=0.001 becomes 0.0" in diagnostic

    def test_cli_direct_map_does_not_integrate_dt(self, tmp_path: Path) -> None:
        """A discrete CLI map emits identical RTL across unused time scales."""
        command = ["compile", "dv/dt = v + I", "--method", "map", "--init", "v=0"]
        outputs = []
        for step in ("1.0", "0.001", "128"):
            target = tmp_path / step
            arguments = [*command, "--module-name", "direct_map", "--dt", step, "-o", str(target)]
            assert main(arguments) == 0
            outputs.append((target / "direct_map.v").read_bytes())
        assert outputs[0] == outputs[1] == outputs[2]
