# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Constraint file generation

"""Write the timing constraints of an FPGA build as XDC or SDC.

Both formats are Tcl. The delays name either the ports of a module compiled with
``control_ports=True`` or every port that a given Verilog source declares.
"""

from __future__ import annotations

import math
from typing import Literal

from sc_neurocore.hdl_gen._ident import sanitize_ident

from .equivalence_miter import _port_declarations

_CONTROL_PORT_OUTPUTS = ("spike_out",)
_MULTICYCLE_HINTS = (
    "",
    "# ── DSP Multicycle (if pipelined) ───────────────────────",
    "# set_multicycle_path 2 -setup -from [get_cells -hier *_mul*] -to [get_cells -hier *_t*]",
    "# set_multicycle_path 1 -hold -from [get_cells -hier *_mul*] -to [get_cells -hier *_t*]",
)


def _ports_of(
    verilog: str, module_name: str, clock_port: str, reset_port: str
) -> tuple[list[str], list[str]]:
    """Return the inputs without clock and reset, and the outputs, as Tcl patterns."""
    patterns: dict[str, dict[str, str]] = {"input": {}, "output": {}}
    for name, declaration in _port_declarations(verilog, module_name):
        pattern = name if declaration.group("msb") is None else f"{{{name}[*]}}"
        patterns[declaration.group("direction")][name] = pattern
    inputs = patterns["input"]
    for role, port in (("clock_port", clock_port), ("reset_port", reset_port)):
        if port not in inputs:
            raise ValueError(
                f"{role} {port!r} is not an input of module {module_name!r}, "
                f"which has the inputs {', '.join(inputs) or 'none'}"
            )
    return (
        [pattern for name, pattern in inputs.items() if name not in {clock_port, reset_port}],
        list(patterns["output"].values()),
    )


def generate_constraints(
    module_name: str,
    *,
    target_freq_mhz: float = 100.0,
    format: Literal["xdc", "sdc"] = "xdc",
    clock_port: str = "clk",
    reset_port: str = "rst",
    data_width: int = 16,
    verilog: str | None = None,
) -> str:
    """Write the clock, the port delays and the reset exception of a top module.

    Every delay is a fifth of the clock period. A tool refuses a constraint whose
    port does not exist, so give ``verilog`` for every top other than a neuron
    compiled with ``control_ports=True``: a bus wrapper, a neuron with parameter
    inputs or one without control ports.

    Parameters
    ----------
    module_name : str
        Top-level module name.
    target_freq_mhz : float, default=100.0
        Target clock frequency in MHz.
    format : Literal["xdc", "sdc"], default="xdc"
        ``"xdc"`` for Xilinx Vivado, ``"sdc"`` for Intel Quartus and tools that
        read Synopsys design constraints.
    clock_port : str, default="clk"
        Name of the clock input port.
    reset_port : str, default="rst"
        Name of the reset input port. Its paths are excluded from the analysis.
    data_width : int, default=16
        Has no effect: a delay covers all bits of its port. The argument stays for
        callers that pass it.
    verilog : str | None, default=None
        Source that declares ``module_name``. Every port of its header then gets a
        delay. Without it the text names ``I_t``, ``en`` and ``spike_out``.

    Returns
    -------
    str
        Complete constraint file content.

    Raises
    ------
    ValueError
        If the frequency is not a finite number above zero, the format is unknown,
        or the source does not declare the module with plain inputs and outputs that
        include the clock and the reset.
    """
    module_name = sanitize_ident(module_name, "module name")
    clock_port = sanitize_ident(clock_port, "clock port")
    reset_port = sanitize_ident(reset_port, "reset port")
    if not (math.isfinite(target_freq_mhz) and target_freq_mhz > 0):
        raise ValueError(f"target_freq_mhz must be a finite number above zero: {target_freq_mhz}")
    if format not in ("xdc", "sdc"):
        raise ValueError(f"format must be 'xdc' or 'sdc', got {format!r}")
    inputs, outputs = ["{I_t[*]}", "en"], list(_CONTROL_PORT_OUTPUTS)
    if verilog is not None:
        inputs, outputs = _ports_of(verilog, module_name, clock_port, reset_port)
    period_ns = 1000.0 / target_freq_mhz
    delay = f"-clock {clock_port} {period_ns * 0.2:.3f}"
    lines = [
        f"# Auto-generated timing constraints for {module_name}",
        "# SC-NeuroCore deployment utilities",
        f"# Target: {target_freq_mhz:.1f} MHz ({period_ns:.3f} ns period)",
        "",
        "# ── Clock Definition ─────────────────────────────────────",
        f"create_clock -period {period_ns:.3f} -name {clock_port} [get_ports {clock_port}]",
        "",
        "# ── Input Delays ────────────────────────────────────────",
        *(f"set_input_delay {delay} [get_ports {port}]" for port in (reset_port, *inputs)),
        "",
        "# ── Output Delays ───────────────────────────────────────",
        *(f"set_output_delay {delay} [get_ports {port}]" for port in outputs),
        "",
        "# ── False Paths ─────────────────────────────────────────",
        f"set_false_path -from [get_ports {reset_port}]",
        *(_MULTICYCLE_HINTS if format == "xdc" else ()),
        "",
    ]
    return "\n".join(lines)
