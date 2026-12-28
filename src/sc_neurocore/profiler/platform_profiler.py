# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cross-platform performance profiler

"""Set rough numbers for a network on a processor and on FPGAs side by side.

Nothing is measured. The processor rows multiply the neurons by the time steps and by a fixed time,
whatever the number of weights; the FPGA rows come from the energy estimate and hold for one
bitstream through each layer, not for ``duration / dt`` time steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec

#: Assumed seconds for one neuron and one time step in Python and in the Rust engine.
_PYTHON_SECONDS = 1e-6
_RUST_SECONDS = 1e-7
#: Assumed power of one processor core, in milliwatts.
_CORE_POWER_MW = 10_000.0


@dataclass
class PlatformResult:
    """Assumed or estimated performance on one platform."""

    platform: str
    latency_ms: float
    throughput_inf_per_s: float
    power_mw: float
    energy_per_inf_nj: float
    available: bool = True
    notes: str = ""


def compare(
    layer_sizes: list[tuple[int, int]],
    duration: float = 0.1,
    dt: float = 0.001,
    bitstream_length: int = 256,
    platforms: list[str] | None = None,
) -> list[PlatformResult]:
    """Set the assumed and estimated numbers of several platforms side by side.

    Parameters
    ----------
    layer_sizes : list[tuple[int, int]]
        Inputs and neurons of each layer.
    duration : float, default=0.1
        Simulated seconds, for the processor rows.
    dt : float, default=0.001
        Seconds of one time step, for the processor rows.
    bitstream_length : int, default=256
        Bits of one bitstream, for the FPGA rows.
    platforms : list[str] | None, default=None
        ``python``, ``rust`` and ``fpga_`` with the name of a target of the energy estimate.
        None takes ``python``, ``rust``, ``fpga_ice40`` and ``fpga_artix7``.

    Returns
    -------
    list[PlatformResult]
        One row for each platform, the least energy first. An unknown platform, and ``rust``
        without the engine, are marked as not available and stand last.
    """
    if platforms is None:
        platforms = ["python", "rust", "fpga_ice40", "fpga_artix7"]

    results = []
    for platform in platforms:
        if platform == "python":
            results.append(_processor_row("python", _PYTHON_SECONDS, layer_sizes, duration, dt))
        elif platform == "rust":
            results.append(_processor_row("rust", _RUST_SECONDS, layer_sizes, duration, dt))
        elif platform.startswith("fpga_"):
            target = platform.replace("fpga_", "")
            results.append(_profile_fpga(layer_sizes, target, bitstream_length))
        else:
            results.append(
                PlatformResult(
                    platform=platform,
                    latency_ms=0,
                    throughput_inf_per_s=0,
                    power_mw=0,
                    energy_per_inf_nj=0,
                    available=False,
                    notes=f"Unknown platform '{platform}'",
                )
            )

    results.sort(key=lambda r: r.energy_per_inf_nj if r.available else float("inf"))
    return results


def format_table(results: list[PlatformResult]) -> str:
    """Write the rows of a comparison as a text table.

    Parameters
    ----------
    results : list[PlatformResult]
        Rows in the order in which they are to stand.

    Returns
    -------
    str
        Two lines of headings, a rule and one line for each row. A row that is not available has
        ``N/A`` in place of its numbers.
    """
    lines = [
        f"{'Platform':<16} {'Latency':>10} {'Throughput':>12} {'Power':>10} {'Energy':>10} {'Notes'}",
        f"{'':<16} {'(ms)':>10} {'(inf/s)':>12} {'(mW)':>10} {'(nJ)':>10}",
        "-" * 75,
    ]
    for r in results:
        if r.available:
            lines.append(
                f"{r.platform:<16} {r.latency_ms:>10.2f} {r.throughput_inf_per_s:>12.1f} "
                f"{r.power_mw:>10.2f} {r.energy_per_inf_nj:>10.2f} {r.notes}"
            )
        else:
            lines.append(
                f"{r.platform:<16} {'N/A':>10} {'N/A':>12} {'N/A':>10} {'N/A':>10} {r.notes}"
            )
    return "\n".join(lines)


def _processor_row(
    platform: str,
    seconds_per_update: float,
    layer_sizes: list[tuple[int, int]],
    duration: float,
    dt: float,
) -> PlatformResult:
    """Return the row of a processor from an assumed time for one neuron and one time step."""
    updates = sum(neurons for _, neurons in layer_sizes) * int(round(duration / dt))
    seconds = updates * seconds_per_update
    installed = platform == "python" or find_spec("sc_neurocore_engine") is not None
    assumed = f"assumes {seconds_per_update * 1e6:g} µs per neuron and step"
    return PlatformResult(
        platform=platform,
        latency_ms=seconds * 1000,
        throughput_inf_per_s=1.0 / max(seconds, 1e-9),
        power_mw=_CORE_POWER_MW,
        energy_per_inf_nj=_CORE_POWER_MW * seconds * 1e6,
        available=installed,
        notes=assumed if installed else "engine not installed",
    )


def _profile_fpga(
    layer_sizes: list[tuple[int, int]], target: str, bitstream_length: int
) -> PlatformResult:
    """Return the row of an FPGA target from the energy estimate."""
    from sc_neurocore.energy import estimate

    report = estimate(
        layer_sizes=layer_sizes,
        target=target,
        bitstream_length=bitstream_length,
    )

    latency_ms = report.total_latency_cycles / (report.clock_freq_mhz * 1e3)
    throughput = 1.0 / max(latency_ms / 1000, 1e-9)

    fit = "fits" if report.fits_on_target else report.overrun()
    notes = f"{fit}, {report.utilization_pct:.0f}% of the LUTs, at {report.clock_text()}"

    return PlatformResult(
        platform=f"fpga_{target}",
        latency_ms=latency_ms,
        throughput_inf_per_s=throughput,
        power_mw=report.total_dynamic_power_mw,
        energy_per_inf_nj=report.energy_per_inference_nj,
        notes=notes,
    )
