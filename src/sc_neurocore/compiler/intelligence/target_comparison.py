# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Target comparison report

"""Compilation comparison across multiple hardware targets."""

from __future__ import annotations

from dataclasses import dataclass

from ..multi_target import _ESTIMATE_NOTE, compile_multi_target


@dataclass
class TargetComparison:
    """Compilation comparison for one target.

    Attributes
    ----------
    target : str
        Platform name.
    data_width : int
        Selected data width.
    fraction : int
        Fractional bits.
    overflow : str
        Overflow mode.
    dsp_block : str
        DSP block type.
    max_freq_mhz : int | None
        Maximum frequency.
    estimated_luts : int
        Estimated LUT usage.
    estimated_dsps : int
        Estimated DSP usage.
    pipeline_stages : int
        Required pipeline stages.
    critical_path_depth : int
        DSP chain depth.
    """

    target: str
    data_width: int
    fraction: int
    overflow: str
    dsp_block: str
    max_freq_mhz: int | None
    estimated_luts: int
    estimated_dsps: int
    pipeline_stages: int
    critical_path_depth: int


def compare_targets(
    equations: dict[str, str],
    targets: list[str],
) -> list[TargetComparison]:
    """Use the same equation estimates as compile_multi_target and add pipeline depth.

    Parameters
    ----------
    equations : dict[str, str]
        Variable name and the expression of its derivative.
    targets : list[str]
        Names of the platform profiles; without one, no equation is read.

    Returns
    -------
    list[TargetComparison]
        One row for each target, in the order given.
    """
    from ..platforms import get_profile
    from ..static_analysis import critical_path_depth, pipeline_stages_needed

    results: list[TargetComparison] = []
    if not targets:
        return results

    max_depth = max((critical_path_depth(expr) for expr in equations.values()), default=0)
    for estimate in compile_multi_target(equations, targets):
        profile = get_profile(estimate.target)
        stages = pipeline_stages_needed(max_depth, profile.max_freq_mhz or 100)

        results.append(
            TargetComparison(
                target=estimate.target,
                data_width=estimate.data_width,
                fraction=estimate.fraction,
                overflow=profile.overflow,
                dsp_block=profile.dsp_block,
                max_freq_mhz=profile.max_freq_mhz,
                estimated_luts=estimate.estimated_luts,
                estimated_dsps=estimate.estimated_dsps,
                pipeline_stages=stages,
                critical_path_depth=max_depth,
            )
        )

    return results


def format_comparison_report(results: list[TargetComparison]) -> str:
    """Format a multi-target comparison as a markdown table."""
    lines = [
        "# SC-NeuroCore Multi-Target Comparison Report",
        "",
        "| Target | Width | Frac | Overflow | DSP | Freq (MHz) | LUTs | DSPs | Pipeline | Depth |",
        "|--------|------:|-----:|----------|-----|----------:|-----:|-----:|---------:|------:|",
    ]
    for r in results:
        freq_str = str(r.max_freq_mhz) if r.max_freq_mhz else "N/A"
        lines.append(
            f"| {r.target:20s} | {r.data_width:5d} | {r.fraction:4d} "
            f"| {r.overflow:8s} | {r.dsp_block or 'N/A':3s} | {freq_str:>10s} "
            f"| {r.estimated_luts:4d} | {r.estimated_dsps:4d} "
            f"| {r.pipeline_stages:8d} | {r.critical_path_depth:5d} |"
        )
    lines.extend(["", _ESTIMATE_NOTE, "Pipeline sizing assumes 100 MHz for missing frequencies."])
    return "\n".join(lines)
