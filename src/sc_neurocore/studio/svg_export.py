# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SVG vector export for simulation traces

"""SVG vector export helpers for Studio simulation traces."""

from __future__ import annotations

import math
from collections.abc import Iterator

_ENTITIES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"})
_MAX_SVG_DIMENSION = 16384


COLORS = ["#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ce93d8"]

BACKGROUND = "#0d1117"
"""Ground every exported plot is painted on."""

AXIS = "#727d8b"
"""Axis rules and the model-name watermark.

The lowest luminance of the original blue-grey that still reaches WCAG 2.2 AA's
4.5:1 against ``BACKGROUND`` (4.53:1), which also clears the 3:1 that the axis
rules need as non-text.  The Studio's TypeScript exporter uses the same value
through ``PLOT_AXIS``; ``tests/studio/test_svg_export_contrast.py`` holds both
this module's text colours to the threshold.
"""

LABEL = "#8b949e"
"""Axis captions, tick labels and the legend, at 6.15:1 on ``BACKGROUND``."""


def _plot_indices(values: list[float]) -> Iterator[int]:
    """Keep endpoints and chronological extrema of 999 interior intervals."""
    if len(values) <= 2000:
        yield from range(len(values))
        return
    yield 0
    interior = len(values) - 2
    start = 1
    for interval in range(1, 1000):
        end = 1 + interval * interior // 999
        low = high = start
        for i in range(start + 1, end):
            if values[i] < values[low]:
                low = i
            if values[i] > values[high]:
                high = i
        yield min(low, high)
        if low != high:
            yield max(low, high)
        start = end
    yield len(values) - 1


def _described(description: str) -> list[str]:
    """Write the description of a figure, for a reader who has only the file."""
    return [f"<desc>{description.translate(_ENTITIES)}</desc>"] if description else []


def traces_to_svg(
    time: list[float],
    states: dict[str, list[float]],
    spikes: list[int] | None = None,
    model_name: str = "",
    dt: float = 0.1,
    width: int = 800,
    height: int = 400,
    *,
    spike_times_ms: list[float] | None = None,
    state_units: dict[str, str] | None = None,
    description: str = "",
) -> str:
    """Generate publication-quality SVG from simulation traces.

    Returns a complete SVG string with axes, grid, legend, spike markers,
    and colour-coded polylines. Supply recorded event times in milliseconds for
    a projected trace. The positional spike indices refer to the supplied time
    series when recorded event times are absent. Supply state_units by name
    to label the common unit of the displayed variables. The description is not
    drawn: it stands in the ``desc`` element of the figure, for a reader who has
    only the file.
    """
    pad_top, pad_right, pad_bottom, pad_left = 20, 20, 40, 60
    if (
        type(width) is not int
        or type(height) is not int
        or width <= pad_left + pad_right
        or height <= pad_top + pad_bottom
        or width > _MAX_SVG_DIMENSION
        or height > _MAX_SVG_DIMENSION
    ):
        raise ValueError(
            "width and height must be integers larger than plot padding and at most "
            f"{_MAX_SVG_DIMENSION}"
        )
    pw = width - pad_left - pad_right
    columns = max(1, (pw - 180) // 90)
    extra = 14 * (max(0, len(states) - 1) // columns)
    ph = height - pad_top - pad_bottom

    var_names = list(states.keys())
    if not var_names or not time:
        return _empty_svg(width, height)

    if not all(math.isfinite(t) for t in time):
        raise ValueError("time values must be finite")
    units = {(state_units or {}).get(name, "").strip() for name in var_names}
    label = units.pop().translate(_ENTITIES) if len(units) == 1 else ""
    y_min, y_max = math.inf, -math.inf
    for name in var_names:
        values = states[name]
        if len(values) != len(time):
            raise ValueError(f"state series {name!r} length does not match time length")
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"state series {name!r} contains non-finite values")
        y_min = min(y_min, min(values))
        y_max = max(y_max, max(values))
    y_range = y_max - y_min or 1.0
    x_min, x_max = time[0], time[-1]
    x_range = x_max - x_min or 1.0

    def to_x(t: float) -> float:
        return pad_left + ((t - x_min) / x_range) * pw

    def to_y(v: float) -> float:
        return pad_top + (1.0 - (v - y_min) / y_range) * ph

    lines: list[str] = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 {-extra} {width} {height + extra}">'
    )
    lines.extend(_described(description))
    lines.append(
        f'<rect y="{-extra}" width="{width}" height="{height + extra}" fill="{BACKGROUND}"/>'
    )

    # Grid lines
    for i in range(5):
        y = pad_top + (ph * i) / 4
        lines.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{pad_left + pw}" '
            f'y2="{y:.1f}" stroke="#1a1f2a" stroke-width="0.5"/>'
        )

    # Traces (downsampled to <=2000 points)
    for vi, name in enumerate(var_names):
        values = states[name]
        pts = " ".join(f"{to_x(time[i]):.1f},{to_y(values[i]):.1f}" for i in _plot_indices(values))
        colour = COLORS[vi % len(COLORS)]
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="1.5"/>')

    # Spike markers (up to 200)
    if spike_times_ms is None:
        spike_times_ms = [time[i] if i < len(time) else i * dt for i in (spikes or [])[:200]]
    for t in spike_times_ms[:200]:
        x = to_x(t)
        lines.append(
            f'<line x1="{x:.1f}" y1="{pad_top}" x2="{x:.1f}" '
            f'y2="{pad_top + 8}" stroke="#ff5252" stroke-width="1.5"/>'
        )

    # Axes
    lines.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" '
        f'y2="{pad_top + ph}" stroke="{AXIS}"/>'
    )
    lines.append(
        f'<line x1="{pad_left}" y1="{pad_top + ph}" x2="{pad_left + pw}" '
        f'y2="{pad_top + ph}" stroke="{AXIS}"/>'
    )

    # Axis labels
    lines.append(
        f'<text x="{pad_left + pw / 2}" y="{height - 5}" text-anchor="middle" '
        f'fill="{LABEL}" font-size="11" font-family="sans-serif">time (ms)</text>'
    )
    lines.append(
        f'<text x="12" y="{pad_top + ph / 2}" text-anchor="middle" '
        f'fill="{LABEL}" font-size="11" font-family="sans-serif" '
        f'transform="rotate(-90,12,{pad_top + ph / 2})">{label or "State value"}</text>'
    )

    # Y-axis tick labels
    for i in range(5):
        val = y_min + (y_range * i) / 4
        y = to_y(val)
        lines.append(
            f'<text x="{pad_left - 5}" y="{y + 3:.1f}" text-anchor="end" '
            f'fill="{LABEL}" font-size="9" font-family="monospace">'
            f"{val:.1f}</text>"
        )

    # Legend
    for vi, name in enumerate(var_names):
        x_offset = pad_left + vi % columns * 90
        row_y = 10 - extra + vi // columns * 14
        colour = COLORS[vi % len(COLORS)]
        safe_name = name.translate(_ENTITIES)
        lines.append(
            f'<line x1="{x_offset}" y1="{row_y}" x2="{x_offset + 15}" y2="{row_y}" '
            f'stroke="{colour}" stroke-width="2"/>'
            f'<text x="{x_offset + 18}" y="{row_y + 3}" fill="{LABEL}" '
            f'font-size="10">{safe_name}</text>'
        )

    # Model name watermark
    if model_name:
        safe_model = model_name.translate(_ENTITIES)
        lines.append(
            f'<text x="{width - pad_right}" y="13" text-anchor="end" '
            f'fill="{AXIS}" font-size="9" font-family="monospace">'
            f"{safe_model}</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _empty_svg(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="{BACKGROUND}"/>'
        f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" '
        f'fill="{LABEL}" font-size="14">No data</text></svg>'
    )
