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
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext

_ENTITIES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"})
_MAX_SVG_DIMENSION = 16384
_MAX_LABEL_CHARACTERS = 10
_SAMPLE_SIDE = 4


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


@dataclass(frozen=True)
class _Axis:
    """The values from one end of an axis to the other, for any finite ends."""

    low: float
    high: float

    @classmethod
    def of_states(cls, low: float, high: float) -> _Axis:
        """Return the axis of these states, with room on both sides of a constant."""
        if low != high:
            return cls(low, high)
        room = max(1.0, abs(low) * 0.05)
        return cls(max(low - room, -sys.float_info.max), min(low + room, sys.float_info.max))

    def _unit(self) -> float:
        """Return the factor that keeps the distance between the ends finite."""
        return 0.5 if max(abs(self.low), abs(self.high)) > sys.float_info.max / 2 else 1.0

    def _span(self) -> float:
        """Return the distance between the ends times the factor; 1 for equal ends."""
        return self.high * self._unit() - self.low * self._unit() or 1.0

    def scale(self, start: float, length: float) -> Callable[[float], float]:
        """Return the function that gives a value its place between two points."""
        unit, span = self._unit(), self._span()
        low = self.low * unit
        return lambda value: start + (value * unit - low) / span * length

    def labels(self) -> list[str]:
        """Return the texts for the five equal rows, from the lower to the upper end.

        Texts that are too long lose decimals together. With one decimal every number fits.
        """
        unit, span = self._unit(), self._span()
        step = span / 4 / unit
        values = [(self.low * unit + span * (row / 4)) / unit for row in range(4)] + [self.high]
        values = [0.0 if abs(value) < step * 1e-9 else value for value in values]
        largest = max(map(abs, values))
        plain = 1e-3 <= largest < 1e6
        if plain:
            digits = max(1, 1 - _exponent(step))
        else:
            digits = max(1, _exponent(largest) - _exponent(step) + 1)
        while True:
            texts = [_label(value, digits, plain) for value in values]
            if max(map(len, texts)) <= _MAX_LABEL_CHARACTERS:
                return texts
            digits -= 1


def _rounded(value: float, form: str) -> str:
    """Write a number as the browser does, with an exact half rounded away from zero."""
    with localcontext(rounding=ROUND_HALF_UP):
        return format(Decimal(value), form)


def _exponent(value: float) -> int:
    """Return the power of ten of a number rounded to one digit; 0 for zero."""
    return int(_rounded(value, ".0e").partition("e")[2])


def _label(value: float, digits: int, plain: bool) -> str:
    """Write a number with these decimals, plainly or with a power of ten."""
    if not plain:
        return _rounded(value, f".{digits}e") if value else "0"
    text = _rounded(value, f".{digits}f")
    return text.lstrip("-") if float(text) == 0.0 else text


def _spike_marks(places: Iterable[float]) -> list[float]:
    """Return one place for all spikes of a pixel column, that of the first of them."""
    columns: dict[int, float] = {}
    for x in places:
        columns.setdefault(math.floor(x), x)
    return list(columns.values())


def _spike_count(spikes: int, marks: int) -> str:
    """Say how many spikes a figure shows, and with how many marks if they are fewer."""
    if spikes == 0:
        return "no spikes"
    said = "1 spike" if spikes == 1 else f"{spikes} spikes"
    return said if marks == spikes else f"{said}, {marks} mark{'s' if marks > 1 else ''}"


def _described(description: str) -> list[str]:
    """Write the description of a figure, for a reader who has only the file."""
    return [f"<desc>{description.translate(_ENTITIES)}</desc>"] if description else []


def _trace(
    time: list[float],
    values: list[float],
    to_x: Callable[[float], float],
    to_y: Callable[[float], float],
    colour: str,
) -> Iterator[str]:
    """Draw one series, keeping the sample coordinates even when no segment joins them."""
    pts = " ".join(f"{to_x(time[i]):.1f},{to_y(values[i]):.1f}" for i in _plot_indices(values))
    yield f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="1.5"/>'
    if len(values) == 1:
        # A one-point polyline has no segment to paint. Match the browser export.
        x = to_x(time[0]) - _SAMPLE_SIDE / 2
        y = to_y(values[0]) - _SAMPLE_SIDE / 2
        yield (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{_SAMPLE_SIDE}" '
            f'height="{_SAMPLE_SIDE}" fill="{colour}"/>'
        )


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
    series when recorded event times are absent. Every spike is shown: those that fall
    into one pixel column share a mark, and the figure states both numbers. Without
    either argument it states none. Supply state_units by name
    to label the common unit of the displayed variables. The description is not
    drawn: it stands in the ``desc`` element of the figure, for a reader who has
    only the file.

    Parameters
    ----------
    time : list[float]
        Times of the samples in milliseconds, in ascending order.
    states : dict[str, list[float]]
        Value of each variable at these times.
    spikes : list[int] | None, default=None
        Positions of the spikes in ``time``, used without ``spike_times_ms``.
    model_name : str, default=""
        Name of the model, for the title.
    dt : float, default=0.1
        Step of the simulation in milliseconds, for the title.
    width : int, default=800
        Width of the figure in pixels.
    height : int, default=400
        Height of the figure in pixels.
    spike_times_ms : list[float] | None, default=None
        Recorded times of the spikes in milliseconds.
    state_units : dict[str, str] | None, default=None
        Unit of each variable.
    description : str, default=""
        Description of the figure for a reader who has only the file.

    Returns
    -------
    str
        The figure as a complete SVG document.

    Raises
    ------
    ValueError
        A size is no integer or out of its bounds, a series has another length than the
        time, a time or a state is not finite, or a spike has no place on the time axis.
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
    states_axis = _Axis.of_states(y_min, y_max)
    to_x = _Axis(time[0], time[-1]).scale(pad_left, pw)
    to_y = states_axis.scale(pad_top + ph, -ph)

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
        lines.extend(_trace(time, states[name], to_x, to_y, COLORS[vi % len(COLORS)]))

    # Spikes, all of them, with their number
    if spike_times_ms is None and spikes is not None:
        spike_times_ms = [time[i] if i < len(time) else i * dt for i in spikes]
    if spike_times_ms is not None:
        places = [to_x(t) for t in spike_times_ms]
        if not all(math.isfinite(x) for x in places):
            raise ValueError("every spike time must have a place on the time axis")
        marks = _spike_marks(places)
        lines += [
            f'<line x1="{x:.1f}" y1="{pad_top}" x2="{x:.1f}" '
            f'y2="{pad_top + 8}" stroke="#ff5252" stroke-width="1.5"/>'
            for x in marks
        ]
        lines.append(
            f'<text x="{width - pad_right}" y="{height - 5}" text-anchor="end" '
            f'fill="{LABEL}" font-size="9" font-family="sans-serif">'
            f"{_spike_count(len(places), len(marks))}</text>"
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
    for row, text in enumerate(states_axis.labels()):
        lines.append(
            f'<text x="{pad_left - 5}" y="{pad_top + ph * (4 - row) / 4 + 3:.1f}" '
            f'text-anchor="end" fill="{LABEL}" font-size="9" font-family="monospace">'
            f"{text}</text>"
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
