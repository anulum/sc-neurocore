# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Electrode prediction for the WFC2 background

"""Encode the background in adjacent differences with feedback at each electrode."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._waveform_container import has_optional_module


def electrode_differences(background: NDArray[np.float32]) -> NDArray[np.float32]:
    """Filter each electrode separately and form the differences used by WFC2.

    Parameters
    ----------
    background : NDArray[np.float32]
        Time rows of electrode samples after spike removal and block averaging.

    Returns
    -------
    NDArray[np.float32]
        The first electrode and each subsequent electrode minus its neighbour.
        Filtering the differences themselves would accumulate the discarded
        wavelet details across a row.

    Raises
    ------
    ValueError
        If a block average, filtered signal or channel difference produces
        a non-finite background value.
    """
    if has_optional_module("pywt"):
        import pywt

        approximation, *details = pywt.wavedec(background, "db4", axis=0)
        kept = [pywt.threshold(detail, 3.0, mode="hard") for detail in details]
        reconstruction = pywt.waverec([approximation, *kept], "db4", axis=0)
        background = np.asarray(reconstruction[: len(background)], dtype=np.float32)
    differences = np.empty_like(background)
    differences[:, 0] = background[:, 0]
    np.subtract(background[:, 1:], background[:, :-1], out=differences[:, 1:])
    # Native block averaging and db4 filtering can overflow outside NumPy's
    # error handler. A single block has no later correction to expose it.
    if not np.isfinite(differences).all():
        raise ValueError("non-finite WaveformCodec background")
    return differences


def _send_steps(goals: NDArray[np.float64], half: int) -> NDArray[np.float64]:
    """Emit bounded increments of the rounded cumulative corrections."""
    codes = np.diff(goals, prepend=0.0)
    if codes.min() < -half or codes.max() >= half:
        # A clipped increment changes the origin for the next electrode.
        # Clipping independent differences would carry that error down the row.
        sent = 0.0
        for channel, goal in enumerate(goals.tolist()):
            code = min(max(goal - sent, -half), half - 1)
            codes[channel] = code
            sent += code
    return codes


def channel_codes(
    differences: NDArray[np.float32], step: np.float32, half: int
) -> NDArray[np.int8]:
    """Quantise multichannel corrections in the coordinates of the electrodes.

    Parameters
    ----------
    differences : NDArray[np.float32]
        First electrode and adjacent differences, with one time step per row.
    step : np.float32
        Step derived from the float32 delta scale in the packet.
    half : int
        Number of negative codes. Allowed increments range from -half to half - 1.

    Returns
    -------
    NDArray[np.int8]
        Temporal codes with a zero first row. The packet stores the initial
        differences separately. Each later row targets the change at each
        electrode, rounded to the nearest even integer at ties. The prefix
        sum uses float64 and the column state matches the float32 decoder.
    """
    codes = np.zeros_like(differences, dtype=np.int8)
    restored = differences[0].copy()
    # Reproduce the reader's float32 prefix sums with overflow trapping.
    # A row of finite differences can still overflow at an electrode.
    electrodes = np.cumsum(restored, dtype=np.float32)
    for t, row in enumerate(differences[1:], 1):
        error = np.subtract(row, restored, dtype=np.float64)
        goals = np.rint(np.cumsum(error) / float(step))
        codes[t] = _send_steps(goals, half)
        restored += codes[t].astype(np.float32) * step
        np.cumsum(restored, dtype=np.float32, out=electrodes)
    return codes
