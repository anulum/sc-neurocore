# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio firing-pattern classification

"""Name the firing pattern a spike train shows.

Classification describes an observed run and never feeds back into one. It
lives apart from code export because the two answer different questions: what
did this run do, and how does someone else run it again.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.studio.simulation import _firing_rate_hz

#: Interspike-interval coefficient of variation below which firing is called
#: tonic, and below the second value irregular rather than chaotic.
TONIC_CV = 0.15
IRREGULAR_CV = 0.5

#: A burst is called when the long intervals exceed the short ones by this
#: factor, with "short" and "long" taken relative to the median interval.
BURST_RATIO = 3.0
SHORT_ISI_FRACTION = 0.5
LONG_ISI_FRACTION = 1.5

#: Spike-frequency adaptation is called when the mean in the final third
#: exceeds this multiple of the mean interval in the first third.
ADAPTATION_RATIO = 1.3


def classify_firing_pattern(
    spikes: list[int],
    n_steps: int,
    dt: float,
) -> dict[str, Any]:
    """Classify the firing pattern of a spike train.

    Parameters
    ----------
    spikes : list[int]
        Step indices at which the run spiked, in ascending order.
    n_steps : int
        Number of steps the run executed; with ``dt`` it gives the duration
        the rate is computed over.
    dt : float
        Time step in milliseconds.

    Returns
    -------
    dict[str, Any]
        ``pattern`` (``silent``, ``single_spike``, ``bursting``, ``adapting``,
        ``tonic``, ``irregular`` or ``chaotic``) and a human ``description``.
        Every pattern except ``silent`` also carries ``rate_hz``; every pattern
        with at least three spikes carries ``isi_cv``; a burst additionally
        carries ``burst_isi_ms`` and ``inter_burst_ms``.

    Raises
    ------
    ModelInputError
        If the completed step count or step duration is nonpositive, the
        observation exceeds the finite range or its rate would overflow.
    """
    rate = _firing_rate_hz(len(spikes), n_steps, dt)
    if len(spikes) == 0:
        return {"pattern": "silent", "description": "No spikes detected"}

    if len(spikes) < 3:
        return {
            "pattern": "single_spike",
            "description": f"Only {len(spikes)} spike(s)",
            "rate_hz": rate,
        }

    intervals = np.diff(spikes).astype(float)
    mean_steps = float(np.mean(intervals))
    isi_cv = float(np.std(intervals)) / mean_steps if mean_steps > 0.0 else 0.0

    # Bimodal intervals: short within a burst, long between bursts.
    if len(intervals) >= 4:
        median_isi = float(np.median(intervals))
        short = intervals[intervals < median_isi * SHORT_ISI_FRACTION]
        long = intervals[intervals > median_isi * LONG_ISI_FRACTION]
        if len(short) > 1 and len(long) > 0:
            short_mean = float(np.mean(short))
            long_mean = float(np.mean(long))
            ratio = long_mean / short_mean if short_mean > 0 else 1
            if ratio > BURST_RATIO:
                short_ms, long_ms = short_mean * dt, long_mean * dt
                return {
                    "pattern": "bursting",
                    "description": f"Burst-pause pattern (ISI ratio {ratio:.1f}x)",
                    "rate_hz": rate,
                    "isi_cv": round(isi_cv, 3),
                    "burst_isi_ms": round(short_ms, 2) or short_ms,
                    "inter_burst_ms": round(long_ms, 2) or long_ms,
                }

    # Compare equal windows. Their sums avoid rounding two means at the boundary.
    if len(intervals) >= 5:
        first_third = intervals[: len(intervals) // 3]
        last_third = intervals[-len(first_third) :]
        if last_third.sum() > first_third.sum() * ADAPTATION_RATIO:
            early_ms, late_ms = float(first_third.mean()) * dt, float(last_third.mean()) * dt
            precision = (
                ".1f"
                if early_ms >= 0.05 and late_ms < 1e6 and round(early_ms, 1) != round(late_ms, 1)
                else ".3g"
            )
            return {
                "pattern": "adapting",
                "description": (
                    f"Spike-frequency adaptation ({early_ms:{precision}}→"
                    f"{late_ms:{precision}} ms ISI)"
                ),
                "rate_hz": rate,
                "isi_cv": round(isi_cv, 3),
            }

    if isi_cv < TONIC_CV:
        return {
            "pattern": "tonic",
            "description": f"Regular tonic firing (CV={isi_cv:.3f})",
            "rate_hz": rate,
            "isi_cv": round(isi_cv, 3),
        }

    if isi_cv < IRREGULAR_CV:
        return {
            "pattern": "irregular",
            "description": f"Irregular spiking (CV={isi_cv:.3f})",
            "rate_hz": rate,
            "isi_cv": round(isi_cv, 3),
        }

    return {
        "pattern": "chaotic",
        "description": f"Highly irregular/chaotic (CV={isi_cv:.3f})",
        "rate_hz": rate,
        "isi_cv": round(isi_cv, 3),
    }


__all__ = [
    "ADAPTATION_RATIO",
    "BURST_RATIO",
    "IRREGULAR_CV",
    "LONG_ISI_FRACTION",
    "SHORT_ISI_FRACTION",
    "TONIC_CV",
    "classify_firing_pattern",
]
