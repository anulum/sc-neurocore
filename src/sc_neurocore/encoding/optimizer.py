# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Automatic spike encoding optimizer

"""Rank the encodings for data by a rule of thumb.

The score joins a fixed preference for each encoding, moved by properties of the data, with how
well the values can be read back from the spikes and with the share of silent steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import encoders


#: Values that :meth:`EncodingOptimizer.recommend` encodes to compare the encodings.
SAMPLE_SIZE = 100


def _count(spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Count the spikes of each value."""
    counts: np.ndarray[Any, Any] = spikes.sum(axis=0)
    return counts


def _first(spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the step of the first spike of each value, or the number of steps without one."""
    steps: np.ndarray[Any, Any] = np.where(spikes.any(axis=0), spikes.argmax(axis=0), len(spikes))
    return steps


#: What of its spikes rises with the value, for each encoding.
_READ: dict[str, Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]] = {
    "rate": _count,
    "latency": lambda spikes: -_first(spikes),
    "phase": _first,
    "burst": _count,
    "rank_order": lambda spikes: -_first(spikes),
}


@dataclass
class EncodingRecommendation:
    """What the ranking says of one encoding.

    Attributes
    ----------
    encoding : str
        Name of the encoding.
    score : float
        Rank between 0 and 1, the larger the better.
    sparsity : float
        Share of the steps without a spike.
    info_preserved : float
        Correlation between the values and what is read from their spikes the way the encoding
        wrote them: the count of spikes, or the step of the first one. 0 when all values or all
        readings are the same.
    reason : str
        What the encoding is known for.
    """

    encoding: str
    score: float
    sparsity: float
    info_preserved: float
    reason: str


class EncodingOptimizer:
    """Profile data and recommend optimal spike encoding.

    Parameters
    ----------
    T : int, default=32
        Number of simulation timesteps.
    """

    def __init__(self, T: int = 32) -> None:
        self.T = T

    def profile(self, data: np.ndarray[Any, Any]) -> dict[str, float]:
        """Compute data statistics relevant to encoding selection.

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            Input data of shape (N,) or (T_data, N). Values outside [0, 1] are scaled into it.

        Returns
        -------
        dict[str, float]
            Mean, std, sparsity, temporal_autocorrelation and dynamic_range.
        """
        d = data.astype(np.float64)
        if d.max() > 1.0 or d.min() < 0.0:
            d = (d - d.min()) / max(d.max() - d.min(), 1e-8)

        stats = {
            "mean": float(d.mean()),
            "std": float(d.std()),
            "sparsity": float(np.mean(d < 0.01)),
            "dynamic_range": float(d.max() - d.min()),
        }

        if d.ndim == 2 and d.shape[0] > 1:
            autocorr = (
                float(
                    np.mean(
                        [
                            np.corrcoef(d[:-1, i], d[1:, i])[0, 1]
                            for i in range(d.shape[1])
                            if np.std(d[:, i]) > 1e-8
                        ]
                    )
                )
                if d.shape[1] > 0
                else 0.0
            )
            stats["temporal_autocorrelation"] = autocorr
        else:
            stats["temporal_autocorrelation"] = 0.0

        return stats

    def recommend(self, data: np.ndarray[Any, Any]) -> list[EncodingRecommendation]:
        """Recommend encoding schemes ranked by suitability.

        Parameters
        ----------
        data : np.ndarray[Any, Any]
            Input data of shape (N,) or (T_data, N). Up to :data:`SAMPLE_SIZE` values, evenly
            spread over the whole array, are encoded.

        Returns
        -------
        list[EncodingRecommendation]
            One for each encoding, the best score first.
        """
        stats = self.profile(data)
        recs = []

        # Normalize data to [0, 1] for encoding
        d = data.astype(np.float64).ravel() if data.ndim == 1 else data.astype(np.float64)
        if d.max() > 1.0 or d.min() < 0.0:
            d = (d - d.min()) / max(d.max() - d.min(), 1e-8)

        flat = d.ravel()
        sample = flat[np.linspace(0, flat.size - 1, min(SAMPLE_SIZE, flat.size)).astype(int)]

        # Score each encoding
        for name, enc_fn, score_fn in self._encodings():
            encoded = enc_fn(sample, self.T)
            sparsity = float(1.0 - encoded.mean())
            info = self._info_score(sample, _READ[name](encoded))

            base_score = score_fn(stats)
            final_score = 0.5 * base_score + 0.3 * info + 0.2 * (0.5 + 0.5 * sparsity)

            recs.append(
                EncodingRecommendation(
                    encoding=name,
                    score=float(np.clip(final_score, 0, 1)),
                    sparsity=sparsity,
                    info_preserved=info,
                    reason=self._reason(name, stats),
                )
            )

        recs.sort(key=lambda r: r.score, reverse=True)
        return recs

    def _info_score(self, original: np.ndarray[Any, Any], read: np.ndarray[Any, Any]) -> float:
        """Correlate the values with what was read from their spikes.

        Every ranked encoder returns shape (T, N), so one reading belongs to each of the N
        inputs; an encoder of another width makes ``np.corrcoef`` raise instead of being scored.
        """
        if np.ptp(original) == 0 or np.ptp(read) == 0:
            return 0.0
        return float(max(0.0, np.corrcoef(original, read)[0, 1]))

    def _encodings(self) -> list[tuple[str, Any, Any]]:
        """Return the ranked encoders: name, encoder of (values of shape (N,), T) -> (T, N), score."""
        return [
            ("rate", encoders.rate_encode, lambda s: 0.7 + 0.3 * (1 - s["sparsity"])),
            ("latency", encoders.latency_encode, lambda s: 0.8 if s["sparsity"] < 0.5 else 0.4),
            (
                "phase",
                encoders.phase_encode,
                lambda s: 0.6 + 0.3 * s.get("temporal_autocorrelation", 0),
            ),
            ("burst", encoders.burst_encode, lambda s: 0.5 + 0.3 * s["dynamic_range"]),
            ("rank_order", encoders.rank_order_encode, lambda s: 0.7 if s["std"] > 0.2 else 0.3),
        ]

    def _reason(self, name: str, stats: dict[str, float]) -> str:
        reasons = {
            "rate": "Good general-purpose encoding, works well with diverse data",
            "latency": "Low-latency single-spike encoding, energy-efficient",
            "phase": "Captures periodic structure in temporal data",
            "burst": "Preserves intensity information in burst length",
            "rank_order": "Exploits relative ordering, good for high-variance data",
        }
        return reasons.get(name, "")
