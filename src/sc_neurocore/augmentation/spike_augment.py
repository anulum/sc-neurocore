# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-domain data augmentation

"""Vary spike rasters at random, so that a training sees more than the recorded ones.

A raster is a matrix of zeros and ones: one row for each time step, one column for each neuron.
"""

from __future__ import annotations

from typing import Any

from dataclasses import dataclass

import numpy as np


def scale_rate(
    spikes: np.ndarray[Any, Any], scale: float, rng: np.random.RandomState
) -> np.ndarray[Any, Any]:
    """Change the number of spikes of every neuron by a factor, at random.

    Below 1 each spike stays with the probability ``scale``. Above 1 each neuron receives new spikes
    in its empty steps, on average ``scale - 1`` for each one it has, until every step holds one. A
    silent neuron stays silent.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Raster of zeros and ones, of shape ``(steps, neurons)``.
    scale : float
        Factor for the number of spikes.
    rng : np.random.RandomState
        Random stream to draw from.

    Returns
    -------
    np.ndarray[Any, Any]
        Raster of the same shape; the same object when the factor is 1.
    """
    if scale < 1.0:
        kept: np.ndarray[Any, Any] = spikes * (rng.random(spikes.shape) < scale)
        return kept
    if scale == 1.0:
        return spikes
    present = (spikes > 0).sum(axis=0)
    empty = np.maximum(spikes.shape[0] - present, 1)
    added = rng.random(spikes.shape) < (scale - 1.0) * present / empty
    more: np.ndarray[Any, Any] = np.maximum(spikes, added)
    return more


@dataclass
class SpikeAugment:
    """Random changes of a spike raster; each kind is off by default.

    The object draws from one random stream, so every call gives another variant. An object with the
    same seed repeats the variants in the same order.

    Attributes
    ----------
    jitter_steps : int, default=0
        Most steps by which a spike moves forward or back.
    dropout_rate : float, default=0.0
        Probability that a spike is dropped.
    rate_scale : tuple[float, float], default=(1.0, 1.0)
        Lowest and highest factor for the number of spikes; each call draws one between them.
    polarity_flip_prob : float, default=0.0
        Probability that the two halves of the columns change places. In rasters of an event camera
        they are the two polarities. An odd number of columns stays as it is.
    bg_noise_rate : float, default=0.0
        Probability of a noise spike for each neuron and step.
    hot_pixel_prob : float, default=0.0
        Probability that a neuron fires in every step.
    seed : int, default=42
        Seed of the random stream.
    """

    jitter_steps: int = 0
    dropout_rate: float = 0.0
    rate_scale: tuple[float, float] = (1.0, 1.0)
    polarity_flip_prob: float = 0.0
    bg_noise_rate: float = 0.0
    hot_pixel_prob: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        """Start the random stream from the seed."""
        self._rng = np.random.RandomState(self.seed)

    def __call__(self, spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return a new variant of a raster.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Raster of zeros and ones, of shape ``(steps, neurons)``.

        Returns
        -------
        np.ndarray[Any, Any]
            Raster of the same shape and type.
        """
        rng = self._rng
        out = spikes.copy().astype(np.float64)

        if self.jitter_steps > 0:
            out = self._temporal_jitter(out, rng)

        if self.dropout_rate > 0:
            out = self._spike_dropout(out, rng)

        if self.rate_scale != (1.0, 1.0):
            out = self._rate_scaling(out, rng)

        if self.polarity_flip_prob > 0:
            out = self._polarity_flip(out, rng)

        if self.bg_noise_rate > 0:
            out = self._background_noise(out, rng)

        if self.hot_pixel_prob > 0:
            out = self._hot_pixel(out, rng)

        return np.asarray(np.clip(out, 0, 1).astype(spikes.dtype))

    def _temporal_jitter(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        T, N = spikes.shape
        result = np.zeros_like(spikes)
        for t in range(T):
            for n in range(N):
                if spikes[t, n] > 0:
                    shift = rng.randint(-self.jitter_steps, self.jitter_steps + 1)
                    new_t = max(0, min(T - 1, t + shift))
                    result[new_t, n] = 1.0
        return result

    def _spike_dropout(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        mask = rng.random(spikes.shape) > self.dropout_rate
        dropped: np.ndarray[Any, Any] = spikes * mask
        return dropped

    def _rate_scaling(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        return scale_rate(spikes, rng.uniform(*self.rate_scale), rng)

    def _polarity_flip(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        T, N = spikes.shape
        if N % 2 != 0:
            return spikes
        result = spikes.copy()
        if rng.random() < self.polarity_flip_prob:
            half = N // 2
            result[:, :half], result[:, half:] = spikes[:, half:].copy(), spikes[:, :half].copy()
        return result

    def _background_noise(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        noise = (rng.random(spikes.shape) < self.bg_noise_rate).astype(np.float64)
        noisy: np.ndarray[Any, Any] = np.clip(spikes + noise, 0, 1)
        return noisy

    def _hot_pixel(
        self, spikes: np.ndarray[Any, Any], rng: np.random.RandomState
    ) -> np.ndarray[Any, Any]:
        T, N = spikes.shape
        hot_mask = rng.random(N) < self.hot_pixel_prob
        result = spikes.copy()
        result[:, hot_mask] = 1.0
        return result
