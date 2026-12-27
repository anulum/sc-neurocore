# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Text as spike patterns for the identity substrate

"""Turn a text into spikes: each sentence drives the neurons that its words select.

The words of a sentence are counted in bins, a fixed random projection turns the counts into one
rate for each neuron, and spikes are drawn at these rates. Sentences that share most of their words
drive mostly the same neurons.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.utils.steps import steps_within

MEAN_RATE_HZ = 5.0
"""Firing rate of a neuron, averaged over all, for a sentence of salience 1."""


def _sentences(text: str) -> list[str]:
    """Cut a text behind the marks that end a sentence or a clause."""
    return [part.strip() for part in re.split(r"[.!?;]\s+", text) if part.strip()]


def _words(sentence: str) -> set[str]:
    """Return the different words of a sentence, in lower case, of any alphabet."""
    return set(re.findall(r"[^\W_]+", sentence.lower()))


def _salience(sentence: str, first_or_last: bool) -> float:
    """Return 0.3 to 1 by the number of different words, half as much again at the ends."""
    return (1.5 if first_or_last else 1.0) * (0.3 + 0.7 * min(len(_words(sentence)) / 20.0, 1.0))


class TraceEncoder:
    """Turns a text into a spike pattern, the same one for the same text.

    Parameters
    ----------
    n_neurons : int, default=500
        Neurons of the pattern.
    hash_dims : int, default=64
        Bins in which the words are counted. The bin of a word comes from a hash of all its
        letters; words in the same bin are the same to the encoder.
    seed : int, default=42
        Seed of the projection and of the spikes.
    """

    def __init__(self, n_neurons: int = 500, hash_dims: int = 64, seed: int = 42) -> None:
        self.n_neurons = n_neurons
        self.hash_dims = hash_dims
        self.seed = seed
        rng = np.random.default_rng(seed)
        self._projection = rng.standard_normal((hash_dims, n_neurons))

    def _activations(self, sentence: str) -> npt.NDArray[np.float64]:
        """Return how strongly each neuron is driven, 1 on average, or zeros without a word."""
        counts = np.zeros(self.hash_dims)
        for word in _words(sentence):
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            counts[int.from_bytes(digest, "little") % self.hash_dims] += 1.0
        driven: npt.NDArray[np.float64] = np.maximum(counts @ self._projection, 0.0)
        total = float(driven.sum())
        return driven * self.n_neurons / total if total > 0 else driven

    def encode(self, text: str, duration_ms: int = 100, dt: float = 0.001) -> np.ndarray[Any, Any]:
        """Turn a text into spikes.

        Parameters
        ----------
        text : str
            Text in any alphabet. Each sentence gets an equal share of the time.
        duration_ms : int, default=100
            Length of the pattern in milliseconds.
        dt : float, default=0.001
            Length of a step in seconds.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones of the shape (neurons, steps). Over a sentence of salience 1 a neuron
            fires at 5 Hz on average, whatever the number of neurons; first and last sentences and
            those with many different words have a higher salience. A text without a word gives no
            spike.

        Raises
        ------
        ValueError
            If the text has more sentences than the pattern has steps.
        """
        sentences = _sentences(text)
        n_steps = steps_within(duration_ms, dt * 1000)
        if len(sentences) > n_steps:
            raise ValueError(f"{len(sentences)} sentences do not fit into {n_steps} steps")
        spikes = np.zeros((self.n_neurons, n_steps), dtype=np.float64)
        rng = np.random.default_rng(self.seed + 1)

        for index, sentence in enumerate(sentences):
            salience = _salience(sentence, index in (0, len(sentences) - 1))
            chance = self._activations(sentence) * salience * MEAN_RATE_HZ * dt
            start = index * n_steps // len(sentences)
            stop = (index + 1) * n_steps // len(sentences)
            spikes[:, start:stop] = chance[:, None] > rng.random((stop - start, self.n_neurons)).T

        return spikes

    def encode_key_value(self, key: str, value: str) -> np.ndarray[Any, Any]:
        """Turn a key and its value into the spikes of one sentence.

        Parameters
        ----------
        key : str
            Name of the value.
        value : str
            Text of the value.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones of the shape (neurons, 150), for 150 ms in steps of 1 ms.
        """
        return self.encode(f"{key}: {value}", duration_ms=150)
