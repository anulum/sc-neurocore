# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestLempelZivEdge from former test_variability_edge_cases.py

"""The Lempel-Ziv complexity against published parsings, regular trains and a plain loop."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import lempel_ziv_complexity


def _train(text: str) -> np.ndarray[tuple[int]]:
    """Return the train that a string of 0 and 1 writes down."""
    return np.array([int(c) for c in text])


def _words(s: str) -> int:
    """Count the words with a pointer that looks for the longest copy from each earlier place."""
    words = start = 0
    while start < len(s):
        longest = 0
        for origin in range(start):
            run = 0
            while start + run < len(s) and s[origin + run] == s[start + run]:
                run += 1
            longest = max(longest, run)
        words += 1
        start += longest + 1
    return words


@pytest.mark.parametrize(
    "parsing",
    [
        # Both printed in Chen et al. 2011, doi:10.1186/1743-0003-8-13, the first after Lempel & Ziv.
        "0 001 10 100 1000 101",
        "1 0 11 110 100 010",
        # From the examples of the program AntroPy.
        "1 0 01 1110 1100 0010",
        "1 0 10101010",
    ],
)
def test_the_words_of_published_parsings(parsing: str) -> None:
    """The complexity is the number of printed words over N / log2(N)."""
    words, text = len(parsing.split()), parsing.replace(" ", "")
    assert _words(text) == words
    wanted = words / (len(text) / math.log2(len(text)))
    assert lempel_ziv_complexity(_train(text)) == pytest.approx(wanted)


@pytest.mark.parametrize("train", [np.zeros(1000), np.ones(1000)])
def test_a_train_that_never_changes_has_two_words(train: np.ndarray[tuple[int]]) -> None:
    """The second word copies the first step up to the end."""
    assert lempel_ziv_complexity(train) == pytest.approx(2 * math.log2(1000) / 1000)


@pytest.mark.parametrize("share", [0.02, 0.5])
def test_random_trains_follow_the_plain_loop(share: float) -> None:
    """Rare and frequent spikes agree with the search from every earlier place."""
    train = (np.random.default_rng(3).random(700) < share).astype(np.int8)
    words = _words("".join(map(str, train.tolist())))
    assert lempel_ziv_complexity(train) == pytest.approx(words * math.log2(700) / 700)


def test_the_shortest_trains() -> None:
    """No step has no word, and one step is one word."""
    assert lempel_ziv_complexity(np.array([])) == 0.0
    assert lempel_ziv_complexity(np.array([1])) == 1.0
