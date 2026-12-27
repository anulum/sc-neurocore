# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spike statistics with and without their Rust helper

"""The spike statistics give the same values with the Rust helper and without it.

``SC_NEUROCORE_NO_RUST`` keeps a process from loading the helper ``spike_stats_core``. Where the helper
is not built, both processes compute in Python and the comparison holds trivially.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

PROGRAM = """
import json
import numpy as np
from sc_neurocore.analysis.spike_stats import (
    approximate_entropy, kozachenko_leonenko_mi, lempel_ziv_complexity, permutation_entropy,
    sample_entropy, spike_train_entropy,
)
rng = np.random.default_rng(23)
train = (rng.random(400) < 0.35).astype(np.int8)
x = rng.normal(size=200)
print(json.dumps({
    "approximate entropy": approximate_entropy(train),
    "Lempel-Ziv complexity": lempel_ziv_complexity(train),
    "permutation entropy": permutation_entropy(train),
    "sample entropy": sample_entropy(train),
    "sample entropy without a longer match": sample_entropy(np.array([0, 0, 1, 0, 0, 0])),
    "word entropy": spike_train_entropy(train, bin_size=2, word_length=5),
    "neighbour estimate": kozachenko_leonenko_mi(x, x + rng.normal(size=200)),
    "neighbour estimate of counts": kozachenko_leonenko_mi(train[:200], train[200:] + train[:200]),
}))
"""


def _values(no_rust: str) -> dict[str, float]:
    """Run the program in a process of its own and return the values it prints."""
    run = subprocess.run(
        [sys.executable, "-c", PROGRAM],
        env={**os.environ, "SC_NEUROCORE_NO_RUST": no_rust},
        capture_output=True,
        text=True,
        check=True,
    )
    values: dict[str, float] = json.loads(run.stdout)
    return values


def test_the_rust_helper_changes_no_value() -> None:
    """Every measure that the helper takes over agrees to twelve digits with the Python code."""
    with_helper, without = _values(""), _values("1")
    assert len(without) == 8
    assert with_helper == pytest.approx(without, rel=1e-12)
