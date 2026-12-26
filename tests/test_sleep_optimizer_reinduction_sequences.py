# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Re-induction sequences of the sleep optimiser

"""One awakening is one sequence, however long it lasts."""

from __future__ import annotations

import numpy as np

from sc_neurocore.sleep import SleepOptimizer, SleepOptimizerConfig, SleepReportGenerator
from sc_neurocore.sleep.protocol_library import SleepProtocol
from sc_neurocore.sleep.sleep_stage_detector import SleepStage


def _run(pattern: str, attempts: int) -> tuple[str, int]:
    """Feed one second of an awake (W) or a deeply sleeping (N) brain per check.

    Parameters
    ----------
    pattern : str
        One letter for every check.
    attempts : int
        Limit of the sequences.

    Returns
    -------
    tuple[str, int]
        A star for each check with an active sequence and a dot for each other one, and
        the number of sequences in the report.
    """
    protocol = SleepProtocol(name="deep sleep only", stage_targets={SleepStage.N3: 1.0})
    optimizer = SleepOptimizer(
        protocol, SleepOptimizerConfig(fft_window=256, max_reinduction_attempts=attempts)
    )
    optimizer.start_session()
    times = np.arange(256) / 256.0
    active = ""
    for letter in pattern:
        hertz = (10.0, 20.0) if letter == "W" else (2.0,)
        optimizer.add_samples(np.sin(2.0 * np.pi * np.outer(hertz, times)).sum(axis=0))
        tick = optimizer.check_and_adapt()
        assert tick is not None
        active += "*" if tick.reinduction_active else "."
    return active, SleepReportGenerator.generate(optimizer).reinductions


def test_a_long_awakening_is_one_sequence() -> None:
    """The sequence begins with the second check and lasts to the end."""
    assert _run("WWWWWWWW", attempts=3) == (".*******", 1)


def test_the_limit_counts_awakenings() -> None:
    """The detector follows the majority of five checks, so each change shows after three."""
    pattern = "WWWWWNNNNNWWWWWNNNNN"
    both = ".******......****..."
    assert _run(pattern, attempts=2) == (both, 2)
    assert _run(pattern, attempts=1) == (both[:12] + "." * 8, 1)
    assert _run(pattern, attempts=0) == ("." * 20, 0)
