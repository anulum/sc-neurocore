# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pattern demonstrations started as programs

"""``python -m`` starts each pattern demonstration with its default settings."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from tests.interrupt_support import python_interrupts
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def _command(module: str) -> list[str]:
    """Return the command that starts a demonstration.

    Parameters
    ----------
    module : str
        Its module in ``sc_neurocore.experiments``.

    Returns
    -------
    list[str]
        The command; what the program prints is not held back.
    """
    return [sys.executable, "-u", "-m", f"sc_neurocore.experiments.{module}"]


def _lines(module: str) -> list[str]:
    """Run a demonstration to its end and return the lines it prints.

    Parameters
    ----------
    module : str
        Its module in ``sc_neurocore.experiments``.

    Returns
    -------
    list[str]
        The lines.
    """
    run = subprocess.run(
        _command(module),
        env=ENVIRONMENT,
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=True,
    )
    return run.stdout.splitlines()


def test_the_demonstration_with_two_patterns_presents_each_ten_times() -> None:
    """Ten new presentations of each pattern are classified, all of them correctly."""
    assert _lines("demo_pattern_classification")[2:] == [
        "Test accuracy, nearest mean rate vector: 100.0%",
        "True classes:  [0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1]",
        "Given classes: [0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1]",
    ]


def test_the_demonstration_with_three_patterns_presents_each_eighteen_times() -> None:
    """The printed accuracy is the share of the 54 presentations on the diagonal."""
    lines = _lines("demo_pattern_classification_3class")
    assert lines[4] == "Confusion matrix (rows true, columns given):"
    confusion = [[int(count) for count in line.strip("[] ").split()] for line in lines[5:]]
    assert [sum(row) for row in confusion] == [18, 18, 18]
    right = sum(confusion[label][label] for label in range(3))
    assert lines[3] == f"Test accuracy with three classes: {right / 54 * 100:.1f}%"


def test_a_sweep_that_is_stopped_has_printed_what_it_measured() -> None:
    """The sweep of 27 settings starts with the first and gives each result at once."""
    with (
        python_interrupts(),
        subprocess.Popen(
            _command("demo_param_sweep"),
            env=ENVIRONMENT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as sweep,
    ):
        assert sweep.stdout is not None
        first = sweep.stdout.readline()
        sweep.send_signal(signal.SIGINT)
        _, errors = sweep.communicate(timeout=time_limit(900))
    assert first.startswith("n_neurons=5, steps=2500, noise_std=0.03: accuracy ")
    assert sweep.returncode == -signal.SIGINT
    assert errors.splitlines()[-1] == "KeyboardInterrupt"
