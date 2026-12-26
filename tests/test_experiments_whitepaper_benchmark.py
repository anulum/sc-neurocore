# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Layer benchmark

"""The estimates follow from the counts, and the size can be chosen."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.whitepaper_benchmark import main, run_whitepaper_benchmark


def test_the_energy_follows_from_the_counts(capsys: pytest.CaptureFixture[str]) -> None:
    """Count 0.1 fJ for an AND and 5 fJ for a bit that is read."""
    result = run_whitepaper_benchmark(n_inputs=20, n_neurons=10, length=128, trials=2)
    operations = 20 * 10 * 128
    energy = operations * 0.1e-15 + (operations + 20 * 128) * 5e-15
    assert result.bit_operations == operations
    assert result.latency > 0.0
    assert result.energy == pytest.approx(energy)
    assert result.co2 == pytest.approx(energy / 3.6e6 * 475, rel=1e-4)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Layer: 20 inputs, 10 neurons, 128 bits, JIT ")
    assert lines[3] == f"Mean latency of a forward pass: {result.latency * 1000:.2f} ms"
    assert lines[4] == f"Bit operations per second: {operations / result.latency:.2e}"
    assert lines[-1].startswith("Not measured: ")


def test_the_size_can_be_chosen(capsys: pytest.CaptureFixture[str]) -> None:
    """A layer of 1000 neurons is too much for some computers."""
    main(["--size", "16"])
    assert capsys.readouterr().out.startswith("Layer: 16 inputs, 16 neurons, 1024 bits, JIT ")
