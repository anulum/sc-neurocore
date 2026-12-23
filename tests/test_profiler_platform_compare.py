# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCompare from former test_profiler_platform.py

"""Focused suite: TestCompare from former test_profiler_platform.py."""

from __future__ import annotations

from importlib.util import find_spec

import pytest

from sc_neurocore.energy import estimate
from sc_neurocore.profiler import compare


class TestCompare:
    """Cross-platform latency, throughput and power comparison."""

    def test_default_platforms(self) -> None:
        """The default comparison covers four platforms including Python."""
        results = compare(
            layer_sizes=[(16, 8)],
            duration=0.1,
            dt=0.001,
        )
        assert len(results) == 4
        platforms = {r.platform for r in results}
        assert "python" in platforms

    def test_specific_platforms(self) -> None:
        """A named platform list limits the comparison."""
        results = compare(
            layer_sizes=[(16, 8)],
            platforms=["python"],
        )
        assert len(results) == 1
        assert results[0].platform == "python"

    def test_python_estimates(self) -> None:
        """The Python estimate has positive latency, throughput and power."""
        results = compare(
            layer_sizes=[(100, 50)],
            duration=0.1,
            dt=0.001,
            platforms=["python"],
        )
        r = results[0]
        assert r.latency_ms > 0
        assert r.throughput_inf_per_s > 0
        assert r.power_mw > 0
        assert r.energy_per_inf_nj > 0

    def test_rust_platform(self) -> None:
        """The Rust estimate has a positive latency."""
        results = compare(
            layer_sizes=[(16, 8)],
            platforms=["rust"],
        )
        r = results[0]
        assert r.platform == "rust"
        assert r.latency_ms > 0
        assert r.available is (find_spec("sc_neurocore_engine") is not None)
        assert r.notes == (
            "assumes 0.1 µs per neuron and step" if r.available else "engine not installed"
        )

    @pytest.mark.parametrize(("platform", "microseconds"), [("python", 1.0), ("rust", 0.1)])
    def test_a_processor_row_counts_neurons_and_steps_but_no_weights(
        self, platform: str, microseconds: float
    ) -> None:
        """The time follows from neurons and steps alone, and the note names the assumption."""
        small, large = (
            compare([(inputs, 50)], duration=0.2, dt=0.001, platforms=[platform])[0]
            for inputs in (1, 10_000)
        )
        assert small == large
        assert small.latency_ms == pytest.approx(50 * 200 * microseconds / 1000)
        assert small.energy_per_inf_nj == pytest.approx(small.latency_ms * small.power_mw * 1000)

    def test_fpga_platform(self) -> None:
        """The iCE40 FPGA estimate has a positive latency."""
        results = compare(
            layer_sizes=[(16, 8)],
            platforms=["fpga_ice40"],
        )
        r = results[0]
        assert r.platform == "fpga_ice40"
        assert r.latency_ms > 0
        report = estimate([(16, 8)], target="ice40")
        assert r.energy_per_inf_nj == report.energy_per_inference_nj
        assert r.latency_ms == pytest.approx(report.total_latency_cycles / 100_000)
        assert r == compare([(16, 8)], duration=9.0, platforms=["fpga_ice40"])[0]

    def test_unknown_platform(self) -> None:
        """An unknown platform is reported as unavailable."""
        results = compare(
            layer_sizes=[(16, 8)],
            platforms=["quantum_computer"],
        )
        r = results[0]
        assert r.available is False
        assert "Unknown" in r.notes

    def test_sorted_by_energy(self) -> None:
        """Available results are sorted by energy per inference."""
        results = compare(
            layer_sizes=[(32, 16)],
            platforms=["python", "fpga_artix7"],
        )
        available = [r for r in results if r.available]
        for i in range(len(available) - 1):
            assert available[i].energy_per_inf_nj <= available[i + 1].energy_per_inf_nj
