# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestIzhikevichNeuron from former test_tinysc_ports.py

"""Focused suite: TestIzhikevichNeuron from former test_tinysc_ports.py."""

from __future__ import annotations

import pytest

from sc_neurocore.edge.neuron import (
    IzhikevichNeuron,
)

_TICKS_PER_MS = 256
_PRESETS = {
    "regular_spiking": (0.02, 0.2, -65.0, 8.0),
    "fast_spiking": (0.1, 0.2, -65.0, 2.0),
    "chattering": (0.02, 0.2, -50.0, 2.0),
    "intrinsic_burst": (0.02, 0.2, -55.0, 4.0),
}


def _spike_ticks(preset: str, current: float, ticks: int) -> tuple[list[int], list[int]]:
    """Return the spikes of the integer neuron and of the same Euler steps in double precision."""
    neuron: IzhikevichNeuron = getattr(IzhikevichNeuron, preset)()
    a, b, c, d = _PRESETS[preset]
    v, u = -65.0, -14.0
    integer, double = [], []
    for tick in range(ticks):
        if neuron.tick(round(current * 65536)):
            integer.append(tick)
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + current
        du = a * (b * v - u)
        v, u = v + dv / _TICKS_PER_MS, u + du / _TICKS_PER_MS
        if v >= 30.0:
            v, u = c, u + d
            double.append(tick)
    return integer, double


class TestIzhikevichNeuron:
    """The fixed-point Izhikevich neuron of the tiny SC port."""

    def test_regular_spiking(self) -> None:
        """Regular spiking sets its recovery rate."""
        n = IzhikevichNeuron.regular_spiking()
        assert n.a_q16 == 1311

    def test_fast_spiking(self) -> None:
        """Fast spiking sets its recovery rate."""
        n = IzhikevichNeuron.fast_spiking()
        assert n.a_q16 == 6554

    def test_modes_differ(self) -> None:
        """Regular and fast spiking differ."""
        rs = IzhikevichNeuron.regular_spiking()
        fs = IzhikevichNeuron.fast_spiking()
        assert rs.a_q16 != fs.a_q16

    def test_tick_without_strong_input_does_not_immediately_spike(self) -> None:
        """A weak input does not make the neuron spike at once."""
        n = IzhikevichNeuron.regular_spiking()
        spiked = n.tick(0)
        assert spiked is False
        assert n.spike_count == 0

    @pytest.mark.parametrize("preset", sorted(_PRESETS))
    @pytest.mark.parametrize("current", [-10.0, 0.0])
    def test_it_is_silent_without_an_exciting_current(self, preset: str, current: float) -> None:
        """Without input, and under inhibition, no preset fires within 300 ms."""
        assert _spike_ticks(preset, current, 300 * _TICKS_PER_MS) == ([], [])

    @pytest.mark.parametrize("preset", sorted(_PRESETS))
    @pytest.mark.parametrize("current", [5.0, 10.0, 20.0])
    def test_it_follows_the_equation(self, preset: str, current: float) -> None:
        """Each spike of 300 ms comes within 0.5 ms of the one in double precision."""
        integer, double = _spike_ticks(preset, current, 300 * _TICKS_PER_MS)
        assert len(integer) == len(double) > 0
        assert max(abs(x - y) for x, y in zip(integer, double, strict=True)) <= _TICKS_PER_MS // 2

    def test_the_state_stays_within_32_bits(self) -> None:
        """Currents beyond the range of the state end at its limits."""
        n = IzhikevichNeuron.regular_spiking()
        n.tick(-(1 << 45))
        assert n.v_q16 == -(1 << 31)
        n.u_q16 = (1 << 31) - 1
        assert n.tick(1 << 45)
        assert (n.v_q16, n.u_q16) == (n.c_q16, (1 << 31) - 1)

    def test_reset_returns_to_the_first_state(self) -> None:
        """A reset neuron repeats its first run."""
        n = IzhikevichNeuron.chattering()
        first = [n.tick(10 << 16) for _ in range(20 * _TICKS_PER_MS)]
        assert any(first)
        n.reset()
        assert n.spike_count == 0
        assert (n.v_q16, n.u_q16) == (n.c_q16, -917504)
