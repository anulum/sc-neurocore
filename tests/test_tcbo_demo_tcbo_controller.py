# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Controller of the TCBO demonstration

"""The controller raises the coupling factor by a proportional and an integral part."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.tcbo_demo_engine import TCBOController


def test_two_steps_by_hand() -> None:
    """A deficit of 0.4 for 0.1 s adds (2 * 0.4 + 0.5 * 0.04) * 0.1, then more."""
    controller = TCBOController(tau_h1=0.7)
    first = controller.step(p_h1=0.3, kappa=1.0, dt=0.1)
    assert first == pytest.approx(1.0 + (0.8 + 0.02) * 0.1)
    second = controller.step(p_h1=0.3, kappa=first, dt=0.1)
    assert second == pytest.approx(first + (0.8 + 0.04) * 0.1)


def test_a_surplus_adds_only_the_remembered_deficit() -> None:
    """Without a deficit the factor stays, and after one the integral still raises it."""
    controller = TCBOController(tau_h1=0.7)
    assert controller.step(p_h1=0.9, kappa=1.0, dt=0.1) == 1.0
    controller.step(p_h1=0.3, kappa=1.0, dt=0.1)
    assert controller.step(p_h1=0.9, kappa=1.0, dt=0.1) == pytest.approx(1.0 + 0.02 * 0.1)
    controller.reset()
    assert controller.step(p_h1=0.9, kappa=1.0, dt=0.1) == 1.0


def test_the_integral_and_the_factor_are_limited() -> None:
    """A deficit of 0.7 for 100 s counts as 10, and the factor stays in its range."""
    controller = TCBOController(tau_h1=0.7, Kp=0.0, Ki=0.5, kappa_max=50.0)
    controller.step(p_h1=0.0, kappa=1.0, dt=100.0)
    assert controller.step(p_h1=0.9, kappa=1.0, dt=0.1) == pytest.approx(1.0 + 5.0 * 0.1)
    limited = TCBOController(kappa_min=0.5, kappa_max=2.0)
    assert limited.step(p_h1=0.9, kappa=0.1, dt=0.1) == 0.5
    assert limited.step(p_h1=0.0, kappa=1.9, dt=1.0) == 2.0
