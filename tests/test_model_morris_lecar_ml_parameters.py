# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMLParameters from former test_model_morris_lecar.py

"""Focused suite: TestMLParameters from former test_model_morris_lecar.py."""

from __future__ import annotations

import itertools
import traceback
from typing import Any, Literal

import numpy as np
import pytest
from sc_neurocore.neurons.models.morris_lecar import (
    MorrisLecarNeuron,
)


class TestMLParameters:
    """Parameter behaviour of the MorrisLecarNeuron."""

    @pytest.mark.parametrize("g_ca", [2.0, 4.0, 6.0])
    def test_g_ca_sweep(self, g_ca: float) -> None:
        """The model is exercised across a sweep of g_ca."""
        n = MorrisLecarNeuron(g_ca=g_ca)
        for _ in range(20_000):
            n.step(100.0)
        assert np.isfinite(n.v)

    @pytest.mark.parametrize("g_k", [4.0, 8.0, 12.0])
    def test_g_k_sweep(self, g_k: float) -> None:
        """The model is exercised across a sweep of g_k."""
        n = MorrisLecarNeuron(g_k=g_k)
        for _ in range(20_000):
            n.step(100.0)
        assert np.isfinite(n.v)

    @pytest.mark.parametrize("phi", [0.04, 1.0 / 15.0, 0.1])
    def test_phi_timescale(self, phi: float) -> None:
        """The state stays finite across the phi timescales."""
        n = MorrisLecarNeuron(phi=phi)
        for _ in range(20_000):
            n.step(100.0)
        assert np.isfinite(n.v) and np.isfinite(n.w)

    @pytest.mark.parametrize("dt", [0.05, 0.1, 0.2])
    def test_dt_stability(self, dt: float) -> None:
        """The state stays finite across time steps."""
        n = MorrisLecarNeuron(dt=dt)
        for _ in range(20_000):
            n.step(100.0)
        assert np.isfinite(n.v) and np.isfinite(n.w)

    def test_reversal_ordering(self) -> None:
        """The reversal potentials are in physiological order."""
        n = MorrisLecarNeuron()
        assert n.e_k < n.e_l < n.e_ca

    @pytest.mark.parametrize(
        ("name", "value", "refusal"),
        [
            ("v", np.nan, "must be finite"),
            ("dt", 0.0, "must be positive"),
            ("g_ca", -4.0, "must be positive"),
            ("w", 1.5, r"w must remain in \[0, 1\]"),
        ],
    )
    def test_a_value_outside_its_bounds_is_refused_at_the_start_and_before_a_step(
        self, name: str, value: float, refusal: str
    ) -> None:
        """A neuron is not made with such a value, and one that got it later does not advance."""
        settings: dict[str, Any] = {name: value}
        with pytest.raises(ValueError, match=refusal):
            MorrisLecarNeuron(**settings)
        n = MorrisLecarNeuron()
        setattr(n, name, value)
        before = repr(vars(n))
        with pytest.raises(ValueError, match=refusal):
            n.step(100.0)
        assert repr(vars(n)) == before

    @pytest.mark.parametrize(
        ("integrator", "settings", "current", "refusal"),
        [
            ("rk4", {"dt": 1.0e300}, 1.0e30, "voltage became non-finite"),
            ("rk4", {"phi": 1.0e308}, 0.0, "potassium rate became non-finite"),
            ("rk4", {"c_m": 1.0e-300}, 1.0e100, "derivative became non-finite"),
            ("baseline_euler", {"dt": 1.0e300}, 1.0e30, "state became non-finite"),
            ("rosenbrock", {"dt": 1.0e300}, 1.0e30, "state became non-finite"),
        ],
    )
    def test_a_step_out_of_the_number_range_names_what_left_it(
        self,
        integrator: Literal["baseline_euler", "rk4", "rosenbrock"],
        settings: dict[str, Any],
        current: float,
        refusal: str,
    ) -> None:
        """Extreme but valid settings are refused where the numbers end, and the state stays."""
        n = MorrisLecarNeuron(integrator=integrator, **settings)
        before = repr(vars(n))
        with np.errstate(all="ignore"), pytest.raises(FloatingPointError, match=refusal):
            n.step(current)
        assert repr(vars(n)) == before

    def test_the_activations_are_numbers_wherever_the_voltage_is_one(self) -> None:
        """Only the voltage, the rate, the derivative or the state can leave the numbers.

        The hyperbolic tangent of any quotient of two finite numbers, the divisor being positive, is
        a number, and the calcium activation is the first to see each voltage.
        """
        extremes = (-1.7e308, -1.0e3, -60.0, 0.0, 1.0e3, 1.7e308)
        refused_by = set()
        for v, v1, v3 in itertools.product(extremes, repeat=3):
            for scale, dt in ((5e-324, 0.1), (18.0, 1.0e300), (1.7e308, 0.1)):
                n = MorrisLecarNeuron(v=v, v1=v1, v2=scale, v3=v3, v4=scale, dt=dt)
                with np.errstate(all="ignore"):
                    try:
                        n.step(0.0)
                    except FloatingPointError as refusal:
                        assert "activation became non-finite" not in str(refusal)
                        if "voltage became" in str(refusal):
                            refused_by.add(traceback.extract_tb(refusal.__traceback__)[-1].name)
        assert refused_by == {"_m_inf"}
