# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHHParameters from former test_model_hodgkin_huxley.py

"""Focused suite: TestHHParameters from former test_model_hodgkin_huxley.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sc_neurocore.neurons.models.hodgkin_huxley import (
    HodgkinHuxleyNeuron,
)


class TestHHParameters:
    """Parameter behaviour of the HodgkinHuxleyNeuron."""

    @pytest.mark.parametrize("dt", [0.005, 0.01, 0.02])
    def test_dt_stability(self, dt: float) -> None:
        """The state stays finite across time steps."""
        n = HodgkinHuxleyNeuron(dt=dt)
        for _ in range(2000):
            n.step(10.0)
        assert np.isfinite(n.v)

    def test_deterministic(self) -> None:
        """The same inputs give the same trace."""
        traces = []
        for _ in range(2):
            n = HodgkinHuxleyNeuron()
            trace = [(n.step(10.0), n.v) for _ in range(100)]
            traces.append(trace)
        assert traces[0] == traces[1]

    @pytest.mark.parametrize(
        ("name", "value", "refusal"),
        [
            ("v", np.nan, "v must be finite"),
            ("e_na", np.inf, "e_na must be finite"),
            ("c_m", 0.0, "c_m must be positive"),
            ("dt", -0.01, "dt must be positive"),
            ("g_na", -1.0, "g_na must be non-negative"),
            ("v", 300.0, "outside finite physical bounds"),
            ("m", 2.0, "outside finite physical bounds"),
        ],
    )
    def test_a_value_outside_its_bounds_is_refused_at_the_start_and_before_a_step(
        self, name: str, value: float, refusal: str
    ) -> None:
        """A neuron is not made with such a value, and one that got it later does not advance."""
        settings: dict[str, Any] = {name: value}
        with pytest.raises(ValueError, match=refusal):
            HodgkinHuxleyNeuron(**settings)
        n = HodgkinHuxleyNeuron()
        setattr(n, name, value)
        before = repr(vars(n))
        with pytest.raises(ValueError, match=refusal):
            n.step(10.0)
        assert repr(vars(n)) == before

    def test_a_truth_value_is_no_current(self) -> None:
        """A comparison given by mistake is not taken for one microampere."""
        n = HodgkinHuxleyNeuron()
        before = repr(vars(n))
        with pytest.raises(TypeError, match="current must be a finite float"):
            n.step(True)
        assert repr(vars(n)) == before
