# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHodgkinHuxleyNeuronSimulate from former test_model_hodgkin_huxley.py

"""Focused suite: TestHodgkinHuxleyNeuronSimulate from former test_model_hodgkin_huxley.py."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from sc_neurocore.neurons.models.hodgkin_huxley import (
    HodgkinHuxleyNeuron,
)
from tests.engine_requirement import require_engine


class TestHodgkinHuxleyNeuronSimulate:
    """Engineering-verification surface for ``HodgkinHuxleyNeuron.simulate``."""

    def test_simulate_python_returns_finite_trace(self) -> None:
        """Simulate python returns finite trace."""
        n = HodgkinHuxleyNeuron()
        trace, spikes = n.simulate(1000, current=10.0, backend="python")
        assert trace.shape == (1000,)
        assert np.all(np.isfinite(trace))
        assert spikes >= 1

    def test_simulate_rust_matches_or_ulp_python(self) -> None:
        """Simulate rust matches or ULP python."""
        require_engine()
        py = HodgkinHuxleyNeuron()
        rs = HodgkinHuxleyNeuron()
        tr_py, sp_py = py.simulate(1000, current=10.0, backend="python")
        tr_rs, sp_rs = rs.simulate(1000, current=10.0, backend="rust")
        assert sp_py == sp_rs
        max_diff = float(np.max(np.abs(tr_py - tr_rs)))
        assert max_diff < 1e-9

    @pytest.mark.parametrize(
        "n",
        [HodgkinHuxleyNeuron(dt=0.02), HodgkinHuxleyNeuron(integrator="rk4")],
        ids=["timestep", "integrator"],
    )
    def test_simulate_rust_rejects_non_default(self, n: HodgkinHuxleyNeuron) -> None:
        """The engine knows the factory settings only, and the automatic choice then takes Python."""
        require_engine()
        before = repr(vars(n))
        with pytest.raises(RuntimeError, match="factory-default"):
            n.simulate(10, current=0.0, backend="rust")
        assert repr(vars(n)) == before
        reference = replace(n)
        trace, spikes = n.simulate(10, current=10.0)
        expected, expected_spikes = reference.simulate(10, current=10.0, backend="python")
        np.testing.assert_array_equal(trace, expected)
        assert spikes == expected_spikes

    @pytest.mark.parametrize(
        ("n_steps", "current", "backend", "refusal"),
        [
            (-1, 0.0, "auto", "n_steps must be non-negative"),
            (3, 0.0, "go", "backend must be auto/python/rust/mojo, got 'go'"),
            (3, np.inf, "auto", "current must be finite"),
        ],
    )
    def test_a_batch_with_a_wrong_argument_is_refused(
        self, n_steps: int, current: float, backend: str, refusal: str
    ) -> None:
        """A wrong count, lane or current changes nothing."""
        n = HodgkinHuxleyNeuron()
        before = repr(vars(n))
        with pytest.raises(ValueError, match=refusal):
            n.simulate(n_steps, current=current, backend=backend)
        assert repr(vars(n)) == before

    @pytest.mark.parametrize("integrator", ["baseline_euler", "rk4", "rosenbrock"])
    def test_a_state_beyond_the_number_range_is_refused_as_an_unphysical_one(
        self, integrator: Literal["baseline_euler", "rk4", "rosenbrock"]
    ) -> None:
        """A power that no float can hold gets the refusal of every other bad candidate."""
        n = HodgkinHuxleyNeuron(integrator=integrator)
        before = (n.v, n.m, n.h, n.n)
        with np.errstate(all="ignore"), pytest.raises(FloatingPointError, match="physical bounds"):
            n.step(-1.0e6)
        assert (n.v, n.m, n.h, n.n) == before

    def test_a_refused_python_batch_leaves_the_state_from_before_it(self) -> None:
        """The first step is accepted, the second is not, and the batch counts as a whole."""
        n = HodgkinHuxleyNeuron()
        before = (n.v, n.m, n.h, n.n)
        assert n.step(-100.0) == 0
        n.reset()
        with np.errstate(all="ignore"), pytest.raises(FloatingPointError, match="physical bounds"):
            n.simulate(10, current=-100.0, backend="python")
        assert (n.v, n.m, n.h, n.n) == before
