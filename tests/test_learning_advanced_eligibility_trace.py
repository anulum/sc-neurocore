# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEligibilityTrace from former test_learning_advanced.py

"""Focused suite: TestEligibilityTrace from former test_learning_advanced.py."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sc_neurocore.learning.advanced import (
    BPTTLearner,
    EligibilityTrace,
    MetaLearner,
    TBPTTLearner,
)
from tests.learning_advanced_support import _make_small_network


class TestEligibilityTrace:
    """Eligibility traces for learning."""

    def test_trace_starts_zero(self) -> None:
        """A new trace is all zeros."""
        et = EligibilityTrace(tau_e=20.0, dt=1.0)
        pre = np.zeros(5)
        post = np.zeros(3)
        error = np.ones(3)
        dw = et.update(pre, post, error)
        assert dw.shape == (5, 3)
        np.testing.assert_allclose(dw, 0.0)

    def test_trace_accumulates(self) -> None:
        """Coincident spikes build up the trace."""
        et = EligibilityTrace(tau_e=20.0, dt=1.0)
        pre = np.array([1.0, 0.0, 0.0])
        post = np.array([0.0, 1.0])
        error = np.array([1.0, 1.0])
        dw1 = et.update(pre, post, error)
        # Pre=1 and post=1 should produce nonzero at [0,1]
        assert dw1[0, 1] > 0

    def test_trace_decays(self) -> None:
        """Without spikes the trace decays."""
        et = EligibilityTrace(tau_e=10.0, dt=1.0)
        pre = np.array([1.0, 0.0])
        post = np.array([1.0])
        error = np.array([1.0])
        dw1 = et.update(pre, post, error)
        # Next step with no spikes — trace should decay
        dw2 = et.update(np.zeros(2), np.zeros(1), np.array([1.0]))
        assert abs(dw2[0, 0]) < abs(dw1[0, 0])

    def test_error_gating(self) -> None:
        """Zero error should produce zero weight delta."""
        et = EligibilityTrace(tau_e=20.0, dt=1.0)
        pre = np.array([1.0])
        post = np.array([1.0])
        dw = et.update(pre, post, np.array([0.0]))
        np.testing.assert_allclose(dw, 0.0)

    def test_decay_constant(self) -> None:
        """The decay matches the time constant."""
        et = EligibilityTrace(tau_e=20.0, dt=1.0)
        expected_decay = np.exp(-1.0 / 20.0)
        np.testing.assert_allclose(et.decay, expected_decay)

    def test_rejects_invalid_parameters_and_shapes(self) -> None:
        """Invalid time constants, non-1D, mismatched, non-finite, or resized traces fail."""
        with pytest.raises(ValueError, match="tau_e"):
            EligibilityTrace(tau_e=0.0)
        with pytest.raises(ValueError, match="dt"):
            EligibilityTrace(dt=-1.0)

        et = EligibilityTrace(tau_e=10.0, dt=1.0)
        with pytest.raises(ValueError, match="1D"):
            et.update(np.ones((2, 1)), np.ones(1), np.ones(1))
        with pytest.raises(ValueError, match="error_signal"):
            et.update(np.ones(2), np.ones(3), np.ones(2))
        with pytest.raises(ValueError, match="finite"):
            et.update(np.array([np.nan]), np.ones(1), np.ones(1))

        et.update(np.ones(2), np.ones(3), np.ones(3))
        with pytest.raises(ValueError, match="expected trace shape"):
            et.update(np.ones(4), np.ones(3), np.ones(3))

    def test_learner_hyperparameter_guards(self) -> None:
        """BPTT, TBPTT, and MetaLearner reject negative/non-finite rates and bad counts."""
        net, proj = _make_small_network()
        n_src = proj.source.n
        n_tgt = proj.target.n

        def loss(p: np.ndarray[Any, Any], t: np.ndarray[Any, Any]) -> float:
            return float(np.mean((p - t) ** 2))

        with pytest.raises(ValueError, match="lr"):
            BPTTLearner(net, loss_fn=loss, lr=-1e-3)
        with pytest.raises(ValueError, match="lr"):
            TBPTTLearner(net, loss_fn=loss, lr=float("nan"))
        with pytest.raises(TypeError, match="k must be an integer"):
            TBPTTLearner(net, loss_fn=loss, k=cast(Any, True)).train_step(
                np.zeros((1, n_src)), np.zeros((1, n_tgt))
            )
        with pytest.raises(ValueError, match="inner_lr"):
            MetaLearner(net, inner_lr=-0.1)
        with pytest.raises(ValueError, match="outer_lr"):
            MetaLearner(net, outer_lr=float("inf"))

        ml = MetaLearner(net)
        with pytest.raises(ValueError, match="n_steps"):
            ml.inner_loop((np.zeros((1, n_src)), np.zeros((1, n_tgt))), n_steps=0)
        with pytest.raises(TypeError, match="n_steps"):
            ml.inner_loop((np.zeros((1, n_src)), np.zeros((1, n_tgt))), n_steps=cast(Any, True))
