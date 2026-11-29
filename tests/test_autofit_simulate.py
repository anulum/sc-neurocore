# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSimulate from former test_autofit.py

"""Focused suite: TestSimulate from former test_autofit.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.autofit.fitter import (
    _simulate,
)
from typing import Never


class TestSimulate:
    """Simulating a model for fitting."""

    def test_with_mock_model(self) -> None:
        """A simulated trace has one value per input step."""

        class MockNeuron:
            def __init__(self) -> None:
                self.v = 0.0
                self.dt = 1.0

            def step(self, current: float) -> None:
                self.v += current * 0.1

        v = _simulate(MockNeuron, {}, np.ones(10), dt=0.1)
        assert len(v) == 10
        assert v[-1] > 0

    def test_model_with_params(self) -> None:
        """Model parameters reach the simulated model."""

        class MockNeuron:
            def __init__(self, gain: float = 1.0) -> None:
                self.v = 0.0
                self.gain = gain

            def step(self, current: float) -> None:
                self.v = current * self.gain

        v = _simulate(MockNeuron, {"gain": 2.0}, np.ones(5), dt=0.1)
        assert v[-1] == pytest.approx(2.0)

    def test_model_step_failure_is_propagated(self) -> None:
        """A model step failure is propagated without a fabricated padded trace."""

        class BrokenNeuron:
            def __init__(self) -> None:
                self.v = 0.0

            def step(self, current: float) -> Never:
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _simulate(BrokenNeuron, {}, np.ones(5), dt=0.1)

    def test_model_init_failure_is_propagated(self) -> None:
        """A rejected constructor parameter is propagated instead of silently replaced."""

        class FussyNeuron:
            def __init__(self, required_param: str | None = None) -> None:
                if required_param == "bad":
                    raise TypeError("bad param")
                self.v = 0.0

            def step(self, current: float) -> None:
                self.v = current

        with pytest.raises(TypeError, match="bad param"):
            _simulate(FussyNeuron, {"required_param": "bad"}, np.ones(3), dt=0.1)
