# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPoissonValidation from former test_model_poisson.py

"""Focused suite: TestPoissonValidation from former test_model_poisson.py."""

from __future__ import annotations

import math
import numpy as np
import pytest
from sc_neurocore.neurons.models.poisson import (
    PoissonNeuron,
)
from typing import (
    cast,
)
from tests.studio_linked_installation import changed_installation, run_in_installation
from pathlib import Path


class TestPoissonValidation:
    """Input and state validation of the PoissonNeuron."""

    @pytest.mark.parametrize("rate_hz", [-1.0, np.nan, np.inf, -np.inf])
    def test_rejects_negative_or_non_finite_baseline_rate(self, rate_hz: float) -> None:
        """The model rejects negative or non-finite baseline rate."""
        with pytest.raises(ValueError, match="rate_hz"):
            PoissonNeuron(rate_hz=rate_hz)

    @pytest.mark.parametrize("dt_ms", [0.0, -1.0, np.nan, np.inf])
    def test_rejects_non_positive_or_non_finite_dt(self, dt_ms: float) -> None:
        """The model rejects non-positive or non-finite dt."""
        with pytest.raises(ValueError, match="dt_ms"):
            PoissonNeuron(dt_ms=dt_ms)

    def test_probability_uses_bounded_poisson_interval_transform(self) -> None:
        """Probability uses bounded poisson interval transform."""
        neuron = PoissonNeuron(rate_hz=2000.0, dt_ms=1.0)
        assert neuron._probability(neuron.rate_hz) == pytest.approx(1.0 - math.exp(-2.0))

    def test_probability_rejects_an_invalid_direct_rate_contract(self) -> None:
        """The internal probability boundary rejects invalid caller input."""
        neuron = PoissonNeuron()
        with pytest.raises(ValueError, match="rate_hz"):
            neuron._probability(-1.0)

    def test_probability_rejects_a_non_finite_math_result(self, tmp_path: Path) -> None:
        """A failed exponential evaluation cannot advance the event stream.

        The mathematics of this installation fails after the neuron was made.
        """
        fault = """import types

_committed_math = math
FAILED = False


def _expm1(value):
    return math.nan if FAILED else _committed_math.expm1(value)


math = types.SimpleNamespace(**{**vars(math), "expm1": _expm1})
"""
        source = changed_installation(tmp_path, "neurons/models/poisson.py", fault)
        script = """
import json
from sc_neurocore.neurons.models import poisson
neuron = poisson.PoissonNeuron(seed=42)
before = neuron.rng_state
poisson.FAILED = True
try:
    neuron.step()
except ValueError as error:
    print(json.dumps({"refused": str(error), "kept": neuron.rng_state == before}))
"""
        answer = run_in_installation(source, script)
        assert "spike probability" in answer["refused"]
        assert answer["kept"] is True

    @pytest.mark.parametrize("rate_override", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_rate_override(self, rate_override: float) -> None:
        """The model rejects non-finite rate override."""
        n = PoissonNeuron(rate_hz=100.0)
        with pytest.raises(ValueError, match="rate_override"):
            n.step(rate_override=rate_override)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("rate_hz", -1.0, "rate_hz"),
            ("rate_hz", np.nan, "rate_hz"),
            ("dt_ms", 0.0, "dt_ms"),
            ("dt_ms", np.inf, "dt_ms"),
        ],
    )
    def test_rejects_corrupted_runtime_rate_state_before_probability(
        self, field: str, value: float, message: str
    ) -> None:
        """The model rejects corrupted runtime rate state before probability."""
        n = PoissonNeuron(rate_hz=100.0, dt_ms=1.0)
        setattr(n, field, value)
        with pytest.raises(ValueError, match=message):
            n.step()

    def test_rejects_non_finite_interval_hazard_before_sampling(self) -> None:
        """The model rejects non-finite interval hazard before sampling."""
        n = PoissonNeuron(rate_hz=100.0, dt_ms=1.0)
        n.rate_hz = 1.0e308
        n.dt_ms = 1.0e308
        with pytest.raises(ValueError, match="interval hazard"):
            n.step()

    def test_high_rate_override_saturates_without_invalid_probability(self) -> None:
        """High rate override saturates without invalid probability."""
        n = PoissonNeuron(rate_hz=100.0, dt_ms=1.0)
        spikes = sum(n.step(rate_override=1.0e9) for _ in range(100))
        assert spikes == 100

    @pytest.mark.parametrize(
        ("n_steps", "backend", "rate_override", "message"),
        [
            (True, "python", -1.0, "n_steps"),
            (1.5, "python", -1.0, "n_steps"),
            (-1, "python", -1.0, "n_steps"),
            (1, "unknown", -1.0, "backend"),
            (1, "python", math.nan, "rate_override"),
        ],
    )
    def test_batch_rejects_invalid_public_contracts(
        self,
        n_steps: object,
        backend: str,
        rate_override: float,
        message: str,
    ) -> None:
        """Reject malformed batch work before changing the replay state."""
        neuron = PoissonNeuron(seed=42)
        initial_state = neuron.rng_state
        with pytest.raises(ValueError, match=message):
            neuron.simulate(cast(int, n_steps), rate_override, backend)
        assert neuron.rng_state == initial_state
