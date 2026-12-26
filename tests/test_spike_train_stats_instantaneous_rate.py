# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestInstantaneousRate from former test_spike_train_stats.py

"""Focused suite: TestInstantaneousRate from former test_spike_train_stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    instantaneous_rate,
)
from tests.spike_train_stats_support import (
    _poisson_train,
)


class TestInstantaneousRate:
    """Kernel estimates of the instantaneous firing rate."""

    def test_gaussian(self) -> None:
        """A Gaussian kernel gives one positive-mean rate value per step."""
        train = _poisson_train(100.0, 1.0)
        rate = instantaneous_rate(train, kernel="gaussian", sigma_ms=20.0)
        assert rate.size == train.size
        assert rate.mean() > 0

    def test_exponential(self) -> None:
        """An exponential kernel gives a non-empty rate."""
        rate = instantaneous_rate(_poisson_train(50.0, 0.5), kernel="exponential")
        assert rate.size > 0

    def test_rectangular(self) -> None:
        """A rectangular kernel gives a non-empty rate."""
        rate = instantaneous_rate(_poisson_train(50.0, 0.5), kernel="rectangular")
        assert rate.size > 0

    def test_unknown_kernel_is_refused(self) -> None:
        """A kernel other than the three supported ones is refused by name."""
        with pytest.raises(ValueError, match=r"^Unknown kernel: triangular$"):
            instantaneous_rate(_poisson_train(50.0, 0.5), kernel="triangular")

    @pytest.mark.parametrize("kernel", ["gaussian", "exponential", "rectangular"])
    @pytest.mark.parametrize("steps", [0, 1, 30, 61, 400])
    def test_each_step_has_one_value(self, kernel: str, steps: int) -> None:
        """A train that is shorter than the kernel gets no more values than it has steps."""
        rate = instantaneous_rate(np.ones(steps, dtype=np.int8), kernel=kernel, sigma_ms=10.0)
        assert rate.size == steps

    def test_an_exponential_rate_begins_at_the_spike(self) -> None:
        """Nothing before the spike, then a decay with the time constant, of area one."""
        train = np.zeros(200, dtype=np.int8)
        train[100] = 1
        rate = instantaneous_rate(train, dt=0.001, kernel="exponential", sigma_ms=10.0)
        assert not rate[:100].any()
        assert rate[100:150] / rate[100] == pytest.approx(np.exp(-np.arange(50) / 10))
        assert rate.sum() * 0.001 == pytest.approx(1.0)

    @pytest.mark.parametrize("kernel", ["gaussian", "rectangular"])
    def test_the_other_kernels_lie_around_the_spike(self, kernel: str) -> None:
        """The rate is highest at the spike and the same on both sides of it."""
        train = np.zeros(201, dtype=np.int8)
        train[100] = 1
        rate = instantaneous_rate(train, dt=0.001, kernel=kernel, sigma_ms=10.0)
        assert rate[100] == rate.max()
        assert rate == pytest.approx(rate[::-1])
        assert rate.sum() * 0.001 == pytest.approx(1.0)

    def test_a_kernel_has_all_of_its_steps(self) -> None:
        """0.3 ms to each side at steps of 0.1 ms are seven steps in all."""
        train = np.zeros(21, dtype=np.int8)
        train[10] = 1
        rate = instantaneous_rate(train, dt=1e-4, kernel="rectangular", sigma_ms=0.3)
        assert np.flatnonzero(rate > 1.0).tolist() == list(range(7, 14))
