# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for learning rate schedulers

"""Tests for learning rate schedulers."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.learning.schedulers import (
    StepScheduler,
    ExponentialScheduler,
    CosineScheduler,
    WarmupCosineScheduler,
)


def test_step_scheduler_drops_at_interval() -> None:
    """The rate drops with the last step of an interval."""
    s = StepScheduler(lr_init=0.1, step_size=5, gamma=0.5)
    for _ in range(4):
        s.step()
    assert s.lr == 0.1
    s.step()  # step 5
    assert abs(s.lr - 0.05) < 1e-10


def test_step_scheduler_multiple_drops() -> None:
    """Two intervals give two drops."""
    s = StepScheduler(lr_init=1.0, step_size=3, gamma=0.1)
    for _ in range(6):
        s.step()
    assert abs(s.lr - 0.01) < 1e-10


def test_exponential_scheduler_decays() -> None:
    """Ten steps give the tenth power."""
    s = ExponentialScheduler(lr_init=1.0, gamma=0.9)
    for _ in range(10):
        s.step()
    assert abs(s.lr - 0.9**10) < 1e-10


def test_cosine_scheduler_endpoints() -> None:
    """The schedule starts at the first rate and ends at the lowest."""
    s = CosineScheduler(lr_init=0.1, lr_min=0.001, total_steps=100)
    assert s.lr == 0.1
    for _ in range(100):
        s.step()
    assert abs(s.lr - 0.001) < 1e-6


def test_cosine_scheduler_midpoint() -> None:
    """Half of the steps lie in the middle of the cosine."""
    s = CosineScheduler(lr_init=1.0, lr_min=0.0, total_steps=100)
    for _ in range(50):
        s.step()
    expected = 0.5 * (1 + math.cos(math.pi * 0.5))
    assert abs(s.lr - expected) < 1e-6


def test_warmup_cosine_warmup_phase() -> None:
    """The warmup rises in a straight line."""
    s = WarmupCosineScheduler(lr_init=0.1, lr_min=0.001, warmup_steps=10, total_steps=100)
    assert s.lr == 0.0
    for _ in range(5):
        s.step()
    assert abs(s.lr - 0.05) < 1e-10


def test_warmup_cosine_peak_and_decay() -> None:
    """The peak follows the warmup, the lowest rate the decay."""
    s = WarmupCosineScheduler(lr_init=0.1, lr_min=0.001, warmup_steps=10, total_steps=110)
    for _ in range(10):
        s.step()
    assert abs(s.lr - 0.1) < 1e-10
    for _ in range(100):
        s.step()
    assert abs(s.lr - 0.001) < 1e-4


def test_cosine_reset() -> None:
    """A reset starts the schedule again."""
    s = CosineScheduler(lr_init=0.1, lr_min=0.0, total_steps=50)
    for _ in range(50):
        s.step()
    s.reset()
    assert s.lr == 0.1
    assert s._count == 0


def test_step_scheduler_reset() -> None:
    """A reset clears the counter."""
    s = StepScheduler(lr_init=1.0, step_size=3, gamma=0.1)
    for _ in range(6):
        s.step()
    s.reset()
    assert s._count == 0


def test_exponential_scheduler_reset() -> None:
    """A reset of a schedule without a counter is allowed."""
    s = ExponentialScheduler(lr_init=1.0, gamma=0.9)
    for _ in range(10):
        s.step()
    s.reset()


def test_warmup_cosine_reset() -> None:
    """A reset goes back to the start of the warmup."""
    s = WarmupCosineScheduler(lr_init=0.1, lr_min=0.001, warmup_steps=10, total_steps=100)
    for _ in range(50):
        s.step()
    s.reset()
    assert s.lr == 0.0
    assert s._count == 0


def test_schedules_without_a_length_are_refused() -> None:
    """A schedule of no steps, or a warmup without a decay, would divide by zero."""
    with pytest.raises(ValueError, match="step_size must be at least 1, got 0"):
        StepScheduler(lr_init=1.0, step_size=0)
    with pytest.raises(ValueError, match="total_steps must be at least 1, got 0"):
        CosineScheduler(lr_init=1.0, lr_min=0.0, total_steps=0)
    with pytest.raises(ValueError, match="total_steps must be at least 11, got 10"):
        WarmupCosineScheduler(lr_init=1.0, lr_min=0.0, warmup_steps=10, total_steps=10)
    with pytest.raises(ValueError, match="warmup_steps must be at least 0, got -1"):
        WarmupCosineScheduler(lr_init=1.0, lr_min=0.0, warmup_steps=-1, total_steps=10)


def test_a_schedule_without_warmup_begins_with_the_decay() -> None:
    """No warmup gives the cosine schedule."""
    warm = WarmupCosineScheduler(lr_init=1.0, lr_min=0.1, warmup_steps=0, total_steps=4)
    plain = CosineScheduler(lr_init=1.0, lr_min=0.1, total_steps=4)
    assert [warm.step() for _ in range(6)] == [plain.step() for _ in range(6)]
