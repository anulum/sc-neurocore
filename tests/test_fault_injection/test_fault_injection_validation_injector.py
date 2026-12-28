# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fault-injector validation tests

"""Input validation tests for ``FaultInjector``."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sc_neurocore.fault_injection.fault_injection import (
    FaultInjector,
    FaultModel,
    ResilienceBenchmark,
)


def test_inject_rejects_non_numeric_ber() -> None:
    """Injection refuses a text bit-error rate."""
    inj = FaultInjector(seed=0)
    with pytest.raises(ValueError, match="ber must be"):
        inj.inject(np.array([0, 1], dtype=np.uint8), FaultModel.BIT_FLIP, cast(Any, "x"))


def test_inject_gaussian_requires_numeric_bitstream() -> None:
    """Gaussian noise refuses a bitstream of text values."""
    inj = FaultInjector(seed=0)
    with pytest.raises(ValueError, match="gaussian_noise requires numeric"):
        inj.inject(np.array(["a", "b"]), FaultModel.GAUSSIAN_NOISE, noise_std=0.1)


@pytest.mark.parametrize("model", list(FaultModel))
def test_every_fault_model_changes_a_stream_at_full_strength(model: FaultModel) -> None:
    """Each member of the enumeration is handled, and the count names the changed bits."""
    stream = np.array([0, 1] * 200, dtype=np.uint8)
    noisy = model is FaultModel.GAUSSIAN_NOISE
    strength = {"noise_std": 2.0} if noisy else {"ber": 1.0}
    changed, count = FaultInjector(seed=0).inject(stream, model, **strength)
    assert count == int(np.sum(changed != stream)) > 0
    assert set(changed.tolist()) <= {0, 1}
    np.testing.assert_array_equal(stream, [0, 1] * 200)


def test_gaussian_noise_flips_the_share_that_its_deviation_gives() -> None:
    """A bit flips when the noise exceeds one half, which may need more than one deviation."""
    stream = np.zeros(200_000, dtype=np.uint8)
    for noise_std, share in ((0.25, 0.02275), (0.5, 0.15866), (2.0, 0.40129)):
        _, count = FaultInjector(seed=4).inject(
            stream, FaultModel.GAUSSIAN_NOISE, noise_std=noise_std
        )
        assert count / stream.size == pytest.approx(share, abs=0.005)


def test_the_former_call_warns_and_gives_the_same_stream() -> None:
    """Without ``noise_std`` the bit error rate is still the deviation, with a warning."""
    stream = np.zeros(2000, dtype=np.uint8)
    with pytest.warns(DeprecationWarning, match="give it as noise_std") as caught:
        former, count = FaultInjector(seed=9).inject(stream, FaultModel.GAUSSIAN_NOISE, 0.4)
    assert caught[0].filename == __file__
    named, same = FaultInjector(seed=9).inject(stream, FaultModel.GAUSSIAN_NOISE, noise_std=0.4)
    np.testing.assert_array_equal(former, named)
    assert count == same > 0


@pytest.mark.parametrize("noise_std", [-0.1, float("nan"), float("inf"), True, "x"])
def test_an_invalid_deviation_is_refused(noise_std: object) -> None:
    """The deviation is a finite number of at least 0."""
    with pytest.raises(ValueError, match="noise_std must be a finite value of at least 0"):
        FaultInjector().inject(
            np.zeros(4), FaultModel.GAUSSIAN_NOISE, noise_std=cast(Any, noise_std)
        )


def test_a_strength_of_the_other_kind_is_refused() -> None:
    """A deviation belongs to the noise and a bit error rate to the discrete models."""
    stream = np.zeros(4, dtype=np.uint8)
    with pytest.raises(ValueError, match="noise_std belongs to gaussian_noise"):
        FaultInjector().inject(stream, FaultModel.BIT_FLIP, 0.1, noise_std=0.1)
    with pytest.raises(ValueError, match="takes noise_std and no ber"):
        FaultInjector().inject(stream, FaultModel.GAUSSIAN_NOISE, 0.1, noise_std=0.1)


def test_the_benchmark_reports_the_deviation() -> None:
    """The report names the deviation of the noise, and the former call warns once."""
    noise = FaultModel.GAUSSIAN_NOISE
    report = ResilienceBenchmark(seed=1).run(fault_model=noise, noise_std=0.5, num_trials=20)
    assert (report.ber, report.noise_std) == (0.0, 0.5)
    assert report.mean_bits_flipped == pytest.approx(0.15866 * 1024, rel=0.1)
    assert report.summary().startswith("Fault: gaussian_noise, noise std: 5.00e-01, N=1024")
    with pytest.warns(DeprecationWarning, match="noise_std") as caught:
        former = ResilienceBenchmark(seed=1).run(fault_model=noise, ber=0.5, num_trials=20)
    assert [entry.filename for entry in caught] == [__file__]
    assert (former.mean_error, former.noise_std) == (report.mean_error, 0.5)
    quiet = ResilienceBenchmark(seed=1).run(fault_model=noise, noise_std=0.0, num_trials=2)
    assert quiet.mean_bits_flipped == 0.0


def test_inject_at_positions_rejects_non_array() -> None:
    """Positional injection refuses a list instead of an array."""
    inj = FaultInjector(seed=0)
    with pytest.raises(ValueError, match="must be a numpy.ndarray"):
        inj.inject_at_positions(cast(Any, [0, 1, 0]), [1])


def test_inject_at_positions_rejects_non_1d() -> None:
    """Positional injection refuses a two-dimensional array."""
    inj = FaultInjector(seed=0)
    with pytest.raises(ValueError, match="must be a 1-D array"):
        inj.inject_at_positions(np.zeros((2, 2), dtype=np.uint8), [0])
