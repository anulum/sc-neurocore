# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — deterministic SC Compte input receipts

"""Focused tests for the portable counter-addressed Poisson stream."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
import pytest

from sc_neurocore.network import CounterPoissonDrive, SCCompteWMNetworkSpec


def test_counter_poisson_fixture_is_stable_and_receipted() -> None:
    """Seed 42 gives two known events at step 0, with their digest."""
    drive = CounterPoissonDrive(64, 1800.0, 0.02, 42, 0)
    counts, receipt = drive.sample(0)
    assert np.flatnonzero(counts).tolist() == [49, 61]
    assert counts[counts > 0].tolist() == [1, 1]
    assert receipt.total_events == 2
    assert receipt.event_sha256 == (
        "f44a4e895cd9432f26b4ec05f67a7476e7b3a2d72043d477e9bc0395571b51cd"
    )


def test_counter_addressing_is_order_independent() -> None:
    """A sample depends on its step and not on the samples taken before it."""
    drive = CounterPoissonDrive(2048, 1800.0, 0.02, 42, 0)
    later, later_receipt = drive.sample(1234)
    earlier, _ = drive.sample(7)
    repeated, repeated_receipt = drive.sample(1234)
    assert np.array_equal(later, repeated)
    assert later_receipt == repeated_receipt
    assert not np.array_equal(later, earlier)


def test_population_streams_and_seeds_are_separate() -> None:
    """Another stream or another seed gives other events."""
    base = CounterPoissonDrive(512, 1800.0, 0.02, 42, 0)
    stream = CounterPoissonDrive(512, 1800.0, 0.02, 42, 1)
    seed = CounterPoissonDrive(512, 1800.0, 0.02, 43, 0)
    assert base.sample(9)[1].event_sha256 != stream.sample(9)[1].event_sha256
    assert base.sample(9)[1].event_sha256 != seed.sample(9)[1].event_sha256


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"population_size": 0}, "population_size"),
        ({"rate_hz": -1.0}, "rate_hz"),
        ({"rate_hz": float("nan")}, "rate_hz"),
        ({"rate_hz": 33_000.0, "dt_ms": 1.0}, "mean exceeds the bounded"),
        ({"dt_ms": 0.0}, "dt_ms"),
        ({"seed": -1}, "seed"),
        ({"stream": 1 << 64}, "stream"),
    ],
)
def test_counter_poisson_configuration_fails_closed(
    kwargs: dict[str, int | float], match: str
) -> None:
    """A size, rate, timestep or counter outside its range is refused."""
    values: dict[str, int | float] = {
        "population_size": 8,
        "rate_hz": 1800.0,
        "dt_ms": 0.02,
        "seed": 42,
        "stream": 0,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=match):
        CounterPoissonDrive(
            population_size=int(values["population_size"]),
            rate_hz=float(values["rate_hz"]),
            dt_ms=float(values["dt_ms"]),
            seed=int(values["seed"]),
            stream=int(values["stream"]),
        )


def test_network_seed_contract_is_unsigned_64_bit() -> None:
    """The network takes no seed that the counter cannot hold."""
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        replace(SCCompteWMNetworkSpec(), seed=1 << 64)


def _exact_count(seed: int, step: int, cell: int, mean: float) -> int:
    """Follow the documented counter stream in whole numbers and invert the exact distribution.

    The stream is 0. The distribution is summed with 60 decimal digits.
    """
    mask = (1 << 64) - 1
    golden = 0x9E3779B97F4A7C15
    bits = (seed + step * 0xD1B54A32D192ED03 + cell * golden + golden) & mask
    bits = ((bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9) & mask
    bits = ((bits ^ (bits >> 27)) * 0x94D049BB133111EB) & mask
    bits ^= bits >> 31
    with localcontext() as context:
        context.prec = 60
        uniform = (Decimal(bits >> 11) + Decimal("0.5")) / Decimal(1 << 53)
        probability = (-Decimal(mean)).exp()
        cumulative, count = probability, 0
        while cumulative < uniform:
            count += 1
            probability *= Decimal(mean) / count
            cumulative += probability
    return count


@pytest.mark.parametrize("rate_hz", [12_765.0, 27_300.0, 30_100.0, 32_000.0])
def test_large_means_follow_the_exact_distribution(rate_hz: float) -> None:
    """Where the rounded sum of the table stays below one, the counts are those of the exact one."""
    counts, _ = CounterPoissonDrive(256, rate_hz, 1.0, 42, 0).sample(3)
    assert counts.tolist() == [_exact_count(42, 3, cell, rate_hz / 1000.0) for cell in range(256)]


def test_every_whole_rate_of_the_envelope_is_sampled() -> None:
    """No rate up to 32 events for one step is refused, and no count lies far above it."""
    largest = max(
        int(CounterPoissonDrive(1, float(rate), 1.0, 42, 0).sample(0)[0][0])
        for rate in range(1, 32_001)
    )
    assert 32 <= largest <= 120
