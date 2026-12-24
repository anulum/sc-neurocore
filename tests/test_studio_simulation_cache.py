# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the kept simulation results

"""Tests of the results that Studio keeps for requests that ask for the same run."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from sc_neurocore.studio.api import simulation
from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment
from sc_neurocore.studio.simulation_cache import CACHE_RAW_ELEMENT_LIMIT, SimulationCache

REQUEST = {
    "equations": ["dv/dt = I"],
    "init": {"v": 0.0},
    "current": 1.0,
    "dt": 0.1,
    "duration": 1.0,
}
THREADS, LOOKUPS = 8, 20_000


@pytest.fixture
def many_thread_switches() -> Iterator[None]:
    """Let the interpreter change threads as often as it can during a test.

    Yields
    ------
    None
        Nothing; the former interval returns after the test.
    """
    former = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(former)


@pytest.mark.usefixtures("many_thread_switches")
def test_threads_that_evict_and_look_up_the_same_results_do_not_disturb_each_other() -> None:
    """Without a lock a result leaves between its lookup and its renewal: ``KeyError``."""
    result = run_experiment(resolve_experiment(REQUEST))
    cache = SimulationCache(maxsize=2)

    def use(first: int) -> None:
        """Look up five digests in turn and store each that is absent."""
        for number in range(first, first + LOOKUPS):
            digest = str(number % 5)
            if cache.get(digest) is None:
                cache.put(digest, result)

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(use, range(THREADS)))
    counted = cache.statistics()
    assert counted["hits"] + counted["misses"] == THREADS * LOOKUPS
    assert counted["size"] == 2


def test_the_result_that_was_not_used_for_longest_leaves_first() -> None:
    """A lookup renews a result, so the other one makes room."""
    result = run_experiment(resolve_experiment(REQUEST))
    cache = SimulationCache(maxsize=2)
    cache.put("a", result)
    cache.put("b", result)
    assert cache.get("a") is result
    cache.put("c", result)
    assert cache.get("b") is None
    assert cache.get("a") is result and cache.get("c") is result
    assert cache.statistics() == {"hits": 3, "misses": 1, "size": 2}


def test_a_result_with_a_large_recording_is_not_kept() -> None:
    """The limit holds the memory of 64 results in bounds."""
    request = {
        "equations": ["dv/dt = I", "du/dt = v"],
        "init": {"v": 0.0, "u": 0.0},
        "current": 1.0,
        "dt": 0.001,
        "duration": 70.0,
    }
    result = run_experiment(resolve_experiment(request))
    assert result["raw"]["element_count"] > CACHE_RAW_ELEMENT_LIMIT
    cache = SimulationCache()
    cache.put("large", result)
    assert cache.get("large") is None
    assert cache.statistics() == {"hits": 0, "misses": 1, "size": 0}


def test_the_limit_can_still_be_read_from_the_routes() -> None:
    """The routes held the constant in 4.3.0, and a caller may import it from there."""
    assert simulation.CACHE_RAW_ELEMENT_LIMIT == CACHE_RAW_ELEMENT_LIMIT
