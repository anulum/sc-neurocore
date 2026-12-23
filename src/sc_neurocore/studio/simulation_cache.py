# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Results of simulations that Studio can give again

"""Keep the results of recent simulations for requests that ask for the same run."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

CACHE_RAW_ELEMENT_LIMIT = 200_000


class SimulationCache:
    """The most recently used simulation results by the digest of their experiment.

    The key is the ``experiment_sha256`` of the resolved
    :class:`~sc_neurocore.studio.experiment_spec.ExperimentSpec`, which binds
    the effective inputs (model revision or equation digest, numerical
    profile, effective dt and step count, typed initial state, protocol and
    drive digest, randomness contract, backend and runtime digests), so runs
    that differ in any of them cannot share an entry. The caller never stores a
    fresh stochastic trial. Requests are answered in several threads at once;
    one lock covers each lookup and each store.

    Parameters
    ----------
    maxsize : int, default=64
        How many results are kept; the one that was not used for longest leaves first.
    """

    def __init__(self, maxsize: int = 64) -> None:
        self._results: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._maxsize = maxsize
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, experiment_sha256: str) -> dict[str, Any] | None:
        """Return the result of an experiment and count the lookup.

        Parameters
        ----------
        experiment_sha256 : str
            The digest of the resolved experiment.

        Returns
        -------
        dict[str, Any] | None
            The kept result, or None when there is none.
        """
        with self._lock:
            result = self._results.get(experiment_sha256)
            if result is None:
                self._misses += 1
            else:
                self._hits += 1
                self._results.move_to_end(experiment_sha256)
            return result

    def put(self, experiment_sha256: str, result: dict[str, Any]) -> None:
        """Keep a result unless its recording is too large.

        Parameters
        ----------
        experiment_sha256 : str
            The digest of the resolved experiment.
        result : dict[str, Any]
            The simulation result. One whose ``raw`` block has more than
            ``CACHE_RAW_ELEMENT_LIMIT`` elements is not kept.
        """
        if result["raw"]["element_count"] > CACHE_RAW_ELEMENT_LIMIT:
            return
        with self._lock:
            self._results[experiment_sha256] = result
            self._results.move_to_end(experiment_sha256)
            if len(self._results) > self._maxsize:
                self._results.popitem(last=False)

    def statistics(self) -> dict[str, int]:
        """Return the counters at one moment.

        Returns
        -------
        dict[str, int]
            The lookups that found a result, those that did not, and the number of kept results.
        """
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "size": len(self._results)}


__all__ = ["CACHE_RAW_ELEMENT_LIMIT", "SimulationCache"]
