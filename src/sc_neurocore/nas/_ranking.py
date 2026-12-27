# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Order of the candidates of an architecture search

"""Order the candidates of a search as NSGA-II does (K. Deb et al., IEEE TEVC 6, 182-197, 2002).

A candidate is a point, a tuple of values that are better the smaller they are, and an excess: how
far it breaks the limits of the search, 0 when it keeps them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Point = tuple[float, ...]


def _dominates(a: Point, b: Point, excess_a: float, excess_b: float) -> bool:
    """Return whether ``a`` is better: closer to the limits, or as good in all values and not equal."""
    if excess_a > 0 or excess_b > 0:
        return excess_a < excess_b
    return a != b and all(x <= y for x, y in zip(a, b, strict=True))


def _fronts(points: Sequence[Point], excess: Sequence[float]) -> list[list[int]]:
    """Divide the candidates into fronts; nothing in a front is better than another of it."""
    n = len(points)
    better = [0] * n
    worse: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if _dominates(points[i], points[j], excess[i], excess[j]):
                worse[i].append(j)
                better[j] += 1

    fronts = []
    front = [i for i in range(n) if better[i] == 0]
    while front:
        fronts.append(front)
        following = []
        for i in front:
            for j in worse[i]:
                better[j] -= 1
                if better[j] == 0:
                    following.append(j)
        front = following
    return fronts


def crowding_distance(points: Sequence[Point]) -> list[float]:
    """Return how far the neighbours of each point lie apart; the ends of a value count as inf."""
    distances = [0.0] * len(points)
    for values in zip(*points, strict=True):
        order = sorted(range(len(points)), key=values.__getitem__)
        span = values[order[-1]] - values[order[0]]
        distances[order[0]] = distances[order[-1]] = math.inf
        if span > 0:
            for before, i, after in zip(order, order[1:], order[2:], strict=False):
                distances[i] += (values[after] - values[before]) / span
    return distances


def ranked(points: Sequence[Point], excess: Sequence[float]) -> list[int]:
    """Return the numbers of the candidates from best to worst.

    The fronts come one after another, and within a front the candidate whose neighbours are
    farthest comes first. The better of two is therefore the one with the lower place.
    """
    order = []
    for front in _fronts(points, excess):
        distances = crowding_distance([points[i] for i in front])
        order += [front[k] for k in sorted(range(len(front)), key=lambda k: -distances[k])]
    return order


def best(points: Sequence[Point], excess: Sequence[float]) -> list[int]:
    """Return the numbers of the candidates that keep the limits and that no other one beats.

    They are in the order of their values. Of several equal candidates only the first counts.
    """
    front: list[int] = []
    within = [i for i in range(len(points)) if excess[i] <= 0]
    for i in sorted(within, key=points.__getitem__):
        if not any(all(x <= y for x, y in zip(points[k], points[i], strict=True)) for k in front):
            front.append(i)
    return front
