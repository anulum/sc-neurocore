# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sequences of the logistic and the tent map

"""Number sequences of two chaotic maps, and bitstreams made from them.

The maps are deterministic: each value fixes the next. Their values are spread over (0, 1) like
random draws, but neighbouring values depend on one another, and so do the bits of a stream.
Rounding also leads every sequence into a cycle: from the default start the logistic map repeats
14.6 million values after the first 1.4 million, and the tent map 28.9 million after the first 123
million. The generators are for studies of such streams. Where independent draws are needed, take
``numpy.random.default_rng``.

References
----------
Phatak S. C., Suresh Rao S., "Logistic map: a possible random-number generator", Phys. Rev. E 51
(1995) 3670-3678, doi:10.1103/PhysRevE.51.3670, arXiv:cond-mat/9310004.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Largest number below 1. A state just beside 1/2 is rounded to 1, from where the map goes to 0
#: and stays there; Phatak and Rao saw this end their sequences in single precision.
_BELOW_ONE = 1.0 - 2.0**-53


@dataclass
class ChaoticRNG:
    """Sequence of the logistic map ``x_(n+1) = r x_n (1 - x_n)``.

    At ``r = 4`` the values have the density ``1 / (pi sqrt(x (1 - x)))`` on (0, 1), the Beta
    distribution with both parameters 1/2: mean 1/2, variance 1/8, and most values near 0 and 1.
    They are not uniform. The transform ``(2 / pi) arcsin(sqrt(x))`` makes them so (Phatak and Rao
    1995, equation 2.3, in another notation), and :meth:`generate_bitstream` applies it.

    Below 4 the density has no such formula, and in windows of ``r``, for instance around 3.83, the
    sequence is a short cycle.

    Attributes
    ----------
    r : float, default=4.0
        Parameter of the map, above 3.57 and not above 4.
    x : float, default=0.37
        Start value between 0 and 1.
    burn_in : int, default=100
        Number of values left out before the first one.

    Raises
    ------
    ValueError
        If ``r`` or ``x`` is out of range, or if ``x`` leads to a fixed point of the map, as 1/4 and
        3/4 do at ``r = 4``.

    Examples
    --------
    >>> rng = ChaoticRNG(r=4.0, x=0.37)
    >>> bits = rng.generate_bitstream(p=0.5, length=1000)
    >>> bool(0.4 < bits.mean() < 0.6)
    True
    """

    r: float = 4.0
    x: float = 0.37
    burn_in: int = 100
    _state: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check ``r`` and go to the end of the burn-in."""
        if not 3.57 < self.r <= 4.0:
            raise ValueError(f"r must be in (3.57, 4], got {self.r}")
        self.reset()

    def _step(self, s: float) -> float:
        """Return the state after ``s``."""
        return min(self.r * s * (1.0 - s), _BELOW_ONE)

    def random(self, size: int) -> np.ndarray[Any, Any]:
        """Return the next values of the sequence.

        Parameters
        ----------
        size : int
            Number of values.

        Returns
        -------
        np.ndarray[Any, Any]
            Values between 0 and 1, not uniform; each is the map of the one before.
        """
        out = np.empty(size, dtype=np.float64)
        s = self._state
        for i in range(size):
            s = self._step(s)
            out[i] = s
        self._state = s
        return out

    def random_vectorized(self, size: int, n_maps: int = 8) -> np.ndarray[Any, Any]:
        """Return values of several sequences in turn.

        The start values are drawn from the density of the class text by a NumPy generator, which
        the present state seeds. Value ``i`` comes from sequence ``i % n_maps``, so values that are
        less than ``n_maps`` apart do not depend on one another.

        Parameters
        ----------
        size : int
            Number of values.
        n_maps : int, default=8
            Number of sequences.

        Returns
        -------
        np.ndarray[Any, Any]
            Values between 0 and 1, not uniform.

        Raises
        ------
        ValueError
            If ``n_maps`` is below 1.
        """
        if n_maps < 1:
            raise ValueError(f"n_maps must be at least 1, got {n_maps!r}")
        states = np.random.default_rng(int(self._state * 2.0**53)).beta(0.5, 0.5, n_maps)
        self._state = self._step(self._state)
        steps_per_map = (size + n_maps - 1) // n_maps
        values = np.empty((steps_per_map, n_maps), dtype=np.float64)
        for t in range(steps_per_map):
            states = np.minimum(self.r * states * (1.0 - states), _BELOW_ONE)
            values[t] = states
        return values.ravel()[:size]

    def generate_bitstream(self, p: float, length: int) -> np.ndarray[Any, Any]:
        """Return a stream in which a share ``p`` of the bits is 1.

        A bit is 1 where the value, made uniform by ``(2 / pi) arcsin(sqrt(x))``, lies below ``p``.
        The bits are not independent. Two neighbours are both 1 with the probability ``p / 2`` for
        ``p <= 2/3`` and ``2 p - 1`` above, against ``p^2`` for independent bits; the two agree at
        ``p = 1/2``. Error bounds for independent bits do not hold for the stream. Phatak and Rao
        take every fourth value or fewer to remove the dependence.

        Parameters
        ----------
        p : float
            Share of ones, between 0 and 1.
        length : int
            Number of bits.

        Returns
        -------
        np.ndarray[Any, Any]
            Bits as ``uint8``.

        Raises
        ------
        ValueError
            If ``p`` is not a probability, or if ``r`` is not 4, where the transform does not hold.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if self.r != 4.0:
            raise ValueError(f"a bitstream needs r = 4, got {self.r}")
        uniform = (2.0 / np.pi) * np.arcsin(np.sqrt(self.random(length)))
        bits: np.ndarray[Any, Any] = (uniform < p).astype(np.uint8)
        return bits

    def lyapunov_exponent(self, n_steps: int = 10_000) -> float:
        """Estimate the Lyapunov exponent as the mean of ``ln |r (1 - 2 x_n)|``.

        Parameters
        ----------
        n_steps : int, default=10_000
            Number of values in the mean.

        Returns
        -------
        float
            Exponent per step; ``ln 2`` at ``r = 4``, and below 0 for a cycle that attracts.
        """
        s = self._state
        total = 0.0
        for _ in range(n_steps):
            deriv = abs(self.r * (1.0 - 2.0 * s))
            if deriv > 0:
                total += np.log(deriv)
            s = self._step(s)
        self._state = s
        return total / n_steps

    def shannon_entropy(self, n_samples: int = 10_000, n_bins: int = 100) -> float:
        """Estimate the entropy of the values in equal bins.

        Parameters
        ----------
        n_samples : int, default=10_000
            Number of values.
        n_bins : int, default=100
            Number of bins between 0 and 1.

        Returns
        -------
        float
            Entropy (bits). At ``r = 4`` and 100 bins it is 6.35, against ``log2(100) = 6.64`` for
            uniform values.
        """
        samples = self.random(n_samples)
        counts, _ = np.histogram(samples, bins=n_bins, range=(0.0, 1.0))
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))

    def autocorrelation(self, n_samples: int = 10_000, max_lag: int = 50) -> np.ndarray[Any, Any]:
        """Estimate the autocorrelation of the values.

        At ``r = 4`` it is 0 at every lag above 0, although each value fixes the next. It is no test
        of independence.

        Parameters
        ----------
        n_samples : int, default=10_000
            Number of values.
        max_lag : int, default=50
            Largest lag.

        Returns
        -------
        np.ndarray[Any, Any]
            Correlations at the lags 0 to ``max_lag``; zeros for a single value.

        Raises
        ------
        ValueError
            If there are not more values than lags.
        """
        if n_samples <= max_lag:
            raise ValueError(f"max_lag must be below n_samples, got {max_lag} and {n_samples}")
        samples = self.random(n_samples)
        var = samples.var()
        if var == 0:
            return np.zeros(max_lag + 1)
        centered = samples - samples.mean()
        acf = np.empty(max_lag + 1, dtype=np.float64)
        acf[0] = 1.0
        for lag in range(1, max_lag + 1):
            acf[lag] = np.dot(centered[: n_samples - lag], centered[lag:]) / (
                (n_samples - lag) * var
            )
        return acf

    def reset(self, x: float | None = None) -> None:
        """Start again, with the burn-in.

        Parameters
        ----------
        x : float | None, default=None
            Start value; ``None`` takes that of the generator.

        Raises
        ------
        ValueError
            If the start value is out of range or leads to a fixed point of the map.
        """
        start = self.x if x is None else x
        if not 0.0 < start < 1.0:
            raise ValueError(f"x must be in (0, 1), got {start}")
        s = start
        for _ in range(self.burn_in):
            s = self._step(s)
        following = self._step(s)
        if self._step(following) == following:
            raise ValueError(f"x = {start} leads to a fixed point of the map, choose another")
        self._state = s

    @property
    def state(self) -> float:
        """Last value of the sequence."""
        return self._state


@dataclass
class TentMapRNG:
    """Sequence of the tent map ``x_(n+1) = mu min(x_n, 1 - x_n)``.

    The values fill the interval from ``mu (1 - mu / 2)`` to ``mu / 2``. The nearer ``mu`` is to 2,
    the nearer they come to the uniform distribution on (0, 1). At 2 itself each step takes one bit
    from a binary number, so a sequence is over after some 50 steps; that value is refused.

    Attributes
    ----------
    mu : float, default=1.9999
        Slope of the map, above 1 and below 2.
    x : float, default=0.37
        Start value between 0 and 1.
    burn_in : int, default=100
        Number of values left out before the first one.

    Raises
    ------
    ValueError
        If ``mu`` or ``x`` is out of range.
    """

    mu: float = 1.9999
    x: float = 0.37
    burn_in: int = 100
    _state: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check ``mu`` and go to the end of the burn-in."""
        if not 1.0 < self.mu < 2.0:
            raise ValueError(f"mu must be in (1, 2), got {self.mu}")
        self.reset()

    def _step(self, s: float) -> float:
        """Return the state after ``s``; a state next to 0 is moved away from it."""
        s = self.mu * min(s, 1.0 - s)
        if s < 1e-15:
            s = 1e-10
        return s

    def random(self, size: int) -> np.ndarray[Any, Any]:
        """Return the next values of the sequence.

        Parameters
        ----------
        size : int
            Number of values.

        Returns
        -------
        np.ndarray[Any, Any]
            Values between 0 and 1; each is the map of the one before.
        """
        out = np.empty(size, dtype=np.float64)
        s = self._state
        for i in range(size):
            s = self._step(s)
            out[i] = s
        self._state = s
        return out

    def generate_bitstream(self, p: float, length: int) -> np.ndarray[Any, Any]:
        """Return a stream in which a bit is 1 where the value lies below ``p``.

        The share of ones is ``p`` as far as the values are uniform: to about 0.001 for the default
        ``mu``, and not at all for a ``mu`` far below 2. As in
        :meth:`ChaoticRNG.generate_bitstream`, neighbouring bits depend on one another.

        Parameters
        ----------
        p : float
            Share of ones, between 0 and 1.
        length : int
            Number of bits.

        Returns
        -------
        np.ndarray[Any, Any]
            Bits as ``uint8``.

        Raises
        ------
        ValueError
            If ``p`` is not a probability.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        return (self.random(length) < p).astype(np.uint8)

    def reset(self, x: float | None = None) -> None:
        """Start again, with the burn-in.

        Parameters
        ----------
        x : float | None, default=None
            Start value; ``None`` takes that of the generator.

        Raises
        ------
        ValueError
            If the start value is out of range.
        """
        start = self.x if x is None else x
        if not 0.0 < start < 1.0:
            raise ValueError(f"x must be in (0, 1), got {start}")
        self._state = start
        for _ in range(self.burn_in):
            self._state = self._step(self._state)

    @property
    def state(self) -> float:
        """Last value of the sequence."""
        return self._state
