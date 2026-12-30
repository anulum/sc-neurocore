# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Correlation of two bitstreams from the numbers of their ones

"""One exact rule for the stochastic cross-correlation of two bitstreams.

The packed streams of the native bridge, the diagnostics and the embedded port
count their ones in different ways and share the rule that follows from the
counts. It stands below all of them and imports no other part of the package.
"""

from __future__ import annotations


def correlation_from_counts(ones_a: int, ones_b: int, ones_in_both: int, length: int) -> float:
    r"""Return the stochastic cross-correlation that the counted ones of two streams give.

    With the shares :math:`p_a`, :math:`p_b` and :math:`p_{ab}` of ones in the
    first stream, in the second and in both at once, the correlation is

    .. math::
        \text{SCC} = \begin{cases}
            (p_{ab} - p_a p_b) / (\min(p_a, p_b) - p_a p_b) & p_{ab} > p_a p_b \\
            (p_{ab} - p_a p_b) / (p_a p_b - \max(0,\,p_a + p_b - 1)) & p_{ab} < p_a p_b.
        \end{cases}

    Both parts of the fraction are taken times the squared length, which makes
    them whole numbers. Rare events in long streams differ from independent ones
    by less than any fixed limit on shares, and keep their correlation here.

    Parameters
    ----------
    ones_a : int
        Number of ones in the first stream.
    ones_b : int
        Number of ones in the second stream.
    ones_in_both : int
        Number of places where both streams have a one.
    length : int
        Number of places in each stream.

    Returns
    -------
    float
        The correlation in [-1, 1]. It is 0.0 when the streams share exactly as
        many ones as independent ones would, and so for empty streams and for a
        stream of equal bits, whose correlation is not defined.

    References
    ----------
    Alaghi, A. & Hayes, J. P. (2013). Exploiting correlation in stochastic
    circuit design. IEEE 31st International Conference on Computer Design, 39-46.
    """
    independent = ones_a * ones_b
    observed = ones_in_both * length
    if observed > independent:
        most = min(ones_a, ones_b) * length
        return float(observed - independent) / float(most - independent)
    if observed < independent:
        least = max(ones_a + ones_b - length, 0) * length
        return -(float(independent - observed) / float(independent - least))
    return 0.0
